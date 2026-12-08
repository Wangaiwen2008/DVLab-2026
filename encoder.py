# -*- coding: utf-8 -*-
"""
任务二：OKTI 编码器（Compression）

上一版只会写 p 类型（每个像素固定 7 个字符），所以基本没压缩。
这一版把题目给的另外四种写法都用上了，核心思路是：
**每个像素都在 p / d / i / I 里挑最短的那个写**，后面再跟连续重复的 r / R。

p + RRGGBB    直接写颜色，7 个字符
d + rrrgggbb  相对上一个像素的差值（每位 16 进制 - 8，范围 -8~7），4 个字符
i + n         查历史颜色表，2 个字符
I + nn        查历史颜色表，3 个字符
r + n / R + nn 把上一个像素重复 n 次

对一张普通照片来说，"相邻像素差别很小"和"同色区域很长"这两件事同时成立，
所以 d 和 r 才是压缩率的主要来源；i 对图标、截图、色块图特别有效。
"""
import os
import sys

from PIL import Image


class History:
    """历史颜色表：新颜色插到最前面，最多 256 个，和 decoder 的规则必须完全一致。"""

    def __init__(self):
        self.items = [(0, 0, 0)]

    def push(self, color):
        if color not in self.items:
            self.items.insert(0, color)
            if len(self.items) > 256:
                self.items.pop()

    def index_of(self, color):
        try:
            return self.items.index(color)
        except ValueError:
            return -1


def encode_pixels(width, height, pixels, verbose=False):
    """把像素列表编码成 OKTI 文本行，返回 (行列表, 统计信息)"""
    history = History()
    previous = None
    lines = ["okti", f"{width} {height}"]
    stats = {"p": 0, "d": 0, "r": 0, "i": 0, "i_wide": 0}

    i = 0
    n = len(pixels)
    while i < n:
        current = pixels[i]

        # 1) 先看这个像素往后重复了多少次（一个基础像素最多带 255 个重复）
        run = 1
        while run < 256 and i + run < n and pixels[i + run] == current:
            run += 1

        # 2) 候选写法，取最短的那个；长度一样时优先 d，因为 d 不需要查表、解码更快
        candidates = [("p" + "%02x%02x%02x" % current, "p")]

        if previous is not None:
            delta = [current[k] - previous[k] for k in range(3)]
            if all(-8 <= x <= 7 for x in delta):
                candidates.append(("d" + "".join("%x" % (x + 8) for x in delta), "d"))

        index = history.index_of(current)
        if index >= 0:
            if index <= 0xF:
                candidates.append(("i%x" % index, "i"))
            if index <= 0xFF:
                candidates.append(("I%02x" % index, "i_wide"))

        order = {"d": 0, "i": 1, "i_wide": 2, "p": 3}
        token, kind = min(candidates, key=lambda c: (len(c[0]), order[c[1]]))
        lines.append(token)
        stats[kind] += 1

        # 3) 更新解码端会用到的两个状态：历史表 和 上一个像素
        if kind in ("p", "d"):
            history.push(current)
        previous = current

        # 4) 连续重复的部分单独写 r / R
        if run > 1:
            count = run - 1
            if count <= 0xF:
                lines.append("r%x" % count)
            else:
                lines.append("R%02x" % count)
            stats["r"] += 1

        if verbose:
            print(f"  像素 {i}: {current} -> {lines[-1 if run == 1 else -2]}")

        i += run

    return lines, stats


def encode_image(png_path, okti_path=None, verbose=False):
    """读一张图，编码成 .okti，返回统计信息"""
    with Image.open(png_path) as im:
        im = im.convert("RGB")
        width, height = im.size
        pixels = list(im.getdata())

    lines, stats = encode_pixels(width, height, pixels, verbose=verbose)

    if okti_path is None:
        okti_path = os.path.splitext(png_path)[0] + ".okti"
    # 用 \n 而不是 Windows 默认的 \r\n：换行符也占体积，这一步省下的是真实字节数
    with open(okti_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    original_bytes = os.path.getsize(png_path)
    okti_bytes = os.path.getsize(okti_path)
    info = {
        "width": width,
        "height": height,
        "pixels": width * height,
        "png_bytes": original_bytes,
        "okti_bytes": okti_bytes,
        "ratio_png": okti_bytes / original_bytes,
        "okti_path": okti_path,
        "stats": stats,
    }
    return info


def main():
    if len(sys.argv) >= 2:
        src = sys.argv[1]
        dst = sys.argv[2] if len(sys.argv) >= 3 else None
    else:
        src = "demo_photo.jpg"
        dst = None

    if not os.path.exists(src):
        print(f"找不到图片：{src}")
        return 1

    info = encode_image(src, dst)
    print(f"编码完成：{info['width']} x {info['height']}，{info['pixels']} 个像素")
    print(f"  p 类型   {info['stats']['p']:>7} 个")
    print(f"  d 类型   {info['stats']['d']:>7} 个")
    print(f"  i 类型   {info['stats']['i']:>7} 个")
    print(f"  I 类型   {info['stats']['i_wide']:>7} 个")
    print(f"  r/R 重复 {info['stats']['r']:>7} 行")
    print(f"  原图 {info['png_bytes']} 字节 -> OKTI {info['okti_bytes']} 字节"
          f"（{info['ratio_png'] * 100:.2f}%）")
    return 0


if __name__ == "__main__":
    sys.exit(main())