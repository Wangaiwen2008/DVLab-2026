# -*- coding: utf-8 -*-
"""
任务二：OKTI 解码器（Decompression）

输入：.okti 文本文件
输出：还原出来的 PNG 图片（这是上一版缺的关键一步：原来只 print 像素，没有产物）

OKTI 文件结构
-------------
第 1 行   : 魔数，必须是 "okti"
第 2 行   : "宽 高"，两个整数，用空格分开
第 3 行起 : 每个像素一行，行首字母决定这一行怎么算颜色

五种像素写法
-----------
p + RRGGBB   直接给颜色（7 个字符）
d + rrrgggbb 相对上一个像素的差值，每一位是 16 进制，真实差值 = 该位 - 8，
             所以取值范围是 -8 ~ +7（4 个字符）
r + n        把上一个像素再重复 n 次，n 是 16 进制，范围 0~15（2 个字符）
R + nn       同上，但 n 是两位 16 进制，范围 0~255（3 个字符）
i + n        用历史颜色表的第 n 个颜色（n 是 16 进制，范围 0~15）（2 个字符）
I + nn       同上，两位 16 进制（3 个字符）

历史颜色表
---------
初始只有黑色 (0,0,0)。每次遇到 p 或 d 产生的新颜色，如果表里还没有，
就插到表的最前面；表最多保留 256 个，超了就丢掉最后一个。
i / I 只是查表，不会改动表的内容。
注意：i / I 也会更新"上一个像素"，因为后面的 d 是相对它算的。
"""
import os
import sys

from PIL import Image


class OktiError(Exception):
    """自定义异常：用来说明这是"文件本身写错了"，而不是程序有 bug。"""


def _parse_hex(text, what):
    try:
        return int(text, 16)
    except ValueError:
        raise OktiError(f"{what} 应该是 16 进制字符，实际读到 '{text}'")


def decode_okti(filename, verbose=False):
    """解析 .okti 文件，返回 (宽, 高, 像素列表[(r,g,b), ...])"""
    if not os.path.exists(filename):
        raise OktiError(f"找不到文件：{filename}")

    # utf-8-sig 可以顺便吃掉记事本可能写进去的 BOM
    with open(filename, "r", encoding="utf-8-sig") as f:
        raw_lines = f.readlines()

    # 去掉空行，但保留行号，方便报错时定位
    lines = [(i + 1, ln.strip()) for i, ln in enumerate(raw_lines) if ln.strip()]
    if len(lines) < 2:
        raise OktiError("文件不完整：至少要有魔数和尺寸这两行")

    # ---------- 第 1 行：魔数 ----------
    magic = lines[0][1]
    if magic != "okti":
        raise OktiError(f"第 1 行应该是 'okti'，实际是 '{magic}'，这不是 OKTI 文件")

    # ---------- 第 2 行：尺寸 ----------
    size_no, size_line = lines[1]
    parts = size_line.split()
    if len(parts) != 2:
        raise OktiError(f"第 {size_no} 行尺寸格式不对，应该写成 '宽 高'，实际是 '{size_line}'")
    try:
        width, height = int(parts[0]), int(parts[1])
    except ValueError:
        raise OktiError(f"第 {size_no} 行宽高必须是整数，实际是 '{size_line}'")
    if width <= 0 or height <= 0:
        raise OktiError(f"宽高必须是正整数，实际是 {width} x {height}")

    total = width * height
    pixels = []
    previous = (0, 0, 0)          # 上一个像素，d 类型要靠它
    history = [(0, 0, 0)]         # 历史颜色表

    def add_color(color, line_no):
        if color not in history:
            history.insert(0, color)
            if len(history) > 256:
                history.pop()

    # ---------- 第 3 行起：像素 ----------
    for line_no, line in lines[2:]:
        op = line[0]
        body = line[1:]

        if op == "p":
            if len(body) != 6:
                raise OktiError(f"第 {line_no} 行 p 类型后面必须跟 6 位 16 进制，实际是 '{body}'")
            r = _parse_hex(body[0:2], f"第 {line_no} 行红色分量")
            g = _parse_hex(body[2:4], f"第 {line_no} 行绿色分量")
            b = _parse_hex(body[4:6], f"第 {line_no} 行蓝色分量")
            if max(r, g, b) > 255:
                raise OktiError(f"第 {line_no} 行颜色分量超过 255：{body}")
            previous = (r, g, b)
            add_color(previous, line_no)
            pixels.append(previous)

        elif op == "d":
            # 说明文档里 d 后面写的是 3 位，但仓库里的 tiny_d.okti 写的是 4 位（d0800）。
            # 为了两种都能读，这里接受 3 位或 4 位；4 位时把最后一位当作保留位忽略。
            if len(body) not in (3, 4):
                raise OktiError(f"第 {line_no} 行 d 类型后面应该是 3 位（或 4 位）16 进制，实际是 '{body}'")
            delta = [_parse_hex(ch, f"第 {line_no} 行差值") - 8 for ch in body[:3]]
            # 这里必须夹到 0~255：颜色没有负数，也不能超过 255。
            # 官方文件里如果编码端有误差，这一步能把图救回来，而不是让程序崩掉。
            r = min(255, max(0, previous[0] + delta[0]))
            g = min(255, max(0, previous[1] + delta[1]))
            b = min(255, max(0, previous[2] + delta[2]))
            previous = (r, g, b)
            add_color(previous, line_no)
            pixels.append(previous)

        elif op in ("r", "R"):
            if op == "r":
                if len(body) != 1:
                    raise OktiError(f"第 {line_no} 行 r 类型后面必须是 1 位 16 进制，实际是 '{body}'")
                count = _parse_hex(body, f"第 {line_no} 行重复次数")
            else:
                if len(body) != 2:
                    raise OktiError(f"第 {line_no} 行 R 类型后面必须是 2 位 16 进制，实际是 '{body}'")
                count = _parse_hex(body, f"第 {line_no} 行重复次数")
            # 重复的是"上一个像素"，如果第一个像素就是 r，那就是初始的黑色
            if len(pixels) + count > total:
                raise OktiError(
                    f"第 {line_no} 行要重复 {count} 个像素，但整张图只有 {total} 个像素，"
                    f"前面已经写了 {len(pixels)} 个，会越界"
                )
            pixels.extend([previous] * count)

        elif op in ("i", "I"):
            if op == "i":
                if len(body) != 1:
                    raise OktiError(f"第 {line_no} 行 i 类型后面必须是 1 位 16 进制，实际是 '{body}'")
                index = _parse_hex(body, f"第 {line_no} 行索引")
            else:
                if len(body) != 2:
                    raise OktiError(f"第 {line_no} 行 I 类型后面必须是 2 位 16 进制，实际是 '{body}'")
                index = _parse_hex(body, f"第 {line_no} 行索引")
            if index >= len(history):
                raise OktiError(
                    f"第 {line_no} 行想用历史颜色表的第 {index} 个颜色，"
                    f"但表里现在只有 {len(history)} 个（索引从 0 开始）"
                )
            previous = history[index]
            pixels.append(previous)

        else:
            raise OktiError(f"第 {line_no} 行开头是 '{op}'，不是 p/d/r/R/i/I 中的任何一种")

        if verbose:
            print(f"  第 {line_no} 行 [{line}] -> {previous}  累计 {len(pixels)} 个像素")

    # ---------- 收尾检查 ----------
    if len(pixels) != total:
        raise OktiError(
            f"像素数量对不上：文件头写的是 {width} x {height} = {total} 个像素，"
            f"实际只解析出 {len(pixels)} 个"
        )

    return width, height, pixels


def pixels_to_image(width, height, pixels):
    img = Image.new("RGB", (width, height))
    img.putdata(pixels)
    return img


def decode_to_png(okti_path, png_path=None, verbose=False):
    """解码并保存成 PNG，返回统计信息字典。"""
    width, height, pixels = decode_okti(okti_path, verbose=verbose)
    img = pixels_to_image(width, height, pixels)

    if png_path is None:
        png_path = os.path.splitext(okti_path)[0] + "_decoded.png"
    img.save(png_path)

    info = {
        "width": width,
        "height": height,
        "pixels": len(pixels),
        "okti_bytes": os.path.getsize(okti_path),
        "png_bytes": os.path.getsize(png_path),
        "png_path": png_path,
    }
    return info


def main():
    if len(sys.argv) >= 2:
        src = sys.argv[1]
        dst = sys.argv[2] if len(sys.argv) >= 3 else None
    else:
        # 不带参数时默认跑官方测试文件，方便直接双击运行
        src = "test.okti"
        dst = None

    try:
        info = decode_to_png(src, dst)
    except OktiError as e:
        # 这里只打印一句人话，不打印 traceback：
        # 坏文件是用户输入的问题，不该让程序看起来像崩了
        print(f"解码失败：{e}")
        return 1

    print(f"解码成功：{info['width']} x {info['height']}，共 {info['pixels']} 个像素")
    print(f"OKTI 文件 {info['okti_bytes']} 字节 -> 还原图片 {info['png_path']}（{info['png_bytes']} 字节）")
    return 0


if __name__ == "__main__":
    sys.exit(main())