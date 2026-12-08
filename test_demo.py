# -*- coding: utf-8 -*-
"""
任务四的验证脚本：不用手动画，直接用 MNIST 测试集模拟"画板输入"，检验 Demo 的预处理有没有把数字搞坏。

做法：
1. 取 MNIST 测试集里的前 N 张图（黑底白字，28x28）；
2. 把它们还原成"画板上的样子"——放大到 280x280、白底黑字、笔画加粗一点（模拟鼠标笔刷）；
3. 走 demo_app.preprocess_image() 这条完全一样的前处理管线；
4. 用 demo_app 加载的模型预测，统计准确率。

如果这条管线是对的，准确率应该和直接喂原始测试图差不多（98% 上下）；
如果预处理写错了（比如没反色、没缩放），准确率会掉到 10% 左右。
"""
import torch
from PIL import Image
from torchvision import datasets, transforms

from demo_app import load_any_model, preprocess_image


def to_canvas(img28, scale=10, brush=2):
    """把 28x28 的 MNIST 图变成"画板"上的样子：白底黑字、放大、笔画变粗"""
    # MNIST 是黑底白字，先反色成白底黑字
    white_bg = Image.eval(img28, lambda v: 255 - v).resize((28 * scale, 28 * scale), Image.Resampling.LANCZOS)
    # 笔画加粗：用最大值滤波近似"用粗笔刷画"
    if brush > 0:
        white_bg = white_bg.filter(__import__("PIL.ImageFilter", fromlist=["MaxFilter"]).MaxFilter(2 * brush + 1))
    return white_bg


def main(n=300, brush=2):
    model, name, path = load_any_model()
    print(f"模型: {name}  权重: {path}  模拟笔刷加粗: {brush}px")

    test_set = datasets.MNIST(root="./data", train=False, download=False,
                              transform=transforms.ToTensor())
    total, correct = 0, 0
    per_class = {i: [0, 0] for i in range(10)}  # 类别 -> [正确, 总数]

    for i in range(n):
        img_tensor, label = test_set[i]
        img28 = transforms.ToPILImage()(img_tensor)  # 28x28 灰度，黑底白字

        canvas = to_canvas(img28, scale=10, brush=brush)
        x = preprocess_image(canvas, normalize=(name == "CNN"))
        if x is None:
            continue

        with torch.no_grad():
            pred = model(x).argmax(dim=1).item()

        total += 1
        per_class[label][1] += 1
        if pred == label:
            correct += 1
            per_class[label][0] += 1

    acc = correct / total * 100
    print(f"\n模拟画板输入 {total} 张，准确率 {acc:.2f}%")

    print("\n分类别准确率（看是不是某几个数字特别容易被认错）:")
    worst = []
    for d in range(10):
        c, t = per_class[d]
        if t:
            a = c / t * 100
            print(f"  {d}: {c}/{t} = {a:.1f}%")
            worst.append((a, d))
    worst.sort()
    print("\n最差的三类:", ", ".join(f"{d}({a:.1f}%)" for a, d in worst[:3]))


if __name__ == "__main__":
    import sys
    b = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    main(n=300, brush=b)