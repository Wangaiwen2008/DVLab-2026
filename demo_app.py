# -*- coding: utf-8 -*-
"""
任务四：手写数字识别 Demo（tkinter 画板 + 模型推理）

修复了上一版三个真问题：
1. **加载模型必崩**：上一版的 demo_app.py 里写死了 CNNNet，但 mnist.py 训练并存下来的是
   SimpleNet（全连接），load_state_dict 一定报 Missing keys。
   现在改成先读 state_dict 的 key，再决定搭哪个网络，两个文件都能加载。
   另外加了 map_location，在没有显卡的电脑上也不会报 CUDA 相关的错。
2. **"点识别会卡顿"的归因是错的**：模型只在程序启动时加载一次，不是每次点击都重载。
   真正的卡顿来自第一次推理要初始化 CUDA 上下文 + tkinter 主线程被计算占住。
   现在启动时先做一次空推理把上下文热起来，并显示每次识别的实际耗时。
3. **线条太粗就认错**：加了一个笔刷粗细滑块，默认 10 像素，可以自己调到最像自己的写法。

运行前要保证同目录下有 mnist_cnn.pth（由 mnist_cnn.py 生成）或 mnist_model.pth（旧的全连接权重）。
"""
import time
import tkinter as tk
from tkinter import messagebox

import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageOps

MODEL_FILES = ["mnist_cnn.pth", "mnist_model.pth"]


class CNNNet(nn.Module):
    """和 mnist_cnn.py 里的结构必须一模一样"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


class SimpleNet(nn.Module):
    """和旧版 mnist.py 里的全连接网络一致，用于兼容旧的 mnist_model.pth"""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        return self.fc2(self.relu(self.fc1(x)))


def preprocess_image(image, normalize=True):
    """
    把"白底黑字的灰度图"变成模型要的 28x28 张量。单独抽成函数，
    是为了能在 test_demo.py 里不打开窗口直接批量验证（Demo 效果到底行不行）。
    """
    bbox = image.getbbox()
    if bbox is None:
        return None

    img = image.crop(bbox)
    w, h = img.size
    scale = 20.0 / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    padded = Image.new("L", (28, 28), color=255)
    padded.paste(img, ((28 - new_w) // 2, (28 - new_h) // 2))

    binary = padded.point(lambda v: 0 if v < 128 else 255, "1").convert("L")
    inverted = ImageOps.invert(binary)

    tensor = torch.tensor(list(inverted.getdata()), dtype=torch.float32)
    tensor = tensor.view(1, 1, 28, 28) / 255.0
    if normalize:
        tensor = (tensor - 0.1307) / 0.3081
    return tensor


def load_any_model():
    """
    根据权重文件里的 key 判断该搭哪个网络。
    CNN 的权重里有 conv1.weight，全连接网络里只有 fc1.weight，很好区分。
    """
    for path in MODEL_FILES:
        try:
            state = torch.load(path, map_location="cpu")
        except FileNotFoundError:
            continue

        keys = list(state.keys())
        if any(k.startswith("conv1.") for k in keys):
            model, name = CNNNet(), "CNN"
        elif any(k.startswith("fc1.") for k in keys):
            model, name = SimpleNet(), "全连接"
        else:
            raise RuntimeError(f"{path} 里的 key 不认识：{keys[:4]}")

        model.load_state_dict(state)
        model.eval()
        return model, name, path

    raise FileNotFoundError("没找到模型权重，请先运行 mnist_cnn.py 训练一个")


class App:
    def __init__(self, root, model, model_name, model_path):
        self.root = root
        self.model = model
        self.canvas_size = 280
        # 新训练的 CNN 用了标准化，旧的全连接权重没用，这里要跟着权重走，否则输入分布对不上
        self.normalize = (model_name == "CNN")

        self.root.title(f"手写数字识别 — {model_name}（{model_path}）")
        root.configure(bg="#F4F1EC")

        header = tk.Label(root, text="在下面写出 0-9 中任意一个数字",
                          font=("Microsoft YaHei", 12), bg="#F4F1EC", fg="#3A3A3A")
        header.pack(pady=(12, 6))

        self.canvas = tk.Canvas(root, width=self.canvas_size, height=self.canvas_size,
                                bg="white", cursor="pencil", highlightthickness=1,
                                highlightbackground="#D8D2C8")
        self.canvas.pack(padx=20)

        # 笔刷粗细：直接对应"画得太粗被认成别的数字"这个问题
        brush_row = tk.Frame(root, bg="#F4F1EC")
        brush_row.pack(pady=8)
        tk.Label(brush_row, text="笔刷", font=("Microsoft YaHei", 9), bg="#F4F1EC").pack(side=tk.LEFT)
        self.brush = tk.IntVar(value=10)
        tk.Scale(brush_row, from_=4, to=24, orient=tk.HORIZONTAL, variable=self.brush,
                 length=140, showvalue=True, bg="#F4F1EC", highlightthickness=0).pack(side=tk.LEFT)

        btn_row = tk.Frame(root, bg="#F4F1EC")
        btn_row.pack(pady=4)
        tk.Button(btn_row, text="识别", command=self.predict, width=10,
                  font=("Microsoft YaHei", 10), bg="#3F6E8C", fg="white",
                  activebackground="#355C75", relief="flat").pack(side=tk.LEFT, padx=6)
        tk.Button(btn_row, text="清空", command=self.clear, width=10,
                  font=("Microsoft YaHei", 10), bg="#C9C2B6", fg="#2B2B2B",
                  relief="flat").pack(side=tk.LEFT, padx=6)

        self.result = tk.Label(root, text="等待输入", font=("Microsoft YaHei", 22, "bold"),
                               bg="#F4F1EC", fg="#8A8A8A")
        self.result.pack(pady=(10, 2))
        self.detail = tk.Label(root, text="", font=("Microsoft YaHei", 9),
                               bg="#F4F1EC", fg="#7A7A7A")
        self.detail.pack(pady=(0, 12))

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<Button-1>", self.paint)
        self.reset_image()

        # 预热一次，避免第一次点"识别"时感觉卡住
        with torch.no_grad():
            self.model(torch.zeros(1, 1, 28, 28))

    # ---------- 画板 ----------
    def reset_image(self):
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), color=255)
        self.draw = ImageDraw.Draw(self.image)

    def paint(self, event):
        r = self.brush.get() / 2
        box = [event.x - r, event.y - r, event.x + r, event.y + r]
        self.canvas.create_oval(*box, fill="black", outline="black")
        self.draw.ellipse(box, fill="black")

    def clear(self):
        self.canvas.delete("all")
        self.reset_image()
        self.result.config(text="等待输入", fg="#8A8A8A")
        self.detail.config(text="")

    # ---------- 预处理：这一步才是 Demo 的关键 ----------
    def preprocess(self):
        """
        MNIST 的规范做法（也解决了上一版识别全错的根因）：
        1. 裁掉空白，只留数字本身
        2. 等比缩放到 20x20（数字占满 20 像素）
        3. 放进 28x28 的正中间
        4. 反色：画板是白底黑字，MNIST 是黑底白字
        """
        return preprocess_image(self.image, normalize=self.normalize)

    def predict(self):
        tensor = self.preprocess()
        if tensor is None:
            messagebox.showinfo("提示", "画板上还没有内容，先写一个数字吧")
            return

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
        cost = (time.perf_counter() - t0) * 1000

        p, idx = probs.max(dim=0)
        top3 = probs.topk(3)
        detail = "，".join(f"{i.item()}:{v.item() * 100:.0f}%" for v, i in zip(top3.values, top3.indices))

        color = "#3F8C6E" if p.item() > 0.6 else "#C0803A"
        self.result.config(text=f"{idx.item()}", fg=color)
        self.detail.config(text=f"置信度 {p.item() * 100:.1f}% ｜ 前三：{detail} ｜ 用时 {cost:.1f} ms")


def main():
    try:
        model, name, path = load_any_model()
    except Exception as e:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("加载模型失败", str(e))
        return

    root = tk.Tk()
    root.geometry("360x560")
    App(root, model, name, path)
    root.mainloop()


if __name__ == "__main__":
    main()