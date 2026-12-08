# -*- coding: utf-8 -*-
"""
任务三：MNIST 手写数字识别（CNN 版）

为什么要重训一遍：
上一版仓库里 mnist.py 训练的是全连接网络（SimpleNet），但 demo_app.py 里定义的是卷积网络（CNNNet），
两者 load_state_dict 一定对不上，Demo 打开就报 Missing keys。
所以这里补一个真正的 CNN 训练脚本，保存 mnist_cnn.pth，供 Demo 加载。

运行：python mnist_cnn.py
输出：mnist_cnn.pth（权重） + assets/mnist_curve.png（训练曲线） + assets/mnist_log.txt（日志）
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ASSETS = "assets"
EPOCHS = 3
BATCH_SIZE = 64
LR = 1e-3


class CNNNet(nn.Module):
    """两层卷积 + 两层全连接。名字和结构必须和 demo_app.py 完全一致。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)    # 28x28 -> 28x28
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)   # 28x28 -> 28x28
        self.pool = nn.MaxPool2d(2, 2)                             # 每池化一次边长减半
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))   # -> 16x14x14
        x = self.pool(self.relu(self.conv2(x)))   # -> 32x7x7
        x = x.view(x.size(0), -1)                 # 展平成 1568 维
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def main():
    os.makedirs(ASSETS, exist_ok=True)
    log_lines = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    msg = f"使用设备: {device}"
    if device.type == "cuda":
        msg += f" ({torch.cuda.get_device_name(0)})"
    print(msg)
    log_lines.append(msg)

    # 标准化：MNIST 的均值 0.1307、标准差 0.3081，
    # 减均值除方差能让梯度更稳定，这一步在上一版里是没有的
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    train_set = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=1000, shuffle=False, num_workers=0)

    model = CNNNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    train_losses, test_accs = [], []
    best_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(data), target)
            loss.backward()
            optimizer.step()
            running += loss.item()
            if (batch_idx + 1) % 300 == 0:
                print(f"  epoch {epoch}  batch {batch_idx + 1:>3}/{len(train_loader)}  "
                      f"loss {running / (batch_idx + 1):.4f}")
        train_loss = running / len(train_loader)
        train_losses.append(train_loss)

        # 测试
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                pred = model(data).argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)
        acc = 100.0 * correct / total
        test_accs.append(acc)
        best_acc = max(best_acc, acc)
        line = (f"epoch {epoch}: 训练 loss {train_loss:.4f}, 测试准确率 {acc:.2f}%, "
                f"用时 {time.time() - t0:.1f}s")
        print(line)
        log_lines.append(line)

    torch.save(model.state_dict(), "mnist_cnn.pth")
    log_lines.append(f"模型已保存到 mnist_cnn.pth，最高测试准确率 {best_acc:.2f}%")

    # ---------- 训练曲线：损失和准确率放两个子图，双 y 轴会让读图变累 ----------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), dpi=200)

    axes[0].plot(range(1, EPOCHS + 1), train_losses, marker="o", color="#4C6EA8", lw=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training loss")
    axes[0].set_title("CNN on MNIST: loss", fontsize=10)
    axes[0].grid(alpha=0.25)

    axes[1].plot(range(1, EPOCHS + 1), test_accs, marker="s", color="#C0803A", lw=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Test accuracy (%)")
    axes[1].set_title(f"CNN on MNIST: accuracy (best {best_acc:.2f}%)", fontsize=10)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "mnist_curve.png"))

    with open(os.path.join(ASSETS, "mnist_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"最高测试准确率 {best_acc:.2f}%，曲线已保存")


if __name__ == "__main__":
    main()