# -*- coding: utf-8 -*-
"""
任务三（基线）：全连接网络做 MNIST。

上一版仓库里只有这个思路（还被 README 说成"CNN 增强版"），但当时写的是"训练 2 轮"、
代码却是 range(10)。这一版把它固定成 3 轮，和 mnist_cnn.py 的轮数一致，方便直接对比。

保存的权重是 SimpleNet 结构（fc1 128 -> fc2 10），demo_app.py 能自动识别并加载。
"""
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

EPOCHS = 3
BATCH = 64
LR = 1e-3
SEED = 0


class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.fc2(self.relu(self.fc1(x)))


def get_loaders():
    # 全连接网络不需要标准化，但为了和卷积版公平对比，这里用同一套预处理
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    train_set = datasets.MNIST(root="./data", train=True, download=True, transform=tf)
    test_set = datasets.MNIST(root="./data", train=False, download=True, transform=tf)
    return (DataLoader(train_set, batch_size=BATCH, shuffle=True),
            DataLoader(test_set, batch_size=512, shuffle=False))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return correct / total


def main():
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")

    train_loader, test_loader = get_loaders()
    model = SimpleNet().to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"参数量: {n_param:,}")

    opt = optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    best = 0.0
    for ep in range(1, EPOCHS + 1):
        model.train()
        t0 = time.time()
        running, n_seen = 0.0, 0
        for i, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * y.size(0)
            n_seen += y.size(0)
            if i % 300 == 0:
                print(f"  epoch {ep}  batch {i}/{len(train_loader)}  loss {loss.item():.4f}")

        acc = evaluate(model, test_loader, device)
        best = max(best, acc)
        print(f"epoch {ep}: 训练 loss {running / n_seen:.4f}, 测试准确率 {acc * 100:.2f}%, "
              f"用时 {time.time() - t0:.1f}s")

    torch.save(model.state_dict(), "mnist_model.pth")
    print(f"模型已保存到 mnist_model.pth，最高测试准确率 {best * 100:.2f}%")


if __name__ == "__main__":
    main()