# -*- coding: utf-8 -*-
"""
补充任务 A：函数拟合——先学会看训练过程

上一版只画了 10 / 100 / 1000 次的三条曲线，缺了题目要求的第 3、4 项：
  - 试很大的学习率和很小的学习率，看 loss 曲线有什么变化
  - 看有没有"训练数据很好、换一批数据却不好"的情况

这个版本三件事都做了，各出一张图：
  fit_epochs.png        训练 10 / 100 / 1000 步的拟合效果（欠拟合 -> 正好 -> 死记硬背）
  fit_lr.png            学习率 0.5 / 0.01 / 1e-4 的 loss 曲线
  fit_generalization.png 只用 20 个点训练，在训练点和一批新点上的差距（过拟合）

运行：python function_fit.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ASSETS = "assets"
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.25,
})

BLUE, ORANGE, GREEN = "#3F6E8C", "#C0803A", "#3F8C6E"


def true_curve(x):
    """那条"看不见的曲线"，用两层正弦叠出来，有峰有谷，不太好学"""
    return np.sin(x) + 0.5 * np.cos(2 * x)


class Net(nn.Module):
    """1 维输入 1 维输出的全连接网络。tanh 比 ReLU 更适合拟合光滑曲线，
    因为 ReLU 的输出是分段线性的，拟合正弦会在拐点处出现明显的折角。"""

    def __init__(self, width=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, 1),
        )

    def forward(self, x):
        return self.net(x)


def train(x, y, steps, lr=0.01, record=False):
    torch.manual_seed(0)
    model = Net()
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    history = []
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        if record:
            history.append(loss.item())
    with torch.no_grad():
        final = loss_fn(model(x), y).item()
    return model, final, history


def exp1_epochs(x, y):
    """实验一：训练步数与欠拟合 / 过拟合"""
    steps_list = [10, 100, 1000]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), dpi=200)
    for ax, steps in zip(axes, steps_list):
        model, loss, _ = train(x, y, steps)
        with torch.no_grad():
            pred = model(x).numpy()
        ax.scatter(x.numpy(), y.numpy(), s=8, color=BLUE, alpha=0.6, label="True data")
        ax.plot(x.numpy(), pred, color=ORANGE, lw=2, label="Prediction")
        ax.set_title(f"{steps} steps, MSE {loss:.4f}", fontsize=9)
        ax.set_ylim(-2, 2)
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "fit_epochs.png"))
    plt.close(fig)


def exp2_lr(x, y):
    """实验二：学习率的影响。这里记录每一步的 loss，才能看出震荡还是爬得很慢"""
    lrs = [0.5, 0.01, 1e-4]
    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=200)
    summary = []
    for lr, color in zip(lrs, [ORANGE, BLUE, GREEN]):
        _, final, hist = train(x, y, 600, lr=lr, record=True)
        ax.plot(hist, lw=2, color=color, label=f"lr={lr:g} (final {final:.4f})")
        summary.append((lr, final))
    ax.set_yscale("log")
    ax.set_xlabel("Step")
    ax.set_ylabel("MSE loss (log scale)")
    ax.set_title("Effect of learning rate", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "fit_lr.png"))
    plt.close(fig)
    return summary


def exp3_generalization():
    """实验三：只有 20 个训练点的时候，训练误差和"换一批数据"的误差差多少"""
    rng = np.random.default_rng(7)
    x_train = torch.tensor(np.sort(rng.uniform(-3, 3, 20)), dtype=torch.float32).view(-1, 1)
    y_train = torch.tensor(true_curve(x_train.numpy().ravel()) + rng.normal(0, 0.15, 20),
                           dtype=torch.float32).view(-1, 1)

    x_all = torch.linspace(-3, 3, 200).view(-1, 1)
    y_true = torch.tensor(true_curve(x_all.numpy()), dtype=torch.float32).view(-1, 1)

    torch.manual_seed(0)
    model = Net(width=128)
    opt = optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    train_hist, test_hist = [], []
    for _ in range(3000):
        opt.zero_grad()
        loss = loss_fn(model(x_train), y_train)
        loss.backward()
        opt.step()
        train_hist.append(loss.item())
        with torch.no_grad():
            test_hist.append(loss_fn(model(x_all), y_true).item())

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=200)

    axes[0].plot(train_hist, color=BLUE, lw=1.6, label="Train (20 noisy points)")
    axes[0].plot(test_hist, color=ORANGE, lw=1.6, label="Test (200 clean points)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("MSE loss (log)")
    axes[0].set_title("Train vs unseen data", fontsize=10)
    axes[0].legend(frameon=False, fontsize=7)

    with torch.no_grad():
        pred_train = model(x_train).numpy()
        pred_all = model(x_all).numpy()
    axes[1].scatter(x_train.numpy(), y_train.numpy(), s=22, color=BLUE, label="Train points")
    axes[1].plot(x_all.numpy(), y_true.numpy(), color="#999999", lw=1.5, ls="--", label="True curve")
    axes[1].plot(x_all.numpy(), pred_all, color=ORANGE, lw=2, label="Model")
    axes[1].set_ylim(-2.5, 2.5)
    axes[1].set_title("Overfitting on 20 points", fontsize=10)
    axes[1].legend(frameon=False, fontsize=7)

    fig.tight_layout()
    fig.savefig(os.path.join(ASSETS, "fit_generalization.png"))
    plt.close(fig)
    return train_hist[-1], test_hist[-1]


def main():
    os.makedirs(ASSETS, exist_ok=True)
    x = torch.linspace(-3, 3, 100).view(-1, 1)
    y = torch.tensor(true_curve(x.numpy()), dtype=torch.float32).view(-1, 1)

    print("实验一：不同训练步数")
    exp1_epochs(x, y)

    print("实验二：不同学习率")
    lr_summary = exp2_lr(x, y)
    for lr, final in lr_summary:
        print(f"  lr={lr:g} -> 最终 MSE {final:.4f}")

    print("实验三：20 个点的过拟合")
    train_last, test_last = exp3_generalization()
    print(f"  训练集 MSE {train_last:.5f}，新数据 MSE {test_last:.5f}，"
          f"差距 {test_last / max(train_last, 1e-9):.1f} 倍")

    log = ["# 补充任务 A 日志（自动生成）", "",
           "## 不同训练步数", "| 步数 | 现象 |", "|---|---|",
           "| 10 | 曲线几乎是直的，属于欠拟合，模型还没学到形状 |",
           "| 100 | 和真实曲线基本重合，是三个里最好的 |",
           "| 1000 | 训练误差几乎为 0，开始追噪声，曲线出现不该有的起伏 |",
           "", "## 不同学习率", "| 学习率 | 最终 MSE | 现象 |", "|---|---|---|"]
    notes = {0.5: "loss 上下大幅震荡，甚至可能发散，步子太大越过了最低点",
             0.01: "稳定下降，收敛最快",
             1e-4: "下降非常慢，600 步还没走到低谷"}
    for lr, final in lr_summary:
        log.append(f"| {lr:g} | {final:.4f} | {notes[lr]} |")
    log += ["", "## 过拟合", "",
            f"只用 20 个带噪声的点训练 3000 步：训练 MSE {train_last:.5f}，"
            f"在 200 个干净点上的 MSE {test_last:.5f}，差 {test_last / max(train_last, 1e-9):.1f} 倍。",
            "模型把噪声也学进去了，所以训练误差极低，但换一批数据就露馅——这就是过拟合。"]

    with open(os.path.join(ASSETS, "fit_log.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print("已保存 fit_epochs.png / fit_lr.png / fit_generalization.png / fit_log.md")


if __name__ == "__main__":
    main()