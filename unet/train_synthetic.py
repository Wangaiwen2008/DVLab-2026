# -*- coding: utf-8 -*-
"""
U-Net 训练 + 跳跃连接对照实验（自造数据）

数据怎么来的（故意做得不好学，否则一上来 IoU 就 1.0，什么也验证不了）：
  背景：土黄底色，每张图颜色不同，叠一层低频明暗变化（模拟光照不均）和颗粒噪声
  目标：2~5 个随机旋转的椭圆"叶片"，颜色刻意做得和背景接近
  干扰：随机撒一些颜色接近叶片的小块"石头"，真值里标成背景
        —— 这一项最狠，模型必须靠形状和位置关系判断，不能只看颜色

两个配置各训一次：
  with skip    标准 U-Net，扩张路径每一步都拼接左侧同尺度特征
  without skip 去掉拼接，只靠转置卷积自己放大
对照能直接回答"跳跃连接到底解决了什么问题"。

运行：python train_synthetic.py
产出：train_log.txt / curve.png / pred_grid.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from model import UNet

IMG = 96
N_TRAIN, N_VAL = 480, 60
EPOCHS = 14
BATCH = 8
LR = 1e-3


def _blur(a, passes=2):
    """几次 3x3 均值滤波，手写而不是调 scipy，免得再装依赖"""
    for _ in range(passes):
        p = np.pad(a, ((1, 1), (1, 1), (0, 0)), mode="edge")
        a = sum(p[i:i + a.shape[0], j:j + a.shape[1]] for i in range(3) for j in range(3)) / 9.0
    return a


def _ellipse(yy, xx, cy, cx, ry, rx, theta):
    dy, dx = yy - cy, xx - cx
    u = dx * np.cos(theta) + dy * np.sin(theta)
    v = -dx * np.sin(theta) + dy * np.cos(theta)
    return (u / rx) ** 2 + (v / ry) ** 2 <= 1.0


def make_sample(rng):
    yy, xx = np.mgrid[0:IMG, 0:IMG]

    # --- 背景：每张图一个随机土色 + 低频光照 + 噪声 ---
    soil = np.array([rng.uniform(105, 150), rng.uniform(92, 125), rng.uniform(62, 95)])
    ill = rng.uniform(0.75, 1.0, size=(IMG // 16, IMG // 16, 1))
    ill = np.repeat(np.repeat(ill, 16, axis=0), 16, axis=1)
    ill = _blur(ill, passes=3)
    img = soil[None, None, :] * ill + rng.normal(0, 12, size=(IMG, IMG, 3))

    # --- 叶片：颜色只比背景绿一点，对比度刻意压低 ---
    mask = np.zeros((IMG, IMG), dtype=np.float32)
    for _ in range(rng.integers(2, 6)):
        cy, cx = rng.integers(14, IMG - 14, size=2)
        ry, rx = rng.integers(5, 16, size=2)
        m = _ellipse(yy, xx, cy, cx, ry, rx, rng.uniform(0, np.pi))
        mask[m] = 1.0

    leaf = soil + np.array([rng.uniform(-15, 5), rng.uniform(28, 55), rng.uniform(-15, 10)])
    # 边缘羽化 + 一点内部纹理，让边界不是一刀切
    soft = np.clip(mask + rng.normal(0, 0.06, size=mask.shape), 0, 1)
    texture = rng.normal(0, 10, size=(IMG, IMG, 3))
    img = img * (1 - soft[..., None]) + (leaf[None, None, :] + texture) * soft[..., None]

    # --- 干扰项：颜色接近叶片的小石头，但真值是背景 ---
    for _ in range(rng.integers(0, 4)):
        cy, cx = rng.integers(8, IMG - 8, size=2)
        r = rng.integers(3, 7)
        m = _ellipse(yy, xx, cy, cx, r, r, 0)
        stone = leaf + np.array([rng.uniform(5, 25), rng.uniform(-25, 5), rng.uniform(25, 45)])
        img[m] = stone[None, :] + rng.normal(0, 8, size=(int(m.sum()), 3))

    img = np.clip(img, 0, 255).astype(np.float32) / 255.0
    return img.transpose(2, 0, 1), mask[None]


def make_dataset(n, seed):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(n):
        x, y = make_sample(rng)
        xs.append(x)
        ys.append(y)
    return torch.tensor(np.stack(xs)), torch.tensor(np.stack(ys))


@torch.no_grad()
def evaluate(model, xs, ys, device, loss_fn):
    model.eval()
    preds, total_iou, total_loss = [], 0.0, 0.0
    for i in range(0, len(xs), BATCH):
        xb, yb = xs[i:i + BATCH].to(device), ys[i:i + BATCH].to(device)
        logits = model(xb)
        total_loss += loss_fn(logits, yb).item() * len(xb)
        pred = (torch.sigmoid(logits) > 0.5).float()
        inter = (pred * yb).sum(dim=(1, 2, 3))
        union = ((pred + yb) > 0).float().sum(dim=(1, 2, 3))
        total_iou += (inter / union.clamp(min=1)).sum().item()
        preds.append(pred.cpu())
    return total_loss / len(xs), total_iou / len(xs), torch.cat(preds)


def run(use_skip, train_x, train_y, val_x, val_y, device, loss_fn):
    torch.manual_seed(0)
    model = UNet(use_skip=use_skip).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    tag = "with skip" if use_skip else "no skip"

    losses, ious = [], []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(train_x))
        run_loss = 0.0
        for i in range(0, len(train_x), BATCH):
            idx = perm[i:i + BATCH]
            xb, yb = train_x[idx].to(device), train_y[idx].to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(idx)
        train_loss = run_loss / len(train_x)
        val_loss, iou, _ = evaluate(model, val_x, val_y, device, loss_fn)
        losses.append((train_loss, val_loss))
        ious.append(iou)
        print(f"  [{tag}] epoch {epoch:>2}/{EPOCHS}: train {train_loss:.4f} "
              f"val {val_loss:.4f} IoU {iou:.3f}")

    _, final_iou, preds = evaluate(model, val_x, val_y, device, loss_fn)
    return model, losses, ious, final_iou, preds, tag


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    train_x, train_y = make_dataset(N_TRAIN, seed=1)
    val_x, val_y = make_dataset(N_VAL, seed=999)
    print(f"训练集 {tuple(train_x.shape)}，验证集 {tuple(val_x.shape)}")
    print(f"验证集里叶片像素占比: {(val_y.mean() * 100).item():.1f}%")

    loss_fn = nn.BCEWithLogitsLoss()
    model_s, losses_s, ious_s, iou_s, preds_s, _ = run(True, train_x, train_y, val_x, val_y, device, loss_fn)
    model_n, losses_n, ious_n, iou_n, preds_n, _ = run(False, train_x, train_y, val_x, val_y, device, loss_fn)

    # ---------- 曲线 ----------
    plt.rcParams.update({"font.family": "DejaVu Sans",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), dpi=200)
    ep = range(1, EPOCHS + 1)
    axes[0].plot(ep, [l[0] for l in losses_s], lw=2, color="#3F6E8C", label="train (with skip)")
    axes[0].plot(ep, [l[1] for l in losses_s], lw=2, color="#3F6E8C", ls="--", label="val (with skip)")
    axes[0].plot(ep, [l[1] for l in losses_n], lw=2, color="#C0803A", ls="--", label="val (no skip)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].set_title("Loss", fontsize=10)
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].grid(alpha=0.25)

    axes[1].plot(ep, ious_s, marker="o", ms=3, lw=2, color="#3F8C6E", label=f"with skip ({iou_s:.3f})")
    axes[1].plot(ep, ious_n, marker="s", ms=3, lw=2, color="#C0803A", label=f"no skip ({iou_n:.3f})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation IoU")
    axes[1].set_title("Boundary quality", fontsize=10)
    axes[1].legend(frameon=False, fontsize=7)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig("curve.png")
    plt.close(fig)

    # ---------- 预测图：真值 vs 两种配置 ----------
    fig, axes = plt.subplots(4, 4, figsize=(6.4, 6.4), dpi=160)
    for r in range(4):
        axes[r, 0].imshow(val_x[r].permute(1, 2, 0).numpy())
        axes[r, 1].imshow(val_y[r, 0].numpy(), cmap="Greens", vmin=0, vmax=1)
        axes[r, 2].imshow(preds_s[r, 0].numpy(), cmap="Greens", vmin=0, vmax=1)
        axes[r, 3].imshow(preds_n[r, 0].numpy(), cmap="Greens", vmin=0, vmax=1)
        for c in range(4):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
    for c, name in enumerate(["Image", "Ground truth", "With skip", "No skip"]):
        axes[0, c].set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig("pred_grid.png")
    plt.close(fig)

    log = [f"设备: {device}",
           f"训练集 {N_TRAIN} / 验证集 {N_VAL}，{IMG}x{IMG}，叶片像素占比 {(val_y.mean() * 100).item():.1f}%",
           f"U-Net 参数量 {sum(p.numel() for p in model_s.parameters()):,}，"
           f"{EPOCHS} epochs，batch {BATCH}，lr {LR}",
           ""]
    for tag, ious in (("with skip", ious_s), ("no skip", ious_n)):
        log.append(f"{tag}: " + " ".join(f"{v:.3f}" for v in ious))
    log += ["", f"最终验证集 IoU：有跳跃连接 {iou_s:.3f}，无跳跃连接 {iou_n:.3f}", ""]
    with open("train_log.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print(f"最终 IoU：with skip {iou_s:.3f} / no skip {iou_n:.3f}")
    print("已保存 curve.png / pred_grid.png / train_log.txt")


if __name__ == "__main__":
    main()