# -*- coding: utf-8 -*-
"""
U-Net 最小复现（对应我论文报告里读的 U-Net，2015，arXiv:1505.04597）

结构完全按论文画的 U 形来：
  左边收缩路径：每次 2x2 最大池化把图缩小一半，通道翻倍，负责"看懂这是什么"
  右边扩张路径：每次转置卷积把图放大一倍，通道减半，负责"还原到每个像素"
  中间的桥（跳跃连接）：把左边还没被池化掉的高分辨率特征直接拼到右边，
                        这就是论文里最关键的改动，也是我读论文时最没看懂的地方，
                        自己写一遍才明白它就是把两个特征图在通道维度 concat 起来。

跑在自造的"假农田"数据上：噪声背景 + 几个绿色色块当作叶片，
任务是给每个像素判断"是不是叶片"。这只是为了验证网络能不能跑通、能不能学出边界，
不代表真实的农业分割效果，这一点我在文档里写清楚了。
"""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """连续两个 3x3 卷积，每个后面跟 BN 和 ReLU。U-Net 的基本砖块。"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    """下采样：先池化再卷积，尺度减半、通道翻倍"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    """
    上采样 + 跳跃连接。
    先转置卷积把尺寸放大 2 倍，再和左边同尺度的特征在通道维拼起来（dim=1），
    所以进 DoubleConv 的通道数是 (上采样通道 + 跳跃连接通道)。
    """

    def __init__(self, in_ch, skip_ch, out_ch, use_skip=True):
        super().__init__()
        self.use_skip = use_skip
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        # 去掉跳跃连接时，进卷积的通道数就少一半——这个对照能说明"桥"到底带来了什么
        self.conv = DoubleConv((in_ch // 2 + skip_ch) if use_skip else (in_ch // 2), out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # 理论上尺寸一定对得上，但输入尺寸不是 16 的倍数时会差 1 个像素，
        # 这里做一次对齐，避免 concat 报 "size mismatch"（我第一版就是这么挂的）
        if x.shape[-2:] != skip.shape[-2:]:
            x = nn.functional.interpolate(x, size=skip.shape[-2:], mode="nearest")
        if self.use_skip:
            x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base=16, use_skip=True):
        super().__init__()
        self.inc = DoubleConv(in_ch, base)              # 96x96
        self.d1 = Down(base, base * 2)                  # 48x48
        self.d2 = Down(base * 2, base * 4)              # 24x24
        self.d3 = Down(base * 4, base * 8)              # 12x12
        self.u1 = Up(base * 8, base * 4, base * 4, use_skip)   # 24x24
        self.u2 = Up(base * 4, base * 2, base * 2, use_skip)   # 48x48
        self.u3 = Up(base * 2, base, base, use_skip)           # 96x96
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.d1(x1)
        x3 = self.d2(x2)
        x4 = self.d3(x3)
        x = self.u1(x4, x3)
        x = self.u2(x, x2)
        x = self.u3(x, x1)
        return self.out(x)