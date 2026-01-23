# -*- coding: utf-8 -*-
"""
SE (Squeeze-and-Excitation) 注意力机制模块

用于 YOLOv8 Neck 特征融合后的通道注意力增强
"""

import torch
import torch.nn as nn


class SE(nn.Module):
    """
    Squeeze-and-Excitation 注意力模块

    通过全局平均池化获取通道描述符，然后通过两个全连接层学习通道间的依赖关系，
    最后用 sigmoid 激活生成通道注意力权重。

    Args:
        c1: 输入通道数
        c2: 输出通道数（未使用，为兼容 ultralytics 格式）
        ratio: 通道压缩比例，默认 16
    """

    def __init__(self, c1, c2=None, ratio=16, *args, **kwargs):
        super().__init__()
        # c2 参数用于兼容 ultralytics，实际使用 c1
        c = c1
        # 确保 ratio 不会导致通道数为 0
        if c // ratio == 0:
            ratio = c
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(c, c // ratio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c // ratio, c, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # Squeeze: 全局平均池化
        y = self.avgpool(x).view(b, c)
        # Excitation: FC -> ReLU -> FC -> Sigmoid
        y = self.fc(y).view(b, c, 1, 1)
        # Scale: 通道加权
        return x * y.expand_as(x)


class C2f_SE(nn.Module):
    """
    带 SE 注意力的 C2f 模块

    在 C2f 输出后添加 SE 注意力机制

    Args:
        c1: 输入通道数
        c2: 输出通道数
        n: Bottleneck 重复次数
        shortcut: 是否使用残差连接
        g: 分组数
        e: 扩展比例
    """

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0)
            for _ in range(n)
        )
        self.se = SE(c2)  # 添加 SE 注意力

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        return self.se(out)  # 应用 SE 注意力


# 导入 Conv 和 Bottleneck（用于 C2f_SE）
try:
    from ultralytics.nn.modules.conv import Conv
    from ultralytics.nn.modules.block import Bottleneck
except ImportError:
    # 如果导入失败，提供简单实现
    class Conv(nn.Module):
        """标准卷积模块：Conv2d + BN + SiLU"""
        default_act = nn.SiLU()

        def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
            super().__init__()
            self.conv = nn.Conv2d(c1, c2, k, s,
                                  p if p is not None else k // 2,
                                  groups=g, dilation=d, bias=False)
            self.bn = nn.BatchNorm2d(c2)
            self.act = self.default_act if act is True else act if isinstance(act, nn.Module) else nn.Identity()

        def forward(self, x):
            return self.act(self.bn(self.conv(x)))

    class Bottleneck(nn.Module):
        """标准 Bottleneck 模块"""
        def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
            super().__init__()
            c_ = int(c2 * e)
            self.cv1 = Conv(c1, c_, k[0], 1)
            self.cv2 = Conv(c_, c2, k[1], 1, g=g)
            self.add = shortcut and c1 == c2

        def forward(self, x):
            return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


if __name__ == '__main__':
    # 测试 SE 模块
    print("测试 SE 注意力模块...")
    x = torch.randn(1, 64, 32, 32)
    se = SE(64)
    out = se(x)
    print(f"SE 输入: {x.shape}")
    print(f"SE 输出: {out.shape}")
    print("SE 测试通过!")

    # 测试 C2f_SE 模块
    print("\n测试 C2f_SE 模块...")
    c2f_se = C2f_SE(64, 64, n=1)
    out = c2f_se(x)
    print(f"C2f_SE 输入: {x.shape}")
    print(f"C2f_SE 输出: {out.shape}")
    print("C2f_SE 测试通过!")
