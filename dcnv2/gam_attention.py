# -*- coding: utf-8 -*-
"""
GAM (Global Attention Mechanism) 全局注意力机制模块

GAM 同时关注通道注意力和空间注意力，用于增强特征表示

论文参考:
Global Attention Mechanism: Retain Information to Enhance Channel-Spatial Interactions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GAM_Channel(nn.Module):
    """
    GAM 通道注意力模块

    使用多层感知机（MLP）来捕获通道间的依赖关系

    Args:
        in_channels: 输入通道数
        gate_channels: 中间层通道数（用于压缩）
        num_layers: MLP 层数
    """

    def __init__(self, in_channels, gate_channels, num_layers=3):
        super().__init__()

        self.gate_channels = gate_channels

        # 构建 MLP
        layers = []
        for i in range(num_layers):
            if i == 0:
                # 输入层
                layers.append(nn.Linear(in_channels, gate_channels))
                layers.append(nn.LayerNorm(gate_channels))
                layers.append(nn.ReLU(inplace=True))
            elif i == num_layers - 1:
                # 输出层
                layers.append(nn.Linear(gate_channels, in_channels))
            else:
                # 中间层
                layers.append(nn.Linear(gate_channels, gate_channels))
                layers.append(nn.LayerNorm(gate_channels))
                layers.append(nn.ReLU(inplace=True))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        # x: (N, C, H, W)
        b, c, _, _ = x.size()

        # 全局平均池化
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)  # (N, C)

        # 通过 MLP
        y = self.mlp(y)  # (N, C)

        # Sigmoid 激活并重塑
        y = torch.sigmoid(y).view(b, c, 1, 1)  # (N, C, 1, 1)

        # 通道加权
        return x * y.expand_as(x)


class GAM_Spatial(nn.Module):
    """
    GAM 空间注意力模块

    使用卷积层来捕获空间位置的依赖关系

    Args:
        in_channels: 输入通道数
        out_channels: 中间卷积通道数（用于压缩）
        kernel_size: 卷积核大小
    """

    def __init__(self, in_channels, out_channels, kernel_size=7):
        super().__init__()

        if kernel_size % 2 == 0:
            kernel_size += 1

        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            out_channels, 1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=True
        )

    def forward(self, x):
        # x: (N, C, H, W)
        # 卷积 + BN + ReLU
        y = self.act(self.bn(self.conv1(x)))
        # 1x1 卷积到单通道
        y = torch.sigmoid(self.conv2(y))  # (N, 1, H, W)

        # 空间加权
        return x * y.expand_as(x)


class GAM(nn.Module):
    """
    GAM (Global Attention Mechanism) 全局注意力机制

    同时应用通道注意力和空间注意力

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数（用于兼容 ultralytics 格式）
        gate_channels: 通道注意力的中间层通道数
        spatial_channels: 空间注意力的中间卷积通道数
        kernel_size: 空间注意力的卷积核大小
        num_layers: 通道注意力 MLP 的层数
    """

    def __init__(self, in_channels, out_channels=None, gate_channels=None,
                 spatial_channels=None, kernel_size=7, num_layers=3):
        super().__init__()

        # out_channels 用于兼容 ultralytics，实际使用 in_channels
        c = in_channels

        # 默认参数设置
        if gate_channels is None:
            gate_channels = max(c // 2, 16)
        if spatial_channels is None:
            spatial_channels = max(c // 2, 16)

        self.channel_attention = GAM_Channel(c, gate_channels, num_layers)
        self.spatial_attention = GAM_Spatial(c, spatial_channels, kernel_size)

    def forward(self, x):
        # 先通道注意力，再空间注意力
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class C2f_GAM(nn.Module):
    """
    带 GAM 注意力的 C2f 模块

    在 C2f 输出后添加 GAM 注意力机制

    Args:
        c1: 输入通道数
        c2: 输出通道数
        n: Bottleneck 重复次数
        shortcut: 是否使用残差连接
        g: 分组数
        e: 扩展比例
        gate_channels: GAM 通道注意力的中间层通道数
        spatial_channels: GAM 空间注意力的中间卷积通道数
    """

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5,
                 gate_channels=None, spatial_channels=None):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0)
            for _ in range(n)
        )
        self.gam = GAM(c2, gate_channels=gate_channels,
                       spatial_channels=spatial_channels)

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        out = self.cv2(torch.cat(y, 1))
        return self.gam(out)  # 应用 GAM 注意力


# 导入 Conv 和 Bottleneck（用于 C2f_GAM）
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
    # 测试 GAM_Channel 模块
    print("=" * 60)
    print("测试 GAM_Channel 模块...")
    x = torch.randn(1, 64, 32, 32)
    gam_ch = GAM_Channel(64, 32)
    out = gam_ch(x)
    print(f"GAM_Channel 输入: {x.shape}")
    print(f"GAM_Channel 输出: {out.shape}")
    print("GAM_Channel 测试通过!")

    # 测试 GAM_Spatial 模块
    print("\n" + "=" * 60)
    print("测试 GAM_Spatial 模块...")
    gam_sp = GAM_Spatial(64, 32)
    out = gam_sp(x)
    print(f"GAM_Spatial 输入: {x.shape}")
    print(f"GAM_Spatial 输出: {out.shape}")
    print("GAM_Spatial 测试通过!")

    # 测试 GAM 模块
    print("\n" + "=" * 60)
    print("测试 GAM 模块...")
    gam = GAM(64)
    out = gam(x)
    print(f"GAM 输入: {x.shape}")
    print(f"GAM 输出: {out.shape}")
    print("GAM 测试通过!")

    # 测试 C2f_GAM 模块
    print("\n" + "=" * 60)
    print("测试 C2f_GAM 模块...")
    c2f_gam = C2f_GAM(64, 64, n=1)
    out = c2f_gam(x)
    print(f"C2f_GAM 输入: {x.shape}")
    print(f"C2f_GAM 输出: {out.shape}")
    print("C2f_GAM 测试通过!")

    # 统计参数量
    print("\n" + "=" * 60)
    print("参数量统计:")
    print(f"GAM_Channel: {sum(p.numel() for p in gam_ch.parameters()):,}")
    print(f"GAM_Spatial: {sum(p.numel() for p in gam_sp.parameters()):,}")
    print(f"GAM: {sum(p.numel() for p in gam.parameters()):,}")
    print(f"C2f_GAM: {sum(p.numel() for p in c2f_gam.parameters()):,}")

    # 对比 SE
    try:
        from se_attention import SE, C2f_SE
        se = SE(64)
        c2f_se = C2f_SE(64, 64, n=1)
        print(f"\n对比 SE 模块:")
        print(f"SE: {sum(p.numel() for p in se.parameters()):,}")
        print(f"C2f_SE: {sum(p.numel() for p in c2f_se.parameters()):,}")
    except:
        pass

    print("\n" + "=" * 60)
    print("所有测试通过!")
