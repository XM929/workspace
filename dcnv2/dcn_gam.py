# -*- coding: utf-8 -*-
"""
DCNv2 + GAM 组合模块

结合可变形卷积 (DCNv2) 和全局注意力机制 (GAM)
用于增强 YOLOv8 的特征提取能力
"""

import torch
import torch.nn as nn
try:
    from .dcn_v2 import DCNv2Pack, Bottleneck_DCN
    from .gam_attention import GAM
except ImportError:
    from dcn_v2 import DCNv2Pack, Bottleneck_DCN
    from gam_attention import GAM


# 导入标准 Conv 和 Bottleneck
try:
    from ultralytics.nn.modules.conv import Conv
    from ultralytics.nn.modules.block import Bottleneck
except ImportError:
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


class Bottleneck_DCN_GAM(nn.Module):
    """
    使用 DCNv2 的 Bottleneck 模块 + GAM 注意力
    """

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = DCNv2Pack(c_, c2, k[1], 1, padding=k[1]//2, groups=g)
        self.gam = GAM(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        out = self.cv2(self.cv1(x))
        out = self.gam(out)
        return x + out if self.add else out


class C2f_DCN_GAM(nn.Module):
    """
    使用 DCNv2 + GAM 的 C2f 模块

    在 Backbone 末端使用，结合可变形卷积和全局注意力机制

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
            Bottleneck_DCN_GAM(self.c, self.c, shortcut, g, k=(3, 3), e=1.0)
            for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class GAM_Concat_C2f(nn.Module):
    """
    Concat → GAM → C2f 组合模块

    这是用户要求的模式：先拼接特征，然后通过 GAM 注意力机制加强特征融合，
    最后通过 C2f 提取特征。

    这个模块适用于 YOLOv8 Neck 中的上采样和拼接操作。

    Args:
        c1: 输入通道数（在 concat 后）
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

        # GAM 注意力机制（应用于 concat 后的特征）
        self.gam = GAM(
            c1,
            gate_channels=gate_channels,
            spatial_channels=spatial_channels
        )

        # C2f 模块
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            Bottleneck(self.c, self.c, shortcut, g, k=(3, 3), e=1.0)
            for _ in range(n)
        )

    def forward(self, x):
        # x 已经是 concat 后的特征
        # 先通过 GAM 注意力机制
        x = self.gam(x)

        # 然后通过 C2f
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


if __name__ == '__main__':
    print("=" * 60)
    print("测试 DCNv2 + GAM 模块")
    print("=" * 60)

    # 测试 Bottleneck_DCN_GAM
    print("\n测试 Bottleneck_DCN_GAM...")
    x = torch.randn(1, 64, 32, 32)
    bottleneck_dcn_gam = Bottleneck_DCN_GAM(64, 64)
    out = bottleneck_dcn_gam(x)
    print(f"  输入: {x.shape}")
    print(f"  输出: {out.shape}")
    print(f"  参数量: {sum(p.numel() for p in bottleneck_dcn_gam.parameters()):,}")
    print("  ✓ 测试通过!")

    # 测试 C2f_DCN_GAM
    print("\n测试 C2f_DCN_GAM...")
    c2f_dcn_gam = C2f_DCN_GAM(256, 256, n=3)
    x = torch.randn(1, 256, 32, 32)
    out = c2f_dcn_gam(x)
    print(f"  输入: {x.shape}")
    print(f"  输出: {out.shape}")
    print(f"  参数量: {sum(p.numel() for p in c2f_dcn_gam.parameters()):,}")
    print("  ✓ 测试通过!")

    # 测试 GAM_Concat_C2f
    print("\n测试 GAM_Concat_C2f (用户要求的模式: Concat → GAM → C2f)...")
    # 假设 concat 后的通道数
    gam_concat_c2f = GAM_Concat_C2f(512, 256, n=3)
    x = torch.randn(1, 512, 32, 32)
    out = gam_concat_c2f(x)
    print(f"  输入 (Concat 后): {x.shape}")
    print(f"  输出: {out.shape}")
    print(f"  参数量: {sum(p.numel() for p in gam_concat_c2f.parameters()):,}")
    print("  ✓ 测试通过!")

    # 对比不同模块
    print("\n" + "=" * 60)
    print("模块对比")
    print("=" * 60)
    print(f"{'模块名称':<25} {'输入通道':<10} {'输出通道':<10} {'参数量':<15}")
    print("-" * 60)

    # C2f (标准)
    try:
        from ultralytics.nn.modules.block import C2f
        c2f = C2f(512, 256, n=3)
        params = sum(p.numel() for p in c2f.parameters())
        print(f"{'C2f (标准)':<25} {'512':<10} {'256':<10} {params:<15,}")
    except:
        pass

    # C2f_GAM
    from gam_attention import C2f_GAM
    c2f_gam = C2f_GAM(512, 256, n=3)
    params = sum(p.numel() for p in c2f_gam.parameters())
    print(f"{'C2f_GAM':<25} {'512':<10} {'256':<10} {params:<15,}")

    # GAM_Concat_C2f
    params = sum(p.numel() for p in gam_concat_c2f.parameters())
    print(f"{'GAM_Concat_C2f':<25} {'512':<10} {'256':<10} {params:<15,}")

    # C2f_DCN_GAM
    params = sum(p.numel() for p in c2f_dcn_gam.parameters())
    print(f"{'C2f_DCN_GAM':<25} {'256':<10} {'256':<10} {params:<15,}")

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
