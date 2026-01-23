# -*- coding: utf-8 -*-
"""
DCNv2 + SE 组合模块

结合可变形卷积 (DCNv2) 和 SE (Squeeze-and-Excitation) 注意力机制
用于增强 YOLOv8 的特征提取能力
"""

import torch
import torch.nn as nn
try:
    from .dcn_v2 import DCNv2Pack, Bottleneck_DCN
    from .se_attention import SE
except ImportError:
    from dcn_v2 import DCNv2Pack, Bottleneck_DCN
    from se_attention import SE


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


class Bottleneck_DCN_SE(nn.Module):
    """
    使用 DCNv2 的 Bottleneck 模块 + SE 注意力
    """

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = DCNv2Pack(c_, c2, k[1], 1, padding=k[1]//2, groups=g)
        self.se = SE(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        out = self.cv2(self.cv1(x))
        out = self.se(out)
        return x + out if self.add else out


class C2f_DCN_SE(nn.Module):
    """
    使用 DCNv2 + SE 的 C2f 模块

    在 Backbone 末端使用，结合可变形卷积和 SE 注意力机制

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
            Bottleneck_DCN_SE(self.c, self.c, shortcut, g, k=(3, 3), e=1.0)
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


if __name__ == '__main__':
    print("=" * 60)
    print("测试 DCNv2 + SE 模块")
    print("=" * 60)

    # 测试 Bottleneck_DCN_SE
    print("\n测试 Bottleneck_DCN_SE...")
    x = torch.randn(1, 64, 32, 32)
    bottleneck_dcn_se = Bottleneck_DCN_SE(64, 64)
    out = bottleneck_dcn_se(x)
    print(f"  输入: {x.shape}")
    print(f"  输出: {out.shape}")
    print(f"  参数量: {sum(p.numel() for p in bottleneck_dcn_se.parameters()):,}")
    print("  ✓ 测试通过!")

    # 测试 C2f_DCN_SE
    print("\n测试 C2f_DCN_SE...")
    c2f_dcn_se = C2f_DCN_SE(256, 256, n=3)
    x = torch.randn(1, 256, 32, 32)
    out = c2f_dcn_se(x)
    print(f"  输入: {x.shape}")
    print(f"  输出: {out.shape}")
    print(f"  参数量: {sum(p.numel() for p in c2f_dcn_se.parameters()):,}")
    print("  ✓ 测试通过!")

    # 对比不同模块
    print("\n" + "=" * 60)
    print("模块对比 (256通道, n=3)")
    print("=" * 60)
    print(f"{'模块名称':<25} {'参数量':<15}")
    print("-" * 60)

    # C2f (标准)
    try:
        from ultralytics.nn.modules.block import C2f
        c2f = C2f(256, 256, n=3)
        params = sum(p.numel() for p in c2f.parameters())
        print(f"{'C2f (标准)':<25} {params:<15,}")
    except:
        pass

    # C2f_DCN
    from dcn_v2 import C2f_DCN
    c2f_dcn = C2f_DCN(256, 256, n=3)
    params = sum(p.numel() for p in c2f_dcn.parameters())
    print(f"{'C2f_DCN':<25} {params:<15,}")

    # C2f_SE
    from se_attention import C2f_SE
    c2f_se = C2f_SE(256, 256, n=3)
    params = sum(p.numel() for p in c2f_se.parameters())
    print(f"{'C2f_SE':<25} {params:<15,}")

    # C2f_DCN_SE
    params = sum(p.numel() for p in c2f_dcn_se.parameters())
    print(f"{'C2f_DCN_SE':<25} {params:<15,}")

    print("\n" + "=" * 60)
    print("所有测试通过!")
    print("=" * 60)
