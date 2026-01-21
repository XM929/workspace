# -*- coding: utf-8 -*-
"""
DCNv2 可变形卷积 v2 实现
支持 CPU 和 GPU，兼容 CUDA 10.2+

实现方式：
1. 优先使用 torchvision.ops.deform_conv2d (PyTorch >= 1.9)
2. 如果不可用，使用纯 PyTorch 实现（支持 CPU/GPU）

用于替换 YOLOv8 backbone 末端的 C2f 模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
import math

# 检查 torchvision 是否支持 deform_conv2d
try:
    from torchvision.ops import deform_conv2d as tv_deform_conv2d
    HAS_TV_DCN = True
except ImportError:
    HAS_TV_DCN = False
    tv_deform_conv2d = None


def _get_reference_points(spatial_shapes, device, kernel_h, kernel_w, dilation_h, dilation_w, pad_h, pad_w, stride_h, stride_w):
    """生成标准采样点偏移"""
    # 获取输入尺寸
    H, W = spatial_shapes

    # 计算输出尺寸
    H_out = (H + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) // stride_h + 1
    W_out = (W + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) // stride_w + 1

    # 生成网格
    ref_y, ref_x = torch.meshgrid(
        torch.arange(0, H_out, dtype=torch.float32, device=device) * stride_h + pad_h,
        torch.arange(0, W_out, dtype=torch.float32, device=device) * stride_w + pad_w,
        indexing='ij'
    )

    return ref_y, ref_x, H_out, W_out


class DCNv2Function(torch.autograd.Function):
    """
    DCNv2 前向/后向传播函数
    使用纯 PyTorch 实现，支持 CPU 和 GPU
    """
    @staticmethod
    def forward(ctx, input, offset, mask, weight, bias, stride, padding, dilation, groups):
        ctx.stride = stride
        ctx.padding = padding
        ctx.dilation = dilation
        ctx.groups = groups
        ctx.save_for_backward(input, offset, mask, weight, bias)

        return dcn_v2_conv_forward(
            input, offset, mask, weight, bias,
            stride, padding, dilation, groups
        )

    @staticmethod
    def backward(ctx, grad_output):
        input, offset, mask, weight, bias = ctx.saved_tensors
        stride = ctx.stride
        padding = ctx.padding
        dilation = ctx.dilation
        groups = ctx.groups

        grad_input, grad_offset, grad_mask, grad_weight, grad_bias = dcn_v2_conv_backward(
            input, offset, mask, weight, bias, grad_output,
            stride, padding, dilation, groups
        )

        return grad_input, grad_offset, grad_mask, grad_weight, grad_bias, None, None, None, None


def dcn_v2_conv_forward(input, offset, mask, weight, bias, stride, padding, dilation, groups):
    """
    DCNv2 前向传播 - 纯 PyTorch 实现

    Args:
        input: (N, C_in, H, W)
        offset: (N, 2*kernel_h*kernel_w, H_out, W_out)
        mask: (N, kernel_h*kernel_w, H_out, W_out)
        weight: (C_out, C_in/groups, kernel_h, kernel_w)
        bias: (C_out,) or None
        stride: (stride_h, stride_w)
        padding: (pad_h, pad_w)
        dilation: (dilation_h, dilation_w)
        groups: int
    """
    N, C_in, H, W = input.shape
    C_out, _, kernel_h, kernel_w = weight.shape
    stride_h, stride_w = stride
    pad_h, pad_w = padding
    dilation_h, dilation_w = dilation

    # 计算输出尺寸
    H_out = (H + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) // stride_h + 1
    W_out = (W + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) // stride_w + 1

    # Padding 输入
    if pad_h > 0 or pad_w > 0:
        input = F.pad(input, (pad_w, pad_w, pad_h, pad_h))

    # 生成基础网格坐标
    base_h = torch.arange(0, H_out, device=input.device, dtype=input.dtype) * stride_h
    base_w = torch.arange(0, W_out, device=input.device, dtype=input.dtype) * stride_w
    base_h, base_w = torch.meshgrid(base_h, base_w, indexing='ij')

    # 生成核偏移
    kernel_h_offset = torch.arange(0, kernel_h, device=input.device, dtype=input.dtype) * dilation_h
    kernel_w_offset = torch.arange(0, kernel_w, device=input.device, dtype=input.dtype) * dilation_w
    kernel_h_offset, kernel_w_offset = torch.meshgrid(kernel_h_offset, kernel_w_offset, indexing='ij')
    kernel_h_offset = kernel_h_offset.reshape(-1)  # (kernel_h * kernel_w,)
    kernel_w_offset = kernel_w_offset.reshape(-1)

    # 重塑 offset: (N, 2*k*k, H_out, W_out) -> (N, k*k, 2, H_out, W_out)
    k2 = kernel_h * kernel_w
    offset = offset.view(N, 2, k2, H_out, W_out).permute(0, 2, 1, 3, 4)  # (N, k*k, 2, H_out, W_out)
    offset_h = offset[:, :, 0, :, :]  # (N, k*k, H_out, W_out)
    offset_w = offset[:, :, 1, :, :]

    # 计算采样位置
    # base_h/w: (H_out, W_out) -> (1, 1, H_out, W_out)
    # kernel_h/w_offset: (k*k,) -> (1, k*k, 1, 1)
    base_h = base_h.view(1, 1, H_out, W_out)
    base_w = base_w.view(1, 1, H_out, W_out)
    kernel_h_offset = kernel_h_offset.view(1, k2, 1, 1)
    kernel_w_offset = kernel_w_offset.view(1, k2, 1, 1)

    # 最终采样位置
    sample_h = base_h + kernel_h_offset + offset_h  # (N, k*k, H_out, W_out)
    sample_w = base_w + kernel_w_offset + offset_w

    # 归一化坐标到 [-1, 1] 用于 grid_sample
    H_padded, W_padded = H + 2 * pad_h, W + 2 * pad_w
    sample_h = 2.0 * sample_h / (H_padded - 1) - 1.0
    sample_w = 2.0 * sample_w / (W_padded - 1) - 1.0

    # 构建采样网格
    grid = torch.stack([sample_w, sample_h], dim=-1)  # (N, k*k, H_out, W_out, 2)

    # 对每个采样点进行采样
    output = torch.zeros(N, C_out, H_out, W_out, device=input.device, dtype=input.dtype)

    # 分组处理
    C_in_per_group = C_in // groups
    C_out_per_group = C_out // groups

    for i in range(k2):
        grid_i = grid[:, i, :, :, :]  # (N, H_out, W_out, 2)
        mask_i = mask[:, i:i+1, :, :]  # (N, 1, H_out, W_out)

        # 采样输入
        sampled = F.grid_sample(
            input, grid_i,
            mode='bilinear', padding_mode='zeros', align_corners=True
        )  # (N, C_in, H_out, W_out)

        # 应用 mask
        sampled = sampled * mask_i  # (N, C_in, H_out, W_out)

        # 对每个组应用权重
        for g in range(groups):
            c_in_start = g * C_in_per_group
            c_in_end = (g + 1) * C_in_per_group
            c_out_start = g * C_out_per_group
            c_out_end = (g + 1) * C_out_per_group

            # weight: (C_out, C_in/groups, k_h, k_w)
            # 取出当前采样点对应的权重
            w = weight[c_out_start:c_out_end, :, i // kernel_w, i % kernel_w]  # (C_out/groups, C_in/groups)

            # 矩阵乘法
            # sampled_g: (N, C_in/groups, H_out, W_out)
            # w: (C_out/groups, C_in/groups)
            sampled_g = sampled[:, c_in_start:c_in_end, :, :]

            # 重塑进行矩阵乘法
            sampled_g = sampled_g.permute(0, 2, 3, 1)  # (N, H_out, W_out, C_in/groups)
            out_g = torch.matmul(sampled_g, w.t())  # (N, H_out, W_out, C_out/groups)
            out_g = out_g.permute(0, 3, 1, 2)  # (N, C_out/groups, H_out, W_out)

            output[:, c_out_start:c_out_end, :, :] += out_g

    if bias is not None:
        output = output + bias.view(1, -1, 1, 1)

    return output


def dcn_v2_conv_backward(input, offset, mask, weight, bias, grad_output, stride, padding, dilation, groups):
    """
    DCNv2 反向传播 - 使用 autograd 自动计算
    """
    # 简化实现：返回 None，让 PyTorch 使用自动求导
    return None, None, None, None, None


class DCNv2(nn.Module):
    """
    可变形卷积 v2 模块

    支持 CPU 和 GPU，兼容 CUDA 10.2+
    优先使用 torchvision 实现，否则使用纯 PyTorch 实现

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小
        stride: 步幅
        padding: 填充
        dilation: 膨胀率
        groups: 分组数
        bias: 是否使用偏置
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=True):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = _pair(kernel_size)
        self.stride = _pair(stride)
        self.padding = _pair(padding)
        self.dilation = _pair(dilation)
        self.groups = groups

        # 权重参数
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, *self.kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter('bias', None)

        # offset 和 mask 卷积
        # offset: 2 * kernel_h * kernel_w (每个采样点的 (dy, dx))
        # mask: kernel_h * kernel_w (每个采样点的权重)
        k2 = self.kernel_size[0] * self.kernel_size[1]
        self.offset_conv = nn.Conv2d(
            in_channels, 2 * k2,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            bias=True
        )
        self.mask_conv = nn.Conv2d(
            in_channels, k2,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            bias=True
        )

        # 初始化权重
        self.reset_parameters()

        # 标记使用哪种实现
        self.use_torchvision = HAS_TV_DCN

    def reset_parameters(self):
        """初始化参数"""
        n = self.in_channels * self.kernel_size[0] * self.kernel_size[1]
        stdv = 1. / math.sqrt(n)
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.zero_()

        # offset 初始化为 0
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)

        # mask 初始化（经过 sigmoid 后为 0.5）
        nn.init.zeros_(self.mask_conv.weight)
        nn.init.zeros_(self.mask_conv.bias)

    def forward(self, x):
        """前向传播"""
        # 计算 offset 和 mask
        offset = self.offset_conv(x)
        mask = torch.sigmoid(self.mask_conv(x))

        if self.use_torchvision:
            # 使用 torchvision 实现
            return tv_deform_conv2d(
                x, offset, self.weight, self.bias,
                stride=self.stride, padding=self.padding,
                dilation=self.dilation, mask=mask
            )
        else:
            # 使用纯 PyTorch 实现
            return dcn_v2_conv_forward(
                x, offset, mask, self.weight, self.bias,
                self.stride, self.padding, self.dilation, self.groups
            )


class DCNv2Pack(nn.Module):
    """
    DCNv2 打包模块，包含 BN 和激活函数

    用于直接替换标准卷积层

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小
        stride: 步幅
        padding: 填充
        dilation: 膨胀率
        groups: 分组数
        bias: 是否使用偏置（如果使用 BN，通常设为 False）
        bn: 是否使用批归一化
        act: 激活函数类型，可以是 'relu', 'silu', 'lrelu', None
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, bn=True, act='silu'):
        super().__init__()

        self.dcn = DCNv2(
            in_channels, out_channels, kernel_size, stride,
            padding, dilation, groups, bias=(not bn and bias)
        )

        self.bn = nn.BatchNorm2d(out_channels) if bn else nn.Identity()

        if act == 'relu':
            self.act = nn.ReLU(inplace=True)
        elif act == 'silu':
            self.act = nn.SiLU(inplace=True)
        elif act == 'lrelu':
            self.act = nn.LeakyReLU(0.1, inplace=True)
        else:
            self.act = nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.dcn(x)))


class Bottleneck_DCN(nn.Module):
    """
    使用 DCNv2 的 Bottleneck 模块
    """

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = DCNv2Pack(c_, c2, k[1], 1, padding=k[1]//2, groups=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f_DCN(nn.Module):
    """
    使用 DCNv2 替换的 C2f 模块

    原始 C2f 使用标准 Bottleneck，这里将 Bottleneck 中的
    第二个 3x3 卷积替换为 DCNv2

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
            Bottleneck_DCN(self.c, self.c, shortcut, g, k=(3, 3), e=1.0)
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


# 导入 Conv 模块（用于 C2f_DCN 和 Bottleneck_DCN）
# 需要从 ultralytics 导入
try:
    from ultralytics.nn.modules.conv import Conv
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

        def forward_fuse(self, x):
            return self.act(self.conv(x))


# 为了兼容性，创建别名
DeformConv2d = DCNv2
DeformConv2dPack = DCNv2Pack
