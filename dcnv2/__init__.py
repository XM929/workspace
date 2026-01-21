# DCNv2 可变形卷积模块
# 支持 CPU 和 GPU，兼容 CUDA 10.2

from .dcn_v2 import DCNv2, DCNv2Pack, C2f_DCN

__all__ = ['DCNv2', 'DCNv2Pack', 'C2f_DCN']
