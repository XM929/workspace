# DCNv2 可变形卷积模块 + SE 注意力机制
# 支持 CPU 和 GPU，兼容 CUDA 10.2

from .dcn_v2 import DCNv2, DCNv2Pack, C2f_DCN
from .se_attention import SE, C2f_SE

__all__ = ['DCNv2', 'DCNv2Pack', 'C2f_DCN', 'SE', 'C2f_SE']
