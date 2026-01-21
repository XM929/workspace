# DCNv2 CUDA 扩展编译脚本
# 兼容 CUDA 10.2+
#
# 使用方法:
#   python setup.py build_ext --inplace
#
# 或者安装:
#   pip install .

import os
import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CppExtension

# 获取当前目录
this_dir = os.path.dirname(os.path.abspath(__file__))

# 检查 CUDA 是否可用
if torch.cuda.is_available():
    print(f"CUDA is available. CUDA version: {torch.version.cuda}")

    # CUDA 扩展源文件
    sources = [
        os.path.join(this_dir, 'cuda', 'dcn_v2_ext.cpp'),
        os.path.join(this_dir, 'cuda', 'dcn_v2_cuda.cu'),
    ]

    # CUDA 编译参数 - 兼容 CUDA 10.2
    extra_compile_args = {
        'cxx': ['-O3'],
        'nvcc': [
            '-O3',
            '-gencode=arch=compute_35,code=sm_35',  # Kepler (旧 GPU)
            '-gencode=arch=compute_50,code=sm_50',  # Maxwell
            '-gencode=arch=compute_60,code=sm_60',  # Pascal
            '-gencode=arch=compute_61,code=sm_61',  # Pascal
            '-gencode=arch=compute_70,code=sm_70',  # Volta
            '-gencode=arch=compute_75,code=sm_75',  # Turing
            # CUDA 10.2 支持到 compute_75
        ]
    }

    # 检查 CUDA 版本并添加更新的架构支持
    cuda_version = torch.version.cuda
    if cuda_version:
        major, minor = map(int, cuda_version.split('.')[:2])
        if major >= 11:
            # CUDA 11+ 支持 Ampere
            extra_compile_args['nvcc'].extend([
                '-gencode=arch=compute_80,code=sm_80',  # Ampere
                '-gencode=arch=compute_86,code=sm_86',  # Ampere
            ])
            if major >= 12 or (major == 11 and minor >= 8):
                # CUDA 11.8+ 支持 Ada/Hopper
                extra_compile_args['nvcc'].extend([
                    '-gencode=arch=compute_89,code=sm_89',  # Ada
                    '-gencode=arch=compute_90,code=sm_90',  # Hopper
                ])

    ext_modules = [
        CUDAExtension(
            name='dcnv2_cuda',
            sources=sources,
            extra_compile_args=extra_compile_args,
            include_dirs=[os.path.join(this_dir, 'cuda')],
        )
    ]

    print("Building CUDA extension...")

else:
    print("CUDA is not available. Building CPU-only version.")
    ext_modules = []

setup(
    name='dcnv2',
    version='1.0.0',
    description='DCNv2 (Deformable Convolutional Networks v2) for PyTorch',
    author='YOLOv8 DCNv2 Extension',
    packages=['dcnv2'],
    package_dir={'dcnv2': '.'},
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExtension},
    python_requires='>=3.7',
    install_requires=[
        'torch>=1.7.0',
        'torchvision>=0.8.0',
    ],
)
