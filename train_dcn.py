# -*- coding: utf-8 -*-
"""
使用 DCNv2 改进的 YOLOv8 模型训练脚本

这个脚本展示如何使用将 backbone 末端 C2f 替换为 DCNv2 的 YOLOv8 模型进行训练。

使用前准备:
1. 运行 register_dcn.py 注册 DCNv2 模块
2. (可选) 编译 CUDA 扩展以获得 GPU 加速

用法:
    python train_dcn.py
"""

import os
import sys
import torch

# 添加 dcnv2 目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def check_dcn_available():
    """检查 DCNv2 是否可用"""
    print("=" * 50)
    print("检查 DCNv2 可用性...")
    print("=" * 50)

    # 检查 PyTorch 版本
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"GPU 设备: {torch.cuda.get_device_name(0)}")

    # 检查 torchvision deform_conv2d
    try:
        from torchvision.ops import deform_conv2d
        print("torchvision.ops.deform_conv2d: OK")
        has_tv_dcn = True
    except ImportError:
        print("torchvision.ops.deform_conv2d: 不可用 (将使用纯 PyTorch 实现)")
        has_tv_dcn = False

    # 检查自定义 DCNv2 模块
    try:
        from dcnv2 import DCNv2, C2f_DCN
        print("DCNv2 module: OK")

        # 测试模块
        print("\n测试 DCNv2 模块...")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        x = torch.randn(1, 64, 32, 32).to(device)

        dcn = DCNv2(64, 64, kernel_size=3, padding=1).to(device)
        out = dcn(x)
        print(f"DCNv2 输入形状: {x.shape}")
        print(f"DCNv2 输出形状: {out.shape}")
        print("DCNv2 test: PASSED")

        c2f_dcn = C2f_DCN(64, 64, n=1).to(device)
        out = c2f_dcn(x)
        print(f"C2f_DCN 输入形状: {x.shape}")
        print(f"C2f_DCN 输出形状: {out.shape}")
        print("C2f_DCN test: PASSED")

    except Exception as e:
        print(f"自定义 DCNv2 模块: 错误 - {e}")
        return False

    print("=" * 50)
    print("DCNv2 检查完成，可以开始训练!")
    print("=" * 50)
    return True


def train_with_dcn():
    """使用 DCNv2 模型进行训练"""
    from ultralytics import YOLO

    # 模型配置路径
    model_yaml = 'configs/yolov8_dcn.yaml'

    # 检查配置文件是否存在
    if not os.path.exists(model_yaml):
        print(f"错误: 找不到模型配置文件 {model_yaml}")
        print("请确保 configs/yolov8_dcn.yaml 文件存在")
        return

    print(f"\n加载模型配置: {model_yaml}")

    try:
        # 创建模型
        model = YOLO(model_yaml)
        print("模型创建成功!")

        # 显示模型信息
        print("\n模型结构摘要:")
        model.info()

        # 训练参数
        train_args = {
            'data': 'dataset.yaml',      # 数据集配置
            'epochs': 100,               # 训练轮数
            'imgsz': 640,                # 图像大小
            'batch': 16,                 # 批次大小
            'device': '0' if torch.cuda.is_available() else 'cpu',
            'workers': 4,
            'project': 'results',
            'name': 'yolov8_dcn_experiment',
            'exist_ok': True,
        }

        print(f"\n训练参数: {train_args}")
        print(f"\n开始训练...")

        # 开始训练
        results = model.train(**train_args)

        print("\n训练完成!")
        print(f"结果保存在: results/yolov8_dcn_experiment/")

        return results

    except Exception as e:
        print(f"训练过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_model_only():
    """仅测试模型创建，不进行训练"""
    from ultralytics import YOLO

    model_yaml = 'configs/yolov8_dcn.yaml'

    if not os.path.exists(model_yaml):
        print(f"错误: 找不到模型配置文件 {model_yaml}")
        return False

    try:
        print(f"加载模型: {model_yaml}")
        model = YOLO(model_yaml)

        print("\n模型创建成功!")
        model.info()

        # 测试前向传播
        device = '0' if torch.cuda.is_available() else 'cpu'
        print(f"\n测试前向传播 (设备: {device})...")

        import numpy as np
        dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

        results = model.predict(dummy_img, device=device, verbose=False)
        print("Forward pass test: PASSED")

        return True

    except Exception as e:
        print(f"模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    print("=" * 60)
    print(" YOLOv8-DCNv2 训练脚本")
    print(" Backbone 末端 C2f -> C2f_DCN (可变形卷积)")
    print("=" * 60)

    # 检查 DCNv2 是否可用
    if not check_dcn_available():
        print("\nDCNv2 模块不可用，请先运行:")
        print("  python register_dcn.py")
        sys.exit(1)

    # 命令行参数处理
    if len(sys.argv) > 1:
        if sys.argv[1] == '--test':
            # 仅测试模型
            print("\n运行模型测试...")
            test_model_only()
        elif sys.argv[1] == '--train':
            # 开始训练
            print("\n开始训练...")
            train_with_dcn()
        else:
            print(f"\n未知参数: {sys.argv[1]}")
            print("用法:")
            print("  python train_dcn.py          # 检查 DCNv2 可用性")
            print("  python train_dcn.py --test   # 测试模型创建")
            print("  python train_dcn.py --train  # 开始训练")
    else:
        print("\n用法:")
        print("  python train_dcn.py          # 检查 DCNv2 可用性")
        print("  python train_dcn.py --test   # 测试模型创建")
        print("  python train_dcn.py --train  # 开始训练")
