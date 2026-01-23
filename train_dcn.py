# -*- coding: utf-8 -*-
"""
使用 DCNv2 + SE 注意力改进的 YOLOv8 模型训练脚本

这个脚本展示如何使用:
- DCNv2: backbone 末端 C2f 替换为 C2f_DCN
- SE: Neck 特征融合后添加 SE 注意力

使用前准备:
1. 运行 register_dcn.py 注册模块
2. (可选) 编译 CUDA 扩展以获得 GPU 加速

用法:
    python train_dcn.py           # 检查模块可用性
    python train_dcn.py --test    # 测试模型创建
    python train_dcn.py --train   # 开始训练 (DCNv2)
    python train_dcn.py --train-se  # 开始训练 (DCNv2 + SE)


使用docker验证
docker run -it --rm -v "D:\FT_YOLOV8_file\workspace:/workspace" -w /workspace yolov8:v8.25.0 bash
python register_dcn.py 

"""

import os
import sys
import torch

# 添加 dcnv2 目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def check_dcn_available():
    """检查 DCNv2 和 SE 模块是否可用"""
    print("=" * 50)
    print("检查 DCNv2 + SE 模块可用性...")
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

    # 检查 SE 注意力模块
    try:
        from dcnv2 import SE, C2f_SE
        print("\n测试 SE 注意力模块...")

        se = SE(64).to(device)
        out = se(x)
        print(f"SE 输入形状: {x.shape}")
        print(f"SE 输出形状: {out.shape}")
        print("SE test: PASSED")

        c2f_se = C2f_SE(64, 64, n=1).to(device)
        out = c2f_se(x)
        print(f"C2f_SE 输入形状: {x.shape}")
        print(f"C2f_SE 输出形状: {out.shape}")
        print("C2f_SE test: PASSED")

    except Exception as e:
        print(f"SE 注意力模块: 错误 - {e}")
        return False

    print("=" * 50)
    print("DCNv2 + SE 检查完成，可以开始训练!")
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

        # 自动检测环境，选择正确的数据集配置
        import platform
        if platform.system() == 'Linux' and os.path.exists('/workspace'):
            # Docker 环境
            data_yaml = 'dataset_docker.yaml'
            print("检测到 Docker 环境，使用 dataset_docker.yaml")
        else:
            # Windows 本地环境
            data_yaml = 'dataset_local.yaml'
            print("检测到本地环境，使用 dataset_local.yaml")

        # 训练参数
        train_args = {
            'data': data_yaml,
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

    # 测试 DCNv2 模型
    model_yaml = 'configs/yolov8_dcn.yaml'
    if os.path.exists(model_yaml):
        try:
            print(f"\n加载 DCNv2 模型: {model_yaml}")
            model = YOLO(model_yaml)
            print("DCNv2 模型创建成功!")
            model.info()

            device = '0' if torch.cuda.is_available() else 'cpu'    
            print(f"\n测试前向传播 (设备: {device})...")

            import numpy as np
            dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            results = model.predict(dummy_img, device=device, verbose=False)
            print("DCNv2 Forward pass test: PASSED")
        except Exception as e:
            print(f"DCNv2 模型测试失败: {e}")
            return False
    else:
        print(f"警告: 找不到 {model_yaml}")

    # 测试 DCNv2 + SE 模型
    model_se_yaml = 'configs/yolov8_dcn_se.yaml'
    if os.path.exists(model_se_yaml):
        try:
            print(f"\n加载 DCNv2+SE 模型: {model_se_yaml}")
            model_se = YOLO(model_se_yaml)
            print("DCNv2+SE 模型创建成功!")
            model_se.info()

            device = '0' if torch.cuda.is_available() else 'cpu'
            print(f"\n测试前向传播 (设备: {device})...")

            import numpy as np
            dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            results = model_se.predict(dummy_img, device=device, verbose=False)
            print("DCNv2+SE Forward pass test: PASSED")
        except Exception as e:
            print(f"DCNv2+SE 模型测试失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print(f"警告: 找不到 {model_se_yaml}")

    return True


def train_with_dcn_se():
    """使用 DCNv2 + SE 模型进行训练"""
    from ultralytics import YOLO

    model_yaml = 'configs/yolov8_dcn_se.yaml'

    if not os.path.exists(model_yaml):
        print(f"错误: 找不到模型配置文件 {model_yaml}")
        return

    print(f"\n加载模型配置: {model_yaml}")

    try:
        model = YOLO(model_yaml)
        print("模型创建成功!")
        print("\n模型结构摘要:")
        model.info()

        # 自动检测环境
        import platform
        if platform.system() == 'Linux' and os.path.exists('/workspace'):
            data_yaml = 'dataset_docker.yaml'
            print("检测到 Docker 环境，使用 dataset_docker.yaml")
        else:
            data_yaml = 'dataset_local.yaml'
            print("检测到本地环境，使用 dataset_local.yaml")

        train_args = {
            'data': data_yaml,
            'epochs': 100,
            'imgsz': 640,
            'batch': 16,
            'device': '0' if torch.cuda.is_available() else 'cpu',
            'workers': 4,
            'project': 'results',
            'name': 'yolov8_dcn_se_experiment',
            'exist_ok': True,
        }

        print(f"\n训练参数: {train_args}")
        print(f"\n开始训练...")

        results = model.train(**train_args)
        print("\n训练完成!")
        print(f"结果保存在: results/yolov8_dcn_se_experiment/")

        return results

    except Exception as e:
        print(f"训练过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == '__main__':
    print("=" * 60)
    print(" YOLOv8-DCNv2-SE 训练脚本")
    print(" Backbone: C2f_DCN (可变形卷积)")
    print(" Neck: SE (通道注意力)")
    print("=" * 60)

    # 检查模块是否可用
    if not check_dcn_available():
        print("\n模块不可用，请先运行:")
        print("  python register_dcn.py")
        sys.exit(1)

    # 命令行参数处理
    if len(sys.argv) > 1:
        if sys.argv[1] == '--test':
            print("\n运行模型测试...")
            test_model_only()
        elif sys.argv[1] == '--train':
            print("\n开始训练 (DCNv2)...")
            train_with_dcn()
        elif sys.argv[1] == '--train-se':
            print("\n开始训练 (DCNv2 + SE)...")
            train_with_dcn_se()
        else:
            print(f"\n未知参数: {sys.argv[1]}")
            print("用法:")
            print("  python train_dcn.py             # 检查模块可用性")
            print("  python train_dcn.py --test      # 测试模型创建")
            print("  python train_dcn.py --train     # 训练 DCNv2 模型")
            print("  python train_dcn.py --train-se  # 训练 DCNv2+SE 模型")
    else:
        print("\n用法:")
        print("  python train_dcn.py             # 检查模块可用性")
        print("  python train_dcn.py --test      # 测试模型创建")
        print("  python train_dcn.py --train     # 训练 DCNv2 模型")
        print("  python train_dcn.py --train-se  # 训练 DCNv2+SE 模型")
