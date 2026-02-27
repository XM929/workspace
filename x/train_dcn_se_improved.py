# -*- coding: utf-8 -*-
"""
使用 DCNv2 + SE 注意力改进版结构B的 YOLOv8 模型训练脚本

改进版结构B:
- Backbone 末端: C2f -> C2f_DCN (可变形卷积)
- Neck 结构: Concat → C2f → Upsample/Downsample → ... → C2f → SE → Detect
- 关键改进: SE 注意力只在 Detect 层之前应用，而非在每个 C2f 之后

理论优势:
  1. 让特征在 Neck 中自由流动和融合
  2. 最后才通过注意力突出重要特征
  3. 避免过早抑制融合后的特征信息

使用前准备:
1. 运行 register_all.py 注册所有模块（DCNv2 + SE + GAM）
2. (可选) 编译 CUDA 扩展以获得 GPU 加速

用法:
    python train_dcn_se_improved.py           # 检查模块可用性
    python train_dcn_se_improved.py --test    # 测试模型创建
    python train_dcn_se_improved.py --train   # 开始训练 (DCNv2 + SE 改进版)
    python train_dcn_se_improved.py --train --hyp configs/hyp_test_5epochs.yaml  # 使用5轮测试
"""

import os
import sys
import yaml
import torch
from pathlib import Path

# 添加 dcnv2 目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def check_dcn_available():
    """检查 DCNv2 和 SE 模块是否可用"""
    print("=" * 60)
    print("检查 DCNv2 + SE (改进版) 模块可用性...")
    print("=" * 60)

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
        from dcnv2 import DCNv2, C2f_DCN, SE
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

        # 测试 SE 模块
        print("\n测试 SE 注意力模块...")
        se = SE(64).to(device)
        out = se(x)
        print(f"SE 输入形状: {x.shape}")
        print(f"SE 输出形状: {out.shape}")
        print("SE test: PASSED")

    except Exception as e:
        print(f"模块检查错误: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("=" * 60)
    print("DCNv2 + SE (改进版) 检查完成，可以开始训练!")
    print("=" * 60)
    return True


def test_model_only():
    """仅测试模型创建，不进行训练"""
    from ultralytics import YOLO

    # 测试改进版 DCNv2 + SE 模型
    model_yaml = 'configs/yolov8_dcn_se_improved.yaml'
    if os.path.exists(model_yaml):
        try:
            print(f"\n加载 DCNv2+SE (改进版) 模型: {model_yaml}")
            model = YOLO(model_yaml)
            print("DCNv2+SE (改进版) 模型创建成功!")
            model.info()

            device = '0' if torch.cuda.is_available() else 'cpu'
            print(f"\n测试前向传播 (设备: {device})...")

            import numpy as np
            dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            results = model.predict(dummy_img, device=device, verbose=False)
            print("DCNv2+SE (改进版) Forward pass test: PASSED")
        except Exception as e:
            print(f"DCNv2+SE (改进版) 模型测试失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print(f"错误: 找不到 {model_yaml}")
        return False

    return True


def train_with_dcn_se_improved(hyp_path='configs/hyp_dcn_se.yaml'):
    """使用 DCNv2 + SE 改进版结构B 模型进行训练"""
    from ultralytics import YOLO

    # 加载超参数配置
    hyp_file = Path(hyp_path)
    if not hyp_file.exists():
        print(f"警告: 找不到超参数配置文件 {hyp_path}，使用默认参数")
        train_args = {}
    else:
        print(f"\n加载超参数配置: {hyp_path}")
        with open(hyp_file, 'r', encoding='utf-8') as f:
            train_args = yaml.safe_load(f)

    # 使用改进版配置文件
    model_yaml = train_args.pop('model', 'configs/yolov8_dcn_se_improved.yaml')

    # 移除不需要传递给 train() 的参数
    for key in ['task', 'mode', 'save_dir', 'cfg', 'tracker']:
        train_args.pop(key, None)

    if not os.path.exists(model_yaml):
        print(f"错误: 找不到模型配置文件 {model_yaml}")
        return

    print(f"\n加载模型配置: {model_yaml}")
    print("配置说明: SE 注意力只在 Detect 层之前应用")

    try:
        model = YOLO(model_yaml)
        print("模型创建成功!")
        print("\n模型结构摘要:")
        model.info()

        # 自动检测环境并更新数据集路径
        import platform
        if platform.system() == 'Linux' and os.path.exists('/workspace'):
            data_yaml = train_args.get('data', 'dataset_docker.yaml')
            if 'dataset_local.yaml' in data_yaml:
                data_yaml = data_yaml.replace('dataset_local.yaml', 'dataset_docker.yaml')
            print("检测到 Docker 环境，使用 dataset_docker.yaml")
        else:
            data_yaml = train_args.get('data', 'dataset_local.yaml')
            print("检测到本地环境，使用 dataset_local.yaml")

        train_args['data'] = data_yaml

        # 设置设备：强制根据实际 GPU 可用性设置
        if torch.cuda.is_available():
            if train_args.get('device') and train_args['device'] != 'cpu':
                train_args['device'] = train_args['device']
            else:
                train_args['device'] = '0'
            print(f"CUDA 可用，使用 GPU: {train_args['device']}")
        else:
            train_args['device'] = 'cpu'
            print("CUDA 不可用，使用 CPU 训练")

        # 打印关键训练参数
        print(f"\n训练参数:")
        print(f"  Epochs: {train_args.get('epochs', 100)}")
        print(f"  Batch: {train_args.get('batch', 16)}")
        print(f"  Image Size: {train_args.get('imgsz', 640)}")
        print(f"  Optimizer: {train_args.get('optimizer', 'auto')}")
        print(f"  Learning Rate: {train_args.get('lr0', 0.01)}")
        print(f"  Device: {train_args.get('device', 'cpu')}")
        print(f"  Data: {data_yaml}")

        print(f"\n开始训练 DCNv2 + SE (改进版结构B)...")

        results = model.train(**train_args)
        print("\n训练完成!")
        print(f"结果保存在: {train_args.get('project', 'results')}/{train_args.get('name', 'train')}/")

        return results

    except Exception as e:
        print(f"训练过程中出错: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == '__main__':
    print("=" * 60)
    print(" YOLOv8-DCNv2-SE (改进版结构B) 训练脚本")
    print("=" * 60)
    print(" 改进点:")
    print("   - Backbone: C2f_DCN (可变形卷积)")
    print("   - Neck: SE 只在 Detect 层之前应用")
    print("   - 优势: 让特征在 Neck 中自由流动和融合")
    print("=" * 60)

    # 检查模块是否可用
    if not check_dcn_available():
        print("\n模块不可用，请先运行:")
        print("  python register_all.py")
        sys.exit(1)

    # 命令行参数处理
    hyp_path = 'configs/hyp_dcn_se.yaml'  # 默认超参数文件

    if len(sys.argv) > 1:
        if sys.argv[1] == '--test':
            print("\n运行模型测试...")
            test_model_only()
        elif sys.argv[1] == '--train':
            # 检查是否有自定义超参数文件
            if len(sys.argv) > 2 and sys.argv[2] == '--hyp':
                hyp_path = sys.argv[3]
            print("\n开始训练 (DCNv2 + SE 改进版)...")
            train_with_dcn_se_improved(hyp_path)
        else:
            print(f"\n未知参数: {sys.argv[1]}")
            print("用法:")
            print("  python train_dcn_se_improved.py           # 检查模块可用性")
            print("  python train_dcn_se_improved.py --test    # 测试模型创建")
            print("  python train_dcn_se_improved.py --train   # 训练模型")
            print("  python train_dcn_se_improved.py --train --hyp <config.yaml>  # 使用自定义配置")
    else:
        print("\n用法:")
        print("  python train_dcn_se_improved.py           # 检查模块可用性")
        print("  python train_dcn_se_improved.py --test    # 测试模型创建")
        print("  python train_dcn_se_improved.py --train   # 训练模型")
        print("  python train_dcn_se_improved.py --train --hyp <config.yaml>  # 使用自定义配置")
        print("\n推荐训练配置:")
        print("  - 快速测试(5轮): configs/hyp_test_5epochs.yaml")
        print("  - 完整训练:     configs/hyp_dcn_se.yaml")
