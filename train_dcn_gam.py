# -*- coding: utf-8 -*-
"""
YOLOv8 DCNv2 + GAM 训练脚本

这个脚本展示如何使用:
- DCNv2: backbone 末端 C2f 替换为 C2f_DCN
- GAM: Neck 特征融合后添加 GAM 注意力

使用前准备:
1. 运行 register_all.py 注册所有模块（DCNv2 + SE + GAM）
2. (可选) 编译 CUDA 扩展以获得 GPU 加速

用法:
    python train_dcn_gam.py             # 检查模块可用性
    python train_dcn_gam.py --test      # 测试模型创建
    python train_dcn_gam.py --train-gam # 训练 DCNv2 + GAM 模型
    python train_dcn_gam.py --train-gam --hyp configs/hyp_dcn_gam.yaml 

    # 2. 使用测试配置训练 5 轮docker
    python train_dcn_gam.py --train-gam --hyp configs/hyp_test_5epochs.yaml

使用docker验证:
docker run -it --rm -v "D:\\FT_YOLOV8_file\\workspace:/workspace" -w /workspace yolov8:v8.25.0 bash
python register_all.py
"""


# 继续训练：      yolo detect train resume model=results/yolov8_dcn_gam_experiment5/weights/last.pt
# 继续训练到200： yolo detect train resume model=results/yolov8_dcn_gam_experiment5/weights/last.pt epochs=200

import os
import sys
import yaml
import torch
from pathlib import Path

# 添加 dcnv2 目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def check_gam_available():
    """检查 DCNv2 和 GAM 模块是否可用"""
    print("=" * 50)
    print("检查 DCNv2 + GAM 模块可用性...")
    print("=" * 50)

    # 检查 PyTorch 版本
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"GPU 设备: {torch.cuda.get_device_name(0)}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 检查 DCNv2 模块
    try:
        from ultralytics.nn.modules.dcnv2.dcn_v2 import DCNv2, C2f_DCN
        print("\n✓ DCNv2 模块导入成功")

        # 测试 DCNv2
        print("\n测试 DCNv2 模块...")
        x = torch.randn(1, 64, 32, 32).to(device)
        dcn = DCNv2(64, 64, kernel_size=3, padding=1).to(device)
        out = dcn(x)
        print(f"  DCNv2 输入: {x.shape}")
        print(f"  DCNv2 输出: {out.shape}")

        c2f_dcn = C2f_DCN(64, 64, n=1).to(device)
        out = c2f_dcn(x)
        print(f"  C2f_DCN 输入: {x.shape}")
        print(f"  C2f_DCN 输出: {out.shape}")
        print("  ✓ DCNv2 测试通过")

    except Exception as e:
        print(f"✗ DCNv2 模块错误: {e}")
        return False

    # 检查 GAM 模块
    try:
        from ultralytics.nn.modules.block import GAM, C2f_GAM, GAM_Concat_C2f, C2f_DCN_GAM
        print("\n✓ GAM 模块导入成功")

        print("\n测试 GAM 模块...")
        x = torch.randn(1, 64, 32, 32).to(device)

        gam = GAM(64).to(device)
        out = gam(x)
        print(f"  GAM 输入: {x.shape}")
        print(f"  GAM 输出: {out.shape}")

        c2f_gam = C2f_GAM(64, 64, n=1).to(device)
        out = c2f_gam(x)
        print(f"  C2f_GAM 输入: {x.shape}")
        print(f"  C2f_GAM 输出: {out.shape}")
        print("  ✓ GAM 测试通过")

    except Exception as e:
        print(f"✗ GAM 模块错误: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n" + "=" * 50)
    print("DCNv2 + GAM 检查完成，可以开始训练!")
    print("=" * 50)
    return True


def test_model_only():
    """仅测试模型创建，不进行训练"""
    from ultralytics import YOLO

    # 测试 DCNv2 + GAM 模型
    model_yaml = 'configs/yolov8_dcn_gam.yaml'
    if os.path.exists(model_yaml):
        try:
            print(f"\n加载 DCNv2+GAM 模型: {model_yaml}")
            model = YOLO(model_yaml)
            print("DCNv2+GAM 模型创建成功!")
            model.info()

            device = '0' if torch.cuda.is_available() else 'cpu'
            print(f"\n测试前向传播 (设备: {device})...")

            import numpy as np
            dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
            results = model.predict(dummy_img, device=device, verbose=False)
            print("DCNv2+GAM Forward pass test: PASSED")
        except Exception as e:
            print(f"DCNv2+GAM 模型测试失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print(f"警告: 找不到 {model_yaml}")
        return False

    return True


def train_with_dcn_gam(hyp_path='configs/hyp_dcn_gam.yaml'):
    """使用 DCNv2 + GAM 模型进行训练"""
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

    # 先提取 model 配置（如果 hyp 文件中指定了）
    # 如果 hyp 文件没指定，使用默认的 DCNv2+GAM 模型
    model_yaml = train_args.pop('model', 'configs/yolov8_dcn_gam.yaml')

    # 移除不需要传递给 train() 的参数（但不包括 model，已经处理了）
    for key in ['task', 'mode', 'save_dir', 'cfg', 'tracker']:
        train_args.pop(key, None)

    if not os.path.exists(model_yaml):
        print(f"错误: 找不到模型配置文件 {model_yaml}")
        return

    print(f"\n加载模型配置: {model_yaml}")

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
        # 无论配置文件中设置什么，都检查实际的 CUDA 可用性
        if torch.cuda.is_available():
            # 配置文件中指定了设备号，使用指定的；否则使用 '0'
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

        print(f"\n开始训练...")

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
    print(" YOLOv8-DCNv2-GAM 训练脚本")
    print(" Backbone: C2f_DCN (可变形卷积)")
    print(" Neck: GAM (全局注意力机制)")
    print("=" * 60)

    # 检查模块是否可用
    if not check_gam_available():
        print("\n模块不可用，请先运行:")
        print("  python register_all.py")
        sys.exit(1)

    # 命令行参数处理
    hyp_path = 'configs/hyp_dcn_gam.yaml'  # 默认超参数文件

    if len(sys.argv) > 1:
        if sys.argv[1] == '--test':
            print("\n运行模型测试...")
            test_model_only()
        elif sys.argv[1] == '--train-gam':
            # 检查是否有自定义超参数文件
            if len(sys.argv) > 2 and sys.argv[2] == '--hyp':
                hyp_path = sys.argv[3]
            print("\n开始训练 (DCNv2 + GAM)...")
            train_with_dcn_gam(hyp_path)
        else:
            print(f"\n未知参数: {sys.argv[1]}")
            print("用法:")
            print("  python train_dcn_gam.py                    # 检查模块可用性")
            print("  python train_dcn_gam.py --test             # 测试模型创建")
            print("  python train_dcn_gam.py --train-gam        # 训练 DCNv2+GAM 模型（使用默认配置）")
            print("  python train_dcn_gam.py --train-gam --hyp <config.yaml>  # 使用自定义配置")
            print("\n默认超参数配置: configs/hyp_dcn_gam.yaml")
            print("修改训练参数请编辑该配置文件")
    else:
        print("\n用法:")
        print("  python train_dcn_gam.py                    # 检查模块可用性")
        print("  python train_dcn_gam.py --test             # 测试模型创建")
        print("  python train_dcn_gam.py --train-gam        # 训练 DCNv2+GAM 模型（使用默认配置）")
        print("  python train_dcn_gam.py --train-gam --hyp <config.yaml>  # 使用自定义配置")
        print("\n默认超参数配置: configs/hyp_dcn_gam.yaml")
        print("修改训练参数请编辑该配置文件")
        print("\n常用参数修改位置:")
        print("  - 第5行: epochs (训练轮数)")
        print("  - 第8行: batch (批次大小)")
        print("  - 第9行: imgsz (图像大小)")
        print("  - 第73行: lr0 (初始学习率)")
        print("  - 第90行: degrees (旋转角度)")
        print("  - 第91-96行: 数据增强参数")
