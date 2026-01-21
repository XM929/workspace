#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8本地GPU训练脚本
使用本地conda环境和GPU进行训练
"""

import torch
from ultralytics import YOLO
import os

def train_local_gpu():
    """使用本地GPU训练"""
    print("=" * 60)
    print("  YOLOv8 本地GPU训练")
    print("=" * 60)
    print()

    # 检查CUDA
    if torch.cuda.is_available():
        print(f"✓ CUDA可用")
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"✓ 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        device = 0
        workers = 8
    else:
        print("⚠ CUDA不可用，将使用CPU训练")
        device = 'cpu'
        workers = 4

    print()

    # 设置工作目录
    workspace = r'D:\FT_YOLOV8_file\workspace'
    os.chdir(workspace)

    # 加载预训练模型
    model_path = os.path.join(workspace, 'models', 'yolov8n.pt')
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        print("将自动下载yolov8n.pt...")
        model = YOLO('yolov8n.pt')
    else:
        model = YOLO(model_path)

    # 数据集配置（使用本地路径版本）
    data_yaml = os.path.join(workspace, 'dataset_local.yaml')
    results_dir = os.path.join(workspace, 'results')

    print(f"数据集配置: {data_yaml}")
    print(f"结果目录: {results_dir}")
    print()
    print("开始训练...")
    print()

    # 训练参数
    results = model.train(
        data=data_yaml,
        epochs=100,
        imgsz=640,
        batch=8,
        name='local_gpu_experiment',
        project=results_dir,
        device=device,
        workers=workers,
        patience=50,
        save=True,
        plots=True,

        # 学习率参数
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,

        # 数据增强参数
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
    )

    return results

if __name__ == '__main__':
    try:
        results = train_local_gpu()
        print()
        print("=" * 60)
        print("  训练完成！")
        print("=" * 60)
        print(f"结果保存在: D:\\FT_YOLOV8_file\\workspace\\results")
    except Exception as e:
        print()
        print("=" * 60)
        print("  训练出错！")
        print("=" * 60)
        print(f"错误信息: {e}")
        import traceback
        traceback.print_exc()
