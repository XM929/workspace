#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8训练脚本
使用此脚本在Docker容器内训练YOLOv8模型
"""

import torch
from ultralytics import YOLO

# 方法1: 使用配置文件训练
def train_with_config():
    """使用YAML配置文件训练"""
    model = YOLO('/workspace/models/yolov8n.pt')  # 加载预训练模型

    # 检查CUDA是否可用，如果不可用则覆盖配置文件中的设备设置
    if torch.cuda.is_available():
        print("CUDA可用，正在使用GPU进行训练...")
        device = 0
    else:
        print("CUDA不可用，正在使用CPU进行训练...")
        device = 'cpu'
    
    # 使用配置文件训练，但覆盖设备设置
    results = model.train(
        cfg='/workspace/train_custom.yaml',
        device=device  # 覆盖配置文件中的设备设置
    )

    return results

# 方法2: 使用命令行参数训练
def train_with_params():
    """使用Python参数训练"""
    # 可用模型: yolov8n.pt, yolov8m.pt, yolov8n-seg.pt, yolov8m-seg.pt等
    model = YOLO('/workspace/models/yolov8n.pt')  # 加载预训练模型

    # 强制使用CPU训练（因为Docker镜像中的PyTorch版本不支持RTX 3060）
    device = 'cpu'
    workers = 4  # CPU训练时使用适中的工作线程数
    print("使用CPU进行训练（Docker容器PyTorch版本限制）...")

    # 直接传递参数训练
    results = model.train(
        data='/workspace/dataset.yaml',
        epochs=100,
        imgsz=640,  # 使用标准图像尺寸
        batch=8,    # 减少批次大小以节省内存 (原为16)
        name='my_experiment',
        project='/workspace/results',
        device=device,   # 根据CUDA可用性动态设置设备
        workers=workers,  # 根据设备类型调整工作线程数
        patience=50,
        save=True,
        plots=True,
        amp=False,  # 禁用AMP以兼容RTX 3060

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

# 方法3: 验证模型
def validate_model(model_path):
    """验证训练好的模型"""
    model = YOLO(model_path)

    # 根据CUDA可用性设置设备
    device = 0 if torch.cuda.is_available() else 'cpu'
    workers = 2 if device == 'cpu' else 8
    
    results = model.val(
        data='/workspace/dataset.yaml',
        split='val',
        device=device,
        workers=workers
    )

    return results

# 方法4: 推理预测
def predict(model_path, source):
    """使用模型进行预测"""
    model = YOLO(model_path)
    
    # 根据CUDA可用性设置设备
    device = 0 if torch.cuda.is_available() else 'cpu'
    workers = 2 if device == 'cpu' else 8

    results = model.predict(
        source=source,
        save=True,
        save_txt=True,
        save_conf=True,
        project='/workspace/results',
        name='predictions',
        device=device,
        workers=workers
    )

    return results

if __name__ == '__main__':
    # 选择训练方法
    print("开始训练YOLOv8模型...")

    # 使用方法1: 配置文件训练
    # results = train_with_config()

    # 使用方法2: 参数训练
    results = train_with_params()

    print("训练完成！")
    print(f"结果保存在: /workspace/results")