# -*- coding: utf-8 -*-
"""
YOLOv8 DCNv2 + SE 模型验证脚本

功能:
1. 在验证集上评估模型性能
2. 生成详细的评估报告
3. 可视化预测结果
4. 支持单张图片、文件夹、视频推理
5. 导出 JSON/CSV 格式结果

用法:
    # 验证模型
    python validate_dcn_se.py --model results/yolov8_dcn_se_experiment/weights/best.pt

    # 推理单张图片
    python validate_dcn_se.py --model best.pt --source test_image.jpg --predict

    # 推理整个文件夹
    python validate_dcn_se.py --model results/1yolov8_dcn_se_experiment/weights/best.pt --source dataset/jsjd_dataset/test/images/ --predict

    # 用最新模型直接在测试集图片上推理，生成预测结果
    python validate_dcn_se.py --latest --source dataset/jsjd_dataset/test/images/ --predict

"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from ultralytics import YOLO


def find_latest_model():
    """查找最新的训练模型"""
    results_dir = Path('results')
    if not results_dir.exists():
        print("错误: results 目录不存在")
        return None

    # 查找所有实验目录
    exp_dirs = [d for d in results_dir.iterdir() if d.is_dir() and 'dcn' in d.name.lower()]

    if not exp_dirs:
        print("错误: 未找到 DCN 相关的实验目录")
        return None

    # 按修改时间排序，获取最新的
    latest_dir = max(exp_dirs, key=lambda x: x.stat().st_mtime)

    # 优先使用 best.pt
    best_pt = latest_dir / 'weights' / 'best.pt'
    if best_pt.exists():
        print(f"找到最新模型: {best_pt}")
        return str(best_pt)

    # 如果没有 best.pt，使用 last.pt
    last_pt = latest_dir / 'weights' / 'last.pt'
    if last_pt.exists():
        print(f"找到最新模型: {last_pt}")
        return str(last_pt)

    print(f"错误: 在 {latest_dir} 中找不到模型文件")
    return None


def validate_model(model_path, data_yaml, args):
    """在验证集或测试集上评估模型"""
    print("\n" + "=" * 60)
    print(f"开始{'测试' if args.split == 'test' else '验证'}模型")
    print("=" * 60)
    print(f"模型: {model_path}")
    print(f"数据集: {data_yaml}")
    print(f"数据划分: {args.split} ({'测试集' if args.split == 'test' else '验证集'})")
    print(f"设备: {'GPU' if torch.cuda.is_available() else 'CPU'}")

    # 加载模型
    print("\n加载模型...")
    model = YOLO(model_path)

    # 显示模型信息
    print("\n模型结构摘要:")
    model.info()

    # 验证参数
    val_args = {
        'data': data_yaml,
        'split': args.split,  # 使用参数指定的 split (val 或 test)
        'batch': args.batch,
        'imgsz': args.imgsz,
        'device': 0 if torch.cuda.is_available() else 'cpu',
        'project': 'validation',
        'name': f'{Path(model_path).parent.parent.name}_{args.split}',  # 根据split命名文件夹
        'exist_ok': True,
        'save_json': args.save_json,
        'save_hybrid': False,
        'save_txt': args.save_txt,  # 添加 save_txt 参数支持
        'save_conf': args.save_txt,  # 保存置信度
        'conf': args.conf,
        'iou': args.iou,
        'max_det': args.max_det,
        'half': True if torch.cuda.is_available() else False,
        'plots': True,
        'verbose': True,
    }

    print(f"\n验证参数:")
    for key, value in val_args.items():
        print(f"  {key}: {value}")

    # 开始验证
    print("\n开始验证...")
    metrics = model.val(**val_args)

    # 打印结果
    print("\n" + "=" * 60)
    print("验证结果")
    print("=" * 60)
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP75:     {metrics.box.map75:.4f}")
    print(f"mAP (小目标):  {metrics.box.maps[0]:.4f}" if hasattr(metrics.box, 'maps') else "mAP (小目标):  N/A")
    print(f"mAP (中目标):  {metrics.box.maps[1]:.4f}" if hasattr(metrics.box, 'maps') and len(metrics.box.maps) > 1 else "mAP (中目标):  N/A")
    print(f"mAP (大目标):  {metrics.box.maps[2]:.4f}" if hasattr(metrics.box, 'maps') and len(metrics.box.maps) > 2 else "mAP (大目标):  N/A")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")
    print(f"处理速度: {metrics.speed['inference']:.2f} ms/张")

    # 保存结果到 JSON
    results_dict = {
        'model': model_path,
        'dataset': data_yaml,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'metrics': {
            'map50_95': float(metrics.box.map),
            'map50': float(metrics.box.map50),
            'map75': float(metrics.box.map75),
            'precision': float(metrics.box.mp),
            'recall': float(metrics.box.mr),
        },
        'speed': {
            'inference': float(metrics.speed['inference']),
            'preprocess': float(metrics.speed['preprocess']),
            'postprocess': float(metrics.speed['postprocess']),
        }
    }

    results_file = Path('validation') / val_args['name'] / 'metrics.json'
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存到: {results_file}")
    print(f"详细结果和图表保存在: validation/{val_args['name']}/")

    return metrics


def predict_images(model_path, source, args):
    """对图片/文件夹/视频进行推理"""
    print("\n" + "=" * 60)
    print("开始推理预测")
    print("=" * 60)
    print(f"模型: {model_path}")
    print(f"输入: {source}")

    # 加载模型
    print("\n加载模型...")
    model = YOLO(model_path)

    # 预测参数
    predict_args = {
        'source': source,
        'conf': args.conf,
        'iou': args.iou,
        'imgsz': args.imgsz,
        'device': 0 if torch.cuda.is_available() else 'cpu',
        'save': True,
        'save_txt': True,
        'save_conf': True,
        'save_crop': False,
        'show': False,
        'project': 'predictions',
        'name': f'{Path(model_path).stem}_pred',
        'exist_ok': True,
        'line_width': 2,
        'boxes': True,
        'verbose': True,
    }

    print(f"\n预测参数:")
    for key, value in predict_args.items():
        print(f"  {key}: {value}")

    # 开始预测
    print("\n开始预测...")
    results = model(**predict_args)

    # 统计结果
    print("\n" + "=" * 60)
    print("预测完成")
    print("=" * 60)

    # 如果是文件夹，统计总检测数
    if Path(source).is_dir():
        total_detections = sum(len(r.boxes) for r in results)
        print(f"处理图片数: {len(results)}")
        print(f"总检测目标数: {total_detections}")
        print(f"平均每张图: {total_detections / len(results):.1f} 个目标")

    print(f"\n结果已保存到: predictions/{predict_args['name']}/")

    return results


def benchmark_model(model_path, args):
    """对模型进行性能基准测试"""
    print("\n" + "=" * 60)
    print("模型性能基准测试")
    print("=" * 60)

    import time

    # 加载模型
    model = YOLO(model_path)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    # 创建测试输入
    imgsz = args.imgsz
    dummy_input = torch.randn(1, 3, imgsz, imgsz).to(device)

    # 预热
    print("\n预热...")
    for _ in range(10):
        with torch.no_grad():
            _ = model.predict(dummy_input, verbose=False)

    # 测试推理速度
    print("\n测试推理速度 (100次)...")
    torch.cuda.synchronize() if device == 'cuda' else None
    start = time.time()

    with torch.no_grad():
        for _ in range(100):
            _ = model.predict(dummy_input, verbose=False)

    torch.cuda.synchronize() if device == 'cuda' else None
    end = time.time()

    # 计算统计信息
    total_time = end - start
    avg_time = (total_time / 100) * 1000  # ms
    fps = 1000 / avg_time

    print(f"\n" + "=" * 60)
    print("基准测试结果")
    print("=" * 60)
    print(f"总时间: {total_time:.2f} s")
    print(f"平均推理时间: {avg_time:.2f} ms")
    print(f"FPS: {fps:.2f}")
    print(f"设备: {device}")

    # 模型大小
    if device == 'cuda':
        model_size = sum(p.numel() * p.element_size() for p in model.parameters())
        model_size_mb = model_size / (1024 * 1024)
        print(f"模型大小: {model_size_mb:.2f} MB")

    return {
        'avg_time_ms': avg_time,
        'fps': fps,
        'device': device,
    }


def main():
    parser = argparse.ArgumentParser(description='YOLOv8 DCNv2 + SE 验证脚本')
    parser.add_argument('--model', type=str, default=None, help='模型权重文件路径')
    parser.add_argument('--data', type=str, default='dataset_local.yaml', help='数据集配置文件')
    parser.add_argument('--source', type=str, default=None, help='推理输入（图片/文件夹/视频）')
    parser.add_argument('--latest', action='store_true', help='使用最新的训练模型')

    # 验证参数
    parser.add_argument('--split', type=str, default='val', choices=['val', 'test', 'train'], help='数据集划分 (val=验证集, test=测试集, train=训练集)')
    parser.add_argument('--batch', type=int, default=16, help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640, help='图像大小')
    parser.add_argument('--conf', type=float, default=0.1, help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.4, help='NMS IOU 阈值')
    parser.add_argument('--max-det', type=int, default=300, help='每张图最大检测数')
    parser.add_argument('--save-json', action='store_true', help='保存 COCO JSON 格式结果')

    # 推理参数
    parser.add_argument('--save-txt', action='store_true', help='保存预测结果为文本文件')
    parser.add_argument('--predict', action='store_true', help='运行预测模式')
    parser.add_argument('--benchmark', action='store_true', help='运行基准测试')

    args = parser.parse_args()

    # 确定模型路径
    model_path = args.model
    if args.latest:
        model_path = find_latest_model()
        if model_path is None:
            return
    elif model_path is None:
        print("错误: 请指定 --model 参数或使用 --latest")
        print("\n使用示例:")
        print("  python validate_dcn_se.py --model results/weights/best.pt")
        print("  python validate_dcn_se.py --latest")
        return

    # 检查模型文件是否存在
    if not Path(model_path).exists():
        print(f"错误: 模型文件不存在: {model_path}")
        return

    # 运行不同模式
    if args.benchmark:
        benchmark_model(model_path, args)
    elif args.predict:
        if args.source is None:
            print("错误: 预测模式需要指定 --source 参数")
            return
        predict_images(model_path, args.source, args)
    else:
        # 默认运行验证
        validate_model(model_path, args.data, args)


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print(" YOLOv8 DCNv2 + SE 验证脚本")
    print("=" * 60)

    # 检查环境
    print(f"\nPyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"GPU 设备: {torch.cuda.get_device_name(0)}")

    main()

    print("\n" + "=" * 60)
    print("执行完成!")
    print("=" * 60)
