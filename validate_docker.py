# -*- coding: utf-8 -*-
"""
Docker 环境下的快速验证脚本

自动检测 Docker 环境并使用对应的数据集配置文件

用法:
    # 在 Docker 容器中运行
    python validate_docker.py

    # 验证并预测
    python validate_docker.py --predict

    # 基准测试
    python validate_docker.py --benchmark
"""

import os
import sys
import platform
import json
from pathlib import Path
from datetime import datetime

import torch
from ultralytics import YOLO


def check_docker_env():
    """检查是否在 Docker 环境中"""
    # 检查 /.dockerenv 文件
    if os.path.exists('/.dockerenv'):
        return True

    # 检查 /proc/1/cgroup
    try:
        with open('/proc/1/cgroup', 'r') as f:
            content = f.read()
            if 'docker' in content or 'kubepods' in content:
                return True
    except:
        pass

    return False


def get_data_config():
    """根据环境返回对应的数据集配置文件"""
    is_docker = check_docker_env()

    if is_docker:
        print("检测到 Docker 环境")
        return 'dataset_docker.yaml'
    else:
        print("检测到本地环境")
        return 'dataset_local.yaml'


def find_latest_model():
    """查找最新的训练模型"""
    results_dir = Path('results')

    if not results_dir.exists():
        print("错误: results 目录不存在")
        return None

    # 查找所有实验目录
    exp_dirs = [d for d in results_dir.iterdir()
                if d.is_dir() and 'dcn' in d.name.lower()]

    if not exp_dirs:
        print("错误: 未找到 DCN 相关的实验目录")
        print("\n可用的实验目录:")
        for d in results_dir.iterdir():
            if d.is_dir():
                print(f"  - {d.name}")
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


def validate_model(model_path, data_yaml):
    """在验证集上评估模型"""
    print("\n" + "=" * 60)
    print("模型验证")
    print("=" * 60)
    print(f"模型: {model_path}")
    print(f"数据集: {data_yaml}")
    print(f"设备: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    # 加载模型
    print("\n正在加载模型...")
    model = YOLO(model_path)

    # 显示模型信息
    print("\n模型结构:")
    model.info()

    # 验证参数
    device = 0 if torch.cuda.is_available() else 'cpu'

    print(f"\n开始验证...")
    metrics = model.val(
        data=data_yaml,
        split='val',
        batch=16,
        imgsz=640,
        device=device,
        project='validation',
        name='results',
        exist_ok=True,
        save_json=True,
        plots=True,
        verbose=True,
    )

    # 打印结果
    print("\n" + "=" * 60)
    print("验证结果")
    print("=" * 60)
    print(f"mAP50-95:  {metrics.box.map:.4f}")
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP75:      {metrics.box.map75:.4f}")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print(f"推理速度:   {metrics.speed['inference']:.2f} ms/张")

    # 保存结果到 JSON
    results_dict = {
        'model': model_path,
        'dataset': data_yaml,
        'environment': 'Docker' if check_docker_env() else 'Local',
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

    results_file = Path('validation/results/metrics.json')
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results_dict, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存到: {results_file}")

    return metrics


def predict_images(model_path, source):
    """对图片进行推理"""
    print("\n" + "=" * 60)
    print("推理预测")
    print("=" * 60)
    print(f"模型: {model_path}")
    print(f"输入: {source}")

    # 加载模型
    print("\n正在加载模型...")
    model = YOLO(model_path)

    device = 0 if torch.cuda.is_available() else 'cpu'

    # 预测
    print(f"\n开始预测...")
    results = model.predict(
        source=source,
        conf=0.25,
        iou=0.6,
        imgsz=640,
        device=device,
        save=True,
        save_txt=True,
        save_conf=True,
        project='predictions',
        name='results',
        exist_ok=True,
        line_width=2,
        verbose=True,
    )

    # 统计
    print("\n" + "=" * 60)
    print("预测完成")
    print("=" * 60)

    if Path(source).is_dir():
        total_detections = sum(len(r.boxes) for r in results)
        print(f"处理图片数: {len(results)}")
        print(f"总检测目标数: {total_detections}")
        if len(results) > 0:
            print(f"平均每张图: {total_detections / len(results):.1f} 个目标")

    print(f"\n结果已保存到: predictions/results/")

    return results


def benchmark_model(model_path):
    """性能基准测试"""
    print("\n" + "=" * 60)
    print("性能基准测试")
    print("=" * 60)

    import time

    model = YOLO(model_path)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    imgsz = 640
    dummy_input = torch.randn(1, 3, imgsz, imgsz).to(device)

    # 预热
    print("\n预热中...")
    for _ in range(10):
        with torch.no_grad():
            _ = model.predict(dummy_input, verbose=False)

    # 测试
    print("\n测试推理速度 (100次)...")
    if device == 'cuda':
        torch.cuda.synchronize()

    start = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = model.predict(dummy_input, verbose=False)

    if device == 'cuda':
        torch.cuda.synchronize()

    end = time.time()

    total_time = end - start
    avg_time = (total_time / 100) * 1000  # ms
    fps = 1000 / avg_time

    print(f"\n" + "=" * 60)
    print("基准测试结果")
    print("=" * 60)
    print(f"总时间:     {total_time:.2f} s")
    print(f"平均推理:   {avg_time:.2f} ms")
    print(f"FPS:        {fps:.2f}")
    print(f"设备:       {device}")

    return {
        'avg_time_ms': avg_time,
        'fps': fps,
        'device': device,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Docker 验证脚本')
    parser.add_argument('--model', type=str, default=None, help='模型路径')
    parser.add_argument('--data', type=str, default=None, help='数据集配置文件')
    parser.add_argument('--source', type=str, default=None, help='推理输入路径')
    parser.add_argument('--predict', action='store_true', help='运行预测模式')
    parser.add_argument('--benchmark', action='store_true', help='运行基准测试')

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print(" YOLOv8 DCNv2 + SE Docker 验证脚本")
    print("=" * 60)

    # 检查环境
    is_docker = check_docker_env()
    print(f"\n运行环境: {'Docker 容器' if is_docker else '本地环境'}")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"GPU 设备: {torch.cuda.get_device_name(0)}")

    # 获取数据集配置
    data_yaml = args.data or get_data_config()

    # 获取模型路径
    model_path = args.model
    if model_path is None:
        model_path = find_latest_model()
        if model_path is None:
            print("\n未找到模型，请指定 --model 参数")
            return

    # 检查文件是否存在
    if not Path(model_path).exists():
        print(f"\n错误: 模型文件不存在: {model_path}")
        return

    if not Path(data_yaml).exists():
        print(f"\n错误: 数据集配置文件不存在: {data_yaml}")
        print("\n可用的配置文件:")
        for f in Path('.').glob('*.yaml'):
            if f.is_file():
                print(f"  - {f}")
        return

    # 运行不同模式
    try:
        if args.benchmark:
            benchmark_model(model_path)
        elif args.predict:
            if args.source is None:
                # 使用默认测试集路径
                if is_docker:
                    default_source = '/workspace/dataset/test/images/'
                else:
                    default_source = 'dataset/test/images/'

                if Path(default_source).exists():
                    args.source = default_source
                    print(f"\n使用默认测试集路径: {args.source}")
                else:
                    print("\n错误: 预测模式需要指定 --source 参数")
                    print(f"默认路径不存在: {default_source}")
                    return

            predict_images(model_path, args.source)
        else:
            validate_model(model_path, data_yaml)

        print("\n" + "=" * 60)
        print("执行完成!")
        print("=" * 60)

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
