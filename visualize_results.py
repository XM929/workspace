#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
推理结果可视化工具
将检测结果绘制在原始影像上

使用方法:
    python visualize_results.py --image original_image.tif --result result.json --output visualization.jpg
    python visualize_results.py --image original_image.tif --result result.json --output visualization.jpg --slice-size 640
"""

import os
import sys
import json
import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 尝试导入rasterio
try:
    import rasterio
    from rasterio.windows import Window
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


# 类别颜色映射
CLASS_COLORS = {
    "2,1": (0, 255, 0),      # 绿色 - 基础进行中
    "2,2": (0, 255, 255),    # 黄色 - 基础已完成
    "3,1": (255, 0, 0),      # 蓝色 - 立塔进行中
    "3,2": (255, 0, 255),    # 紫色 - 立塔已完成
    "4": (0, 165, 255),      # 橙色 - 架线
    "1": (128, 128, 128),    # 灰色 - 默认/无检测
}

# 类别名称映射
CLASS_NAMES = {
    "2,1": "JC1",
    "2,2": "JC2",
    "3,1": "LT1",
    "3,2": "LT2",
    "4": "JX",
    "1": "0",
}


class ResultVisualizer:
    """推理结果可视化器"""

    def __init__(self, slice_size=640, gsd=1.0):
        """
        Args:
            slice_size: 切片尺寸（像素）
            gsd: 地面采样距离（米/像素），用于坐标转换
        """
        self.slice_size = slice_size
        self.gsd = gsd
        self.half_size = slice_size / 2

    def visualize(self, image_path, result_json, output_path,
                  show_confidence=True, box_thickness=3,
                  filter_value="1", downsample_factor=1):
        """
        可视化检测结果

        Args:
            image_path: 原始影像路径
            result_json: 推理结果JSON路径
            output_path: 输出图像路径
            show_confidence: 是否显示置信度（如果有的话）
            box_thickness: 边框粗细
            filter_value: 过滤掉的value值（不显示的类别）

        Returns:
            dict: 统计信息
        """
        print(f"\n[INFO] 加载影像: {image_path}")
        print(f"[INFO] 加载结果: {result_json}")

        # 加载结果JSON
        with open(result_json, 'r', encoding='utf-8') as f:
            results = json.load(f)

        img_list = results.get('imgList', [])
        project_code = results.get('projectCode', 'unknown')
        img_time = results.get('imgTime', 'unknown')

        print(f"[INFO] 项目: {project_code}, 时间: {img_time}")
        print(f"[INFO] 总切片数: {len(img_list)}")

        # 过滤结果
        filtered_results = [item for item in img_list
                          if item.get('value') and item['value'] != filter_value]

        print(f"[INFO] 检测到目标的切片数: {len(filtered_results)}")

        if not filtered_results:
            print("[WARNING] 没有检测到目标，将输出原图")
            filtered_results = []

        # 统计各类别数量
        class_counts = {}
        for item in filtered_results:
            val = item.get('value', 'unknown')
            class_counts[val] = class_counts.get(val, 0) + 1

        print(f"[INFO] 类别统计: {class_counts}")

        # 加载影像
        if HAS_RASTERIO and Path(image_path).suffix.lower() in ['.tif', '.tiff']:
            img_array, transform = self._load_with_rasterio(image_path, downsample_factor)
        else:
            img_array = self._load_with_cv2(image_path)
            transform = None

        if img_array is None:
            raise RuntimeError(f"无法加载影像: {image_path}")

        print(f"[INFO] 影像尺寸: {img_array.shape[1]}x{img_array.shape[0]}")

        # 绘制检测结果
        result_img = self._draw_detections(
            img_array, filtered_results, transform,
            show_confidence, box_thickness
        )

        # 添加图例和信息
        result_img = self._add_legend(result_img, class_counts, project_code, img_time)

        # 保存结果
        self._save_result(result_img, output_path)

        print(f"\n[DONE] 可视化结果已保存: {output_path}")

        return {
            'total_slices': len(img_list),
            'detected_slices': len(filtered_results),
            'class_counts': class_counts
        }

    def _load_with_rasterio(self, image_path, downsample_factor=1):
        """使用rasterio加载影像，支持降采样以处理大影像"""
        with rasterio.open(image_path) as src:
            # 检查影像大小
            total_pixels = src.width * src.height
            print(f"[INFO] 原始影像尺寸: {src.width}x{src.height} ({total_pixels/1e9:.2f}GB像素)")

            # 自动计算降采样因子（如果影像太大）
            if total_pixels > 500_000_000:  # 超过5亿像素
                # 尝试使用概览
                if src.overviews(1):
                    best_ovr = src.overviews(1)[-1]  # 使用最大的概览
                    downsample_factor = max(downsample_factor, best_ovr)
                    print(f"[INFO] 影像较大，使用概览层级: {downsample_factor}x降采样")

            transform = src.transform

            if downsample_factor > 1:
                # 读取降采样版本
                new_height = src.height // downsample_factor
                new_width = src.width // downsample_factor
                print(f"[INFO] 降采样后尺寸: {new_width}x{new_height}")

                # 使用out参数进行降采样读取
                data = src.read(
                    out_shape=(src.count, new_height, new_width),
                    resampling=rasterio.enums.Resampling.average
                )
                # 更新transform以反映降采样
                transform = src.transform * src.transform.scale(
                    src.width / new_width,
                    src.height / new_height
                )
            else:
                # 检查是否有足够的内存
                try:
                    import psutil
                    available_gb = psutil.virtual_memory().available / (1024**3)
                    estimated_gb = total_pixels * src.count * 4 / (1024**3)  # 假设float32
                    if estimated_gb > available_gb * 0.5:
                        print(f"[WARNING] 影像可能需要 {estimated_gb:.1f}GB 内存，但只有 {available_gb:.1f}GB 可用")
                        print(f"[WARNING] 建议使用 --downsample 参数，例如 --downsample 10")
                except ImportError:
                    pass

                # 读取所有波段
                data = src.read()

            # 转换为(H, W, C)格式
            if data.shape[0] == 1:
                img_array = np.repeat(data[0][:, :, np.newaxis], 3, axis=2)
            elif data.shape[0] >= 3:
                img_array = np.transpose(data[:3], (1, 2, 0))
            else:
                img_array = np.transpose(data, (1, 2, 0))

            # 归一化到0-255
            if img_array.dtype != np.uint8:
                img_array = self._normalize(img_array)

            return img_array, transform

    def _load_with_cv2(self, image_path):
        """使用OpenCV加载影像"""
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is not None:
            # BGR转RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def _normalize(self, img_array):
        """归一化图像到0-255"""
        min_val = img_array.min()
        max_val = img_array.max()

        if max_val > min_val:
            img_array = ((img_array - min_val) / (max_val - min_val) * 255).astype(np.uint8)
        else:
            img_array = np.zeros_like(img_array, dtype=np.uint8)

        return img_array

    def _draw_detections(self, img_array, detections, transform,
                         show_confidence, thickness):
        """在图像上绘制检测结果"""
        result_img = img_array.copy()
        img_h, img_w = result_img.shape[:2]

        for det in detections:
            lng, lat = det['lnglat']
            class_value = det.get('value', '1')
            slice_id = det.get('id', -1)

            # 获取颜色
            color = CLASS_COLORS.get(class_value, (255, 255, 255))

            # 计算像素坐标
            if transform:
                # 使用地理变换
                # 注意：这里需要根据影像的实际坐标系调整
                # 简化处理：假设是简单的仿射变换
                pixel_x = int((lng - transform.c) / transform.a)
                pixel_y = int((lat - transform.f) / transform.e)
            else:
                # 使用原始坐标（假设已经是像素坐标）
                pixel_x = int(lng)
                pixel_y = int(lat)

            # 计算框的范围（以切片中心为基准，绘制切片大小的框）
            half = self.slice_size // 2
            x1 = max(0, pixel_x - half)
            y1 = max(0, pixel_y - half)
            x2 = min(img_w, pixel_x + half)
            y2 = min(img_h, pixel_y + half)

            # 绘制矩形框
            cv2.rectangle(result_img, (x1, y1), (x2, y2), color, thickness)

            # 绘制标签
            label = CLASS_NAMES.get(class_value, class_value)
            label_text = f"{label}"

            # 计算文本位置
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            font_thickness = 2
            (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, font_thickness)

            # 绘制文本背景
            cv2.rectangle(result_img, (x1, y1 - text_h - 10), (x1 + text_w + 10, y1), color, -1)

            # 绘制文本
            cv2.putText(result_img, label_text, (x1 + 5, y1 - 5),
                       font, font_scale, (255, 255, 255), font_thickness)

        return result_img

    def _add_legend(self, img_array, class_counts, project_code, img_time):
        """添加图例和信息"""
        h, w = img_array.shape[:2]

        # 创建图例背景
        legend_height = 40 + len(class_counts) * 30 + 60
        legend_width = 250

        # 确保图像是RGB
        if len(img_array.shape) == 2:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)

        # 创建扩展画布
        canvas = np.full((h + legend_height, w, 3), 255, dtype=np.uint8)
        canvas[:h, :] = img_array

        # 绘制项目信息
        y_offset = h + 25
        cv2.putText(canvas, f"Project: {project_code}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        y_offset += 25
        cv2.putText(canvas, f"Date: {img_time}", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        y_offset += 30

        # 绘制类别图例
        cv2.putText(canvas, "Detected Classes:", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        y_offset += 25

        for class_val, count in sorted(class_counts.items()):
            color = CLASS_COLORS.get(class_val, (200, 200, 200))
            name = CLASS_NAMES.get(class_val, class_val)

            # 绘制颜色方块
            cv2.rectangle(canvas, (10, y_offset - 15), (30, y_offset + 5), color, -1)

            # 绘制文本
            text = f"{name}: {count}"
            cv2.putText(canvas, text, (40, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            y_offset += 25

        return canvas

    def _save_result(self, img_array, output_path):
        """保存结果图像"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 检查图像数组是否有效
        if img_array is None or img_array.size == 0:
            raise ValueError("图像数组为空，无法保存")

        print(f"[INFO] 正在保存图像: {img_array.shape[1]}x{img_array.shape[0]}, 类型: {img_array.dtype}")

        try:
            # 使用PIL保存（更可靠）
            from PIL import Image as PILImage
            img_rgb = PILImage.fromarray(img_array.astype(np.uint8))
            img_rgb.save(str(output_path), quality=95)
            print(f"[INFO] 图像保存成功")
        except Exception as e:
            print(f"[ERROR] PIL保存失败: {e}，尝试使用OpenCV...")
            # RGB转BGR（OpenCV格式）
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            success = cv2.imwrite(str(output_path), img_bgr)
            if not success:
                raise RuntimeError(f"OpenCV保存失败: {output_path}")
            print(f"[INFO] OpenCV保存成功")


def visualize_simple(result_json, output_path, filter_value="1"):
    """
    简单可视化：仅显示检测结果分布（不需要原始影像）

    生成一个统计图表显示各类别的检测数量
    """
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # 非GUI后端

    # 加载结果
    with open(result_json, 'r', encoding='utf-8') as f:
        results = json.load(f)

    img_list = results.get('imgList', [])

    # 统计
    filtered = [item for item in img_list
                if item.get('value') and item['value'] != filter_value]

    class_counts = {}
    for item in filtered:
        val = item.get('value', 'unknown')
        class_counts[val] = class_counts.get(val, 0) + 1

    if not class_counts:
        print("[WARNING] 没有检测结果")
        return

    # 绘制柱状图
    plt.figure(figsize=(10, 6))
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    colors = [[c/255 for c in CLASS_COLORS.get(cls, (200, 200, 200))] for cls in classes]

    bars = plt.bar(range(len(classes)), counts, color=colors)
    plt.xlabel('Class')
    plt.ylabel('Count')
    plt.title(f'Detection Results - {results.get("projectCode", "unknown")}')
    plt.xticks(range(len(classes)), [CLASS_NAMES.get(c, c) for c in classes], rotation=45)

    # 添加数值标签
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(count), ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    print(f"[DONE] 统计图已保存: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='推理结果可视化工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 在原始影像上显示检测结果
  python visualize_results.py --image large_image.tif --result result.json --output vis_result.jpg

  # 处理大影像（11GB影像建议使用降采样）
  python visualize_results.py --image large_image.tif --result result.json --output vis.jpg --downsample 50

  # 指定切片尺寸
  python visualize_results.py --image image.tif --result result.json --output vis.jpg --slice-size 640

  # 仅生成统计图（不需要原始影像）
  python visualize_results.py --result result.json --output stats.png --stats-only

  # 过滤特定类别
  python visualize_results.py --image image.tif --result result.json --output vis.jpg --filter-value "1,1"
        '''
    )

    parser.add_argument('--image', '-i', help='原始影像路径')
    parser.add_argument('--result', '-r', required=True, help='推理结果JSON路径')
    parser.add_argument('--output', '-o', required=True, help='输出图像路径')
    parser.add_argument('--slice-size', type=int, default=640, help='切片尺寸（默认640）')
    parser.add_argument('--gsd', type=float, default=1.0, help='地面采样距离（米/像素）')
    parser.add_argument('--filter-value', default='1', help='过滤掉的value值（不显示）')
    parser.add_argument('--thickness', type=int, default=3, help='边框粗细')
    parser.add_argument('--stats-only', action='store_true', help='仅生成统计图')
    parser.add_argument('--downsample', '-d', type=int, default=1, help='降采样因子，用于处理大影像（例如：10表示缩小10倍）')

    args = parser.parse_args()

    if args.stats_only:
        # 仅生成统计图
        visualize_simple(args.result, args.output, args.filter_value)
    else:
        # 完整可视化
        if not args.image:
            parser.error("需要指定 --image 参数，或使用 --stats-only 仅生成统计图")

        visualizer = ResultVisualizer(
            slice_size=args.slice_size,
            gsd=args.gsd
        )

        visualizer.visualize(
            args.image,
            args.result,
            args.output,
            filter_value=args.filter_value,
            box_thickness=args.thickness,
            downsample_factor=args.downsample
        )


if __name__ == '__main__':
    main()