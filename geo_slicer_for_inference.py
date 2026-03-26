#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
遥感影像切片工具 - 用于YOLOv8推理
将大型GeoTIFF影像切割成适合推理API调用的JSON格式

输入：大型TIF影像
输出：JSON文件（包含base64编码的切片图片和地理坐标）

使用方法：
    python geo_slicer_for_inference.py --input large_image.tif --output result.json
    python geo_slicer_for_inference.py --input large_image.tif --output result.json --slice-size 640 --overlap 0.15
"""

import os
import sys
import json
import base64
import argparse
import math
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# 尝试导入 rasterio（优先）或 gdal
try:
    import rasterio
    from rasterio.windows import Window
    from rasterio.transform import from_bounds
    HAS_RASTERIO = True
    print(f"[INFO] 使用 rasterio {rasterio.__version__}")
except ImportError:
    HAS_RASTERIO = False
    try:
        from osgeo import gdal  # type: ignore[import-not-found]
        HAS_GDAL = True
        print(f"[INFO] 使用 GDAL {gdal.__version__}")
    except ImportError:
        HAS_GDAL = False
        print("[WARNING] 未安装 rasterio 或 GDAL，将使用基础图像读取（无地理坐标支持）")


class GeoImageSlicer:
    """
    遥感影像切片器 - 用于推理预处理

    支持的输入格式：.tif, .tiff, .img, .png, .jpg
    输出格式：JSON（包含base64编码的切片和地理坐标）
    """

    def __init__(self,
                 slice_size=640,
                 overlap=0.0,
                 output_format='jpeg',
                 quality=85):
        """
        初始化切片器

        Args:
            slice_size: 切片尺寸（像素），默认640（YOLOv8标准输入）
            overlap: 重叠率（0-1），默认0表示无重叠
            output_format: 输出图片格式，'jpeg'或'png'
            quality: JPEG压缩质量（1-100）
        """
        self.slice_size = slice_size
        self.overlap = overlap
        self.stride = int(slice_size * (1 - overlap))
        self.output_format = output_format.lower()
        self.quality = quality

        # 验证参数
        if overlap < 0 or overlap >= 1:
            raise ValueError("overlap 必须在 [0, 1) 范围内")
        if output_format not in ['jpeg', 'jpg', 'png']:
            raise ValueError("output_format 必须是 'jpeg' 或 'png'")

    def slice_image(self, image_path, output_json,
                    project_code='default',
                    project_id=1,
                    img_type='jpeg',
                    include_empty=True):
        """
        切割影像并生成JSON文件

        Args:
            image_path: 输入影像路径
            output_json: 输出JSON路径
            project_code: 项目编码
            project_id: 项目ID
            img_type: 图片类型标识
            include_empty: 是否包含无内容的切片（边缘填充区域）

        Returns:
            dict: 切片统计信息
        """
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"找不到文件: {image_path}")

        print(f"\n[INFO] 开始处理: {image_path.name}")
        print(f"[INFO] 切片尺寸: {self.slice_size}x{self.slice_size}")
        print(f"[INFO] 重叠率: {self.overlap*100:.1f}%")

        # 根据文件类型选择处理方法
        if HAS_RASTERIO and image_path.suffix.lower() in ['.tif', '.tiff', '.img']:
            return self._slice_with_rasterio(image_path, output_json,
                                             project_code, project_id, img_type, include_empty)
        elif HAS_GDAL and image_path.suffix.lower() in ['.tif', '.tiff', '.img']:
            return self._slice_with_gdal(image_path, output_json,
                                         project_code, project_id, img_type, include_empty)
        else:
            return self._slice_with_cv2(image_path, output_json,
                                        project_code, project_id, img_type, include_empty)

    def _slice_with_rasterio(self, image_path, output_json,
                             project_code, project_id, img_type, include_empty):
        """使用 rasterio 切片（支持地理坐标）"""
        with rasterio.open(image_path) as src:
            height, width = src.height, src.width
            bands = src.count
            transform = src.transform
            crs = src.crs

            print(f"[INFO] 影像尺寸: {width}x{height}, 波段数: {bands}")
            if crs:
                print(f"[INFO] 坐标系: {crs}")

            # 计算切片数量
            slice_coords = self._calculate_slice_positions(width, height)
            total_slices = len(slice_coords)
            print(f"[INFO] 将生成 {total_slices} 个切片")

            # 准备JSON数据
            img_list = []
            slice_id = 0

            for (x, y) in slice_coords:
                # 读取切片数据
                window = Window(x, y, self.slice_size, self.slice_size)
                data = src.read(window=window)

                # 转换为图像格式 (bands, height, width) -> (height, width, bands)
                if bands == 1:
                    img_array = data[0]
                elif bands >= 3:
                    img_array = np.transpose(data[:3], (1, 2, 0))
                else:
                    img_array = np.transpose(data, (1, 2, 0))

                # 检查是否为空切片
                if not include_empty and self._is_empty_slice(img_array):
                    continue

                # 计算切片中心的地理坐标
                center_x = x + self.slice_size / 2
                center_y = y + self.slice_size / 2
                lng, lat = transform * (center_x, center_y)

                # 编码为base64
                b64_value = self._encode_image(img_array)

                # 添加到列表
                img_list.append({
                    'id': slice_id,
                    'lnglat': [round(lng, 10), round(lat, 10)],
                    'tempId': slice_id,
                    'value': b64_value
                })

                slice_id += 1

                # 进度显示
                if slice_id % 100 == 0:
                    print(f"[INFO] 已处理 {slice_id}/{total_slices} 切片...")

            # 构建最终JSON
            result = {
                'imgType': img_type,
                'projectCode': project_code,
                'projectId': project_id,
                'imgTime': self._get_current_time(),
                'imgList': img_list
            }

            # 保存JSON
            self._save_json(result, output_json)

            print(f"\n[DONE] 成功生成 {len(img_list)} 个切片")
            print(f"[DONE] 输出文件: {output_json}")

            return {
                'total_slices': len(img_list),
                'image_size': (width, height),
                'slice_size': self.slice_size,
                'has_geo_info': True
            }

    def _slice_with_gdal(self, image_path, output_json,
                         project_code, project_id, img_type, include_empty):
        """使用 GDAL 切片（支持地理坐标）"""
        ds = gdal.Open(str(image_path))
        if ds is None:
            raise RuntimeError(f"GDAL无法打开文件: {image_path}")

        width = ds.RasterXSize
        height = ds.RasterYSize
        bands = ds.RasterCount
        geotransform = ds.GetGeoTransform()

        print(f"[INFO] 影像尺寸: {width}x{height}, 波段数: {bands}")

        # 计算切片位置
        slice_coords = self._calculate_slice_positions(width, height)
        total_slices = len(slice_coords)
        print(f"[INFO] 将生成 {total_slices} 个切片")

        img_list = []
        slice_id = 0

        for (x, y) in slice_coords:
            # 读取切片数据
            img_array = ds.ReadAsArray(x, y, self.slice_size, self.slice_size)

            # 处理波段顺序
            if len(img_array.shape) == 3:
                img_array = np.transpose(img_array, (1, 2, 0))

            # 检查空切片
            if not include_empty and self._is_empty_slice(img_array):
                continue

            # 计算地理坐标
            center_x = x + self.slice_size / 2
            center_y = y + self.slice_size / 2
            lng = geotransform[0] + center_x * geotransform[1] + center_y * geotransform[2]
            lat = geotransform[3] + center_x * geotransform[4] + center_y * geotransform[5]

            # 编码
            b64_value = self._encode_image(img_array)

            img_list.append({
                'id': slice_id,
                'lnglat': [round(lng, 10), round(lat, 10)],
                'tempId': slice_id,
                'value': b64_value
            })

            slice_id += 1

            if slice_id % 100 == 0:
                print(f"[INFO] 已处理 {slice_id}/{total_slices} 切片...")

        ds = None

        result = {
            'imgType': img_type,
            'projectCode': project_code,
            'projectId': project_id,
            'imgTime': self._get_current_time(),
            'imgList': img_list
        }

        self._save_json(result, output_json)

        print(f"\n[DONE] 成功生成 {len(img_list)} 个切片")
        print(f"[DONE] 输出文件: {output_json}")

        return {
            'total_slices': len(img_list),
            'image_size': (width, height),
            'slice_size': self.slice_size,
            'has_geo_info': True
        }

    def _slice_with_cv2(self, image_path, output_json,
                        project_code, project_id, img_type, include_empty):
        """使用 OpenCV 切片（不支持地理坐标，使用像素坐标）"""
        img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"无法读取图像: {image_path}")

        height, width = img.shape[:2]
        print(f"[INFO] 影像尺寸: {width}x{height}")
        print(f"[WARNING] 无地理坐标信息，将使用像素坐标")

        slice_coords = self._calculate_slice_positions(width, height)
        total_slices = len(slice_coords)
        print(f"[INFO] 将生成 {total_slices} 个切片")

        img_list = []
        slice_id = 0

        for (x, y) in slice_coords:
            # 提取切片
            patch = img[y:y+self.slice_size, x:x+self.slice_size]

            # 检查空切片
            if not include_empty and self._is_empty_slice(patch):
                continue

            # 使用像素坐标（转换为模拟的经纬度格式）
            center_x = x + self.slice_size / 2
            center_y = y + self.slice_size / 2

            # 编码
            b64_value = self._encode_image(patch)

            img_list.append({
                'id': slice_id,
                'lnglat': [round(center_x, 4), round(center_y, 4)],  # 像素坐标
                'tempId': slice_id,
                'value': b64_value
            })

            slice_id += 1

            if slice_id % 100 == 0:
                print(f"[INFO] 已处理 {slice_id}/{total_slices} 切片...")

        result = {
            'imgType': img_type,
            'projectCode': project_code,
            'projectId': project_id,
            'imgTime': self._get_current_time(),
            'imgList': img_list
        }

        self._save_json(result, output_json)

        print(f"\n[DONE] 成功生成 {len(img_list)} 个切片")
        print(f"[DONE] 输出文件: {output_json}")
        print(f"[NOTE] 坐标为像素坐标，非真实地理坐标")

        return {
            'total_slices': len(img_list),
            'image_size': (width, height),
            'slice_size': self.slice_size,
            'has_geo_info': False
        }

    def _calculate_slice_positions(self, width, height):
        """计算所有切片的左上角位置"""
        positions = []

        for y in range(0, height - self.slice_size + 1, self.stride):
            for x in range(0, width - self.slice_size + 1, self.stride):
                positions.append((x, y))

        # 处理右边界和下边界
        if width > self.slice_size and (width - self.slice_size) % self.stride != 0:
            x = width - self.slice_size
            for y in range(0, height - self.slice_size + 1, self.stride):
                if (x, y) not in positions:
                    positions.append((x, y))

        if height > self.slice_size and (height - self.slice_size) % self.stride != 0:
            y = height - self.slice_size
            for x in range(0, width - self.slice_size + 1, self.stride):
                if (x, y) not in positions:
                    positions.append((x, y))

        # 右下角
        if width > self.slice_size and height > self.slice_size:
            x = width - self.slice_size
            y = height - self.slice_size
            if (x, y) not in positions:
                positions.append((x, y))

        return positions

    def _encode_image(self, img_array):
        """将numpy数组编码为base64字符串"""
        # 确保数据类型正确
        if img_array.dtype != np.uint8:
            img_array = img_array.astype(np.uint8)

        # 转换颜色空间（如果是BGR）
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            # OpenCV默认是BGR，转为RGB
            img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)

        # 编码
        pil_img = Image.fromarray(img_array)
        buffer = BytesIO()

        if self.output_format in ['jpeg', 'jpg']:
            pil_img.save(buffer, format='JPEG', quality=self.quality)
        else:
            pil_img.save(buffer, format='PNG')

        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def _is_empty_slice(self, img_array):
        """检查切片是否为空（全黑或全透明）"""
        if len(img_array.shape) == 2:
            return np.all(img_array == 0)
        else:
            return np.all(img_array == 0)

    def _get_current_time(self):
        """获取当前时间字符串"""
        from datetime import datetime
        return datetime.now().strftime('%Y-%m-%d')

    def _save_json(self, data, output_path):
        """保存JSON文件"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=None)


class InferenceResultMerger:
    """
    推理结果合并器
    将切片推理结果合并回原图坐标
    """

    def __init__(self, slice_index_path=None):
        """
        Args:
            slice_index_path: 切片索引文件路径（可选）
        """
        self.slice_index = None
        if slice_index_path:
            self.load_slice_index(slice_index_path)

    def load_slice_index(self, path):
        """加载切片索引"""
        with open(path, 'r', encoding='utf-8') as f:
            self.slice_index = json.load(f)

    def merge_results(self, inference_json, iou_threshold=0.5):
        """
        合并推理结果（NMS去重）

        Args:
            inference_json: 推理API返回的JSON结果
            iou_threshold: NMS IoU阈值

        Returns:
            list: 合并后的检测结果
        """
        with open(inference_json, 'r', encoding='utf-8') as f:
            results = json.load(f)

        img_list = results.get('imgList', [])

        # 按类别分组检测结果
        detections_by_class = {}

        for item in img_list:
            if item.get('value'):  # 有检测结果
                lng, lat = item['lnglat']
                class_id = item['value']

                if class_id not in detections_by_class:
                    detections_by_class[class_id] = []

                detections_by_class[class_id].append({
                    'lnglat': [lng, lat],
                    'class': class_id,
                    'slice_id': item['id']
                })

        # 对每个类别进行NMS（基于地理距离）
        merged_results = []
        for class_id, detections in detections_by_class.items():
            merged = self._nms_by_distance(detections, iou_threshold)
            merged_results.extend(merged)

        return merged_results

    def _nms_by_distance(self, detections, threshold):
        """基于地理距离的NMS"""
        if not detections:
            return []

        # 简化实现：如果两个检测点距离小于阈值，只保留一个
        merged = []
        used = set()

        for i, det in enumerate(detections):
            if i in used:
                continue

            merged.append(det)

            for j, other in enumerate(detections):
                if j in used or j == i:
                    continue

                # 计算距离
                dist = self._haversine_distance(
                    det['lnglat'][1], det['lnglat'][0],
                    other['lnglat'][1], other['lnglat'][0]
                )

                # 如果距离小于切片尺寸的一半，认为是重复检测
                if dist < 320:  # 假设切片640像素，GSD约1米
                    used.add(j)

        return merged

    def _haversine_distance(self, lat1, lon1, lat2, lon2):
        """计算两点间的地球距离（米）"""
        R = 6371000  # 地球半径（米）
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        delta_phi = math.radians(lat2 - lat1)
        delta_lambda = math.radians(lon2 - lon1)

        a = math.sin(delta_phi/2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda/2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

        return R * c


def main():
    parser = argparse.ArgumentParser(
        description='遥感影像切片工具 - 用于YOLOv8推理',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 基础用法
  python geo_slicer_for_inference.py --input large_image.tif --output result.json

  # 自定义切片尺寸和重叠率
  python geo_slicer_for_inference.py --input image.tif --output result.json --slice-size 640 --overlap 0.15

  # 指定项目信息
  python geo_slicer_for_inference.py --input image.tif --output result.json --project-code myproject --project-id 1

  # 合并推理结果
  python geo_slicer_for_inference.py --merge --input inference_result.json --output merged.json
        '''
    )

    parser.add_argument('--input', '-i', required=True, help='输入影像路径')
    parser.add_argument('--output', '-o', required=True, help='输出JSON路径')
    parser.add_argument('--slice-size', type=int, default=640, help='切片尺寸（默认640）')
    parser.add_argument('--overlap', type=float, default=0.0, help='重叠率（默认0）')
    parser.add_argument('--project-code', default='default', help='项目编码')
    parser.add_argument('--project-id', type=int, default=1, help='项目ID')
    parser.add_argument('--img-type', default='jpeg', help='图片类型标识')
    parser.add_argument('--format', choices=['jpeg', 'png'], default='jpeg', help='输出图片格式')
    parser.add_argument('--quality', type=int, default=85, help='JPEG压缩质量（1-100）')
    parser.add_argument('--merge', action='store_true', help='合并推理结果模式')

    args = parser.parse_args()

    if args.merge:
        # 合并模式
        merger = InferenceResultMerger()
        results = merger.merge_results(args.input)
        print(f"[INFO] 合并后检测到 {len(results)} 个目标")

        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"[DONE] 结果已保存到: {args.output}")
    else:
        # 切片模式
        slicer = GeoImageSlicer(
            slice_size=args.slice_size,
            overlap=args.overlap,
            output_format=args.format,
            quality=args.quality
        )

        slicer.slice_image(
            args.input,
            args.output,
            project_code=args.project_code,
            project_id=args.project_id,
            img_type=args.img_type
        )


if __name__ == '__main__':
    main()