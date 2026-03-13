"""
TIF 影像预处理模块
===================
将 TIF 遥感影像切片并转换为 API 所需的 JSON 格式

功能：
1. 读取 TIF 影像（支持地理坐标）
2. 按指定尺寸切片（支持重叠）
3. 计算每个切片的地理坐标
4. 转换为 base64 编码
5. 组装成 API 所需的 JSON 格式
6. 可选：直接调用检测 API

依赖：
    pip install rasterio opencv-python numpy pillow
"""

import os
import json
import base64
import math
import logging
from datetime import datetime
from typing import Optional, List, Dict, Tuple, Any
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
from PIL import Image
import io

# 尝试导入 rasterio（用于读取 TIF 地理信息）
try:
    import rasterio
    from rasterio.windows import Window
    from rasterio.crs import CRS
    RASTERIO_AVAILABLE = True
except ImportError:
    RASTERIO_AVAILABLE = False
    print("警告: rasterio 未安装，将无法读取 TIF 地理坐标信息")
    print("安装方法: pip install rasterio")


# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class SliceInfo:
    """切片信息"""
    id: str                    # 切片唯一标识
    row: int                   # 行索引
    col: int                   # 列索引
    lnglat: List[float]        # [经度, 纬度] 中心点坐标
    pixel_x: int               # 像素 x 坐标（左上角）
    pixel_y: int               # 像素 y 坐标（左上角）
    width: int                 # 切片宽度
    height: int               # 切片高度
    value: Optional[str] = None  # base64 编码的图片数据


@dataclass
class TIFMetadata:
    """TIF 文件元数据"""
    width: int                 # 影像宽度
    height: int                # 影像高度
    bands: int                 # 波段数
    crs: Optional[str]         # 坐标参考系统
    transform: Optional[Tuple]  # 仿射变换参数
    bounds: Optional[Tuple]    # 边界坐标 (left, bottom, right, top)


class TIFPreprocessor:
    """TIF 影像预处理器"""

    def __init__(
        self,
        slice_size: int = 640,
        overlap: int = 0,
        output_format: str = "jpeg",
        quality: int = 95,
        max_workers: int = 4
    ):
        """
        初始化预处理器

        Args:
            slice_size: 切片尺寸（正方形）
            overlap: 切片重叠像素数
            output_format: 输出图片格式 (jpeg, png)
            quality: JPEG 质量 (1-100)
            max_workers: 并行处理线程数
        """
        self.slice_size = slice_size
        self.overlap = overlap
        self.output_format = output_format.lower()
        self.quality = quality
        self.max_workers = max_workers

        if self.output_format not in ["jpeg", "jpg", "png"]:
            raise ValueError(f"不支持的格式: {output_format}，请使用 jpeg 或 png")

        logger.info(f"TIF预处理器初始化完成 | 切片尺寸: {slice_size}x{slice_size} | 重叠: {overlap}px")

    def read_tif_metadata(self, tif_path: str) -> TIFMetadata:
        """
        读取 TIF 文件元数据

        Args:
            tif_path: TIF 文件路径

        Returns:
            TIFMetadata 对象
        """
        if not RASTERIO_AVAILABLE:
            # 无 rasterio 时使用 OpenCV 读取基本信息
            img = cv2.imread(tif_path, cv2.IMREAD_UNCHANGED)
            if img is None:
                raise ValueError(f"无法读取文件: {tif_path}")
            return TIFMetadata(
                width=img.shape[1],
                height=img.shape[0],
                bands=img.shape[2] if len(img.shape) == 3 else 1,
                crs=None,
                transform=None,
                bounds=None
            )

        with rasterio.open(tif_path) as src:
            return TIFMetadata(
                width=src.width,
                height=src.height,
                bands=src.count,
                crs=str(src.crs) if src.crs else None,
                transform=tuple(src.transform) if src.transform else None,
                bounds=tuple(src.bounds) if src.bounds else None
            )

    def pixel_to_lnglat(
        self,
        row: int,
        col: int,
        transform: Tuple,
        crs: Optional[str] = None
    ) -> Tuple[float, float]:
        """
        像素坐标转经纬度坐标

        Args:
            row: 行号
            col: 列号
            transform: 仿射变换参数
            crs: 坐标参考系统

        Returns:
            (经度, 纬度)
        """
        if transform is None:
            # 无地理信息时返回像素坐标
            return (float(col), float(row))

        # 仿射变换: x = transform[0] + col * transform[1] + row * transform[2]
        #          y = transform[3] + col * transform[4] + row * transform[5]
        x = transform[2] + col * transform[0] + row * transform[1]
        y = transform[5] + col * transform[3] + row * transform[4]

        # TODO: 如果需要，可以添加坐标系转换（如投影坐标转 WGS84）
        # 这里假设已经是 WGS84 或兼容坐标系

        return (x, y)

    def slice_tif(
        self,
        tif_path: str,
        start_row: int = 0,
        start_col: int = 0,
        max_slices: Optional[int] = None
    ) -> List[SliceInfo]:
        """
        切片 TIF 影像

        Args:
            tif_path: TIF 文件路径
            start_row: 起始行（用于分批处理）
            start_col: 起始列（用于分批处理）
            max_slices: 最大切片数（用于测试或限制处理数量）

        Returns:
            切片信息列表（不含 base64 数据）
        """
        metadata = self.read_tif_metadata(tif_path)
        logger.info(f"TIF元数据 | 宽度: {metadata.width} | 高度: {metadata.height} | 波段: {metadata.bands}")

        # 计算切片网格
        stride = self.slice_size - self.overlap
        cols = list(range(0, metadata.width - self.overlap, stride))
        rows = list(range(0, metadata.height - self.overlap, stride))

        # 确保覆盖边缘
        if cols[-1] + self.slice_size < metadata.width:
            cols.append(metadata.width - self.slice_size)
        if rows[-1] + self.slice_size < metadata.height:
            rows.append(metadata.height - self.slice_size)

        slices = []
        slice_id = 0

        for row_idx, row in enumerate(rows):
            if row < start_row:
                continue
            for col_idx, col in enumerate(cols):
                if max_slices and slice_id >= max_slices:
                    break

                # 计算实际切片尺寸（边缘处理）
                actual_width = min(self.slice_size, metadata.width - col)
                actual_height = min(self.slice_size, metadata.height - row)

                # 计算中心点经纬度
                if metadata.transform:
                    center_col = col + actual_width / 2
                    center_row = row + actual_height / 2
                    lnglat = list(self.pixel_to_lnglat(
                        center_row, center_col,
                        metadata.transform, metadata.crs
                    ))
                else:
                    lnglat = [col + actual_width / 2, row + actual_height / 2]

                slice_info = SliceInfo(
                    id=f"slice_{row_idx:04d}_{col_idx:04d}",
                    row=row_idx,
                    col=col_idx,
                    lnglat=lnglat,
                    pixel_x=col,
                    pixel_y=row,
                    width=actual_width,
                    height=actual_height
                )
                slices.append(slice_info)
                slice_id += 1

            if max_slices and slice_id >= max_slices:
                break

        logger.info(f"切片完成 | 总数: {len(slices)} | 网格: {len(rows)}x{len(cols)}")
        return slices

    def read_slice_image(
        self,
        tif_path: str,
        slice_info: SliceInfo
    ) -> np.ndarray:
        """
        读取单个切片的图像数据

        Args:
            tif_path: TIF 文件路径
            slice_info: 切片信息

        Returns:
            numpy 数组 (H, W, C)
        """
        if RASTERIO_AVAILABLE:
            with rasterio.open(tif_path) as src:
                # 读取指定窗口
                window = Window(
                    slice_info.pixel_x,
                    slice_info.pixel_y,
                    slice_info.width,
                    slice_info.height
                )
                data = src.read(window=window)

                # 转换维度 (bands, H, W) -> (H, W, bands)
                if data.shape[0] == 1:
                    img = data[0]
                elif data.shape[0] == 3:
                    img = np.transpose(data, (1, 2, 0))
                elif data.shape[0] == 4:
                    # RGBA -> RGB
                    img = np.transpose(data[:3], (1, 2, 0))
                else:
                    # 多波段，取前3个
                    img = np.transpose(data[:3], (1, 2, 0))

                # 归一化到 0-255
                if img.dtype != np.uint8:
                    img = self._normalize_to_uint8(img)

                return img
        else:
            # 使用 OpenCV 读取
            img = cv2.imread(tif_path, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"无法读取图片: {tif_path}")

            # 裁剪区域
            h, w = img.shape[:2]
            x1 = min(slice_info.pixel_x, w)
            y1 = min(slice_info.pixel_y, h)
            x2 = min(x1 + slice_info.width, w)
            y2 = min(y1 + slice_info.height, h)

            return img[y1:y2, x1:x2]

    def _normalize_to_uint8(self, img: np.ndarray) -> np.ndarray:
        """将图像归一化到 uint8"""
        img = img.astype(np.float32)
        img_min, img_max = img.min(), img.max()
        if img_max - img_min > 0:
            img = (img - img_min) / (img_max - img_min) * 255
        else:
            img = np.zeros_like(img)
        return img.astype(np.uint8)

    def image_to_base64(self, img: np.ndarray) -> str:
        """
        将图像转换为 base64 字符串

        Args:
            img: numpy 数组 (H, W, C) BGR 格式

        Returns:
            base64 编码字符串
        """
        # 转换颜色空间 BGR -> RGB
        if len(img.shape) == 3 and img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 编码
        pil_img = Image.fromarray(img)
        buffer = io.BytesIO()

        if self.output_format in ["jpeg", "jpg"]:
            pil_img.save(buffer, format="JPEG", quality=self.quality)
        else:
            pil_img.save(buffer, format="PNG")

        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def process_slice(
        self,
        tif_path: str,
        slice_info: SliceInfo
    ) -> SliceInfo:
        """
        处理单个切片（读取 + 编码）

        Args:
            tif_path: TIF 文件路径
            slice_info: 切片信息

        Returns:
            包含 base64 数据的切片信息
        """
        try:
            img = self.read_slice_image(tif_path, slice_info)
            slice_info.value = self.image_to_base64(img)
            return slice_info
        except Exception as e:
            logger.error(f"处理切片失败 {slice_info.id}: {e}")
            slice_info.value = None
            return slice_info

    def process_tif(
        self,
        tif_path: str,
        max_slices: Optional[int] = None,
        batch_size: int = 100
    ) -> List[SliceInfo]:
        """
        处理整个 TIF 文件

        Args:
            tif_path: TIF 文件路径
            max_slices: 最大切片数（用于测试）
            batch_size: 批处理大小

        Returns:
            包含 base64 数据的切片列表
        """
        logger.info(f"开始处理 TIF 文件: {tif_path}")

        # 1. 切片规划
        slices = self.slice_tif(tif_path, max_slices=max_slices)
        total = len(slices)

        if total == 0:
            logger.warning("没有生成任何切片")
            return []

        # 2. 并行处理切片
        processed_slices = []
        completed = 0

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self.process_slice, tif_path, s): s
                for s in slices
            }

            for future in as_completed(futures):
                result = future.result()
                if result.value is not None:
                    processed_slices.append(result)
                completed += 1

                if completed % batch_size == 0 or completed == total:
                    logger.info(f"处理进度: {completed}/{total} ({completed/total*100:.1f}%)")

        logger.info(f"处理完成 | 成功: {len(processed_slices)}/{total}")
        return processed_slices

    def to_api_json(
        self,
        slices: List[SliceInfo],
        img_type: str = "tif",
        project_code: str = "",
        img_time: Optional[str] = None,
        is_first_issue: int = 0,
        temp_id_prefix: str = "T"
    ) -> Dict[str, Any]:
        """
        将切片列表转换为 API 所需的 JSON 格式

        Args:
            slices: 切片信息列表
            img_type: 图片类型
            project_code: 项目代码
            img_time: 图片时间
            is_first_issue: 是否首次发布
            temp_id_prefix: 模板ID前缀

        Returns:
            API 所需的 JSON 字典
        """
        if img_time is None:
            img_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        img_list = []
        for idx, s in enumerate(slices):
            img_list.append({
                "id": s.id,
                "lnglat": s.lnglat,
                "tempId": f"{temp_id_prefix}{idx:04d}",
                "value": s.value
            })

        return {
            "imgType": img_type,
            "projectCode": project_code,
            "imgTime": img_time,
            "isFirstIssue": is_first_issue,
            "imgList": img_list
        }

    def save_json(
        self,
        data: Dict[str, Any],
        output_path: str
    ) -> str:
        """
        保存 JSON 文件

        Args:
            data: JSON 数据
            output_path: 输出路径

        Returns:
            保存的文件路径
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"JSON 已保存: {output_path}")
        return output_path


# ============ 独立客户端脚本（调用预处理 + API）============
# 见 api_client.py


# ============ 命令行接口 ============
def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(
        description="TIF 影像预处理工具 - 将 TIF 切片并生成 API 所需的 JSON 文件"
    )
    parser.add_argument("tif_path", help="TIF 文件路径")
    parser.add_argument("-o", "--output", help="输出 JSON 文件路径")
    parser.add_argument("-s", "--size", type=int, default=640, help="切片尺寸 (默认: 640)")
    parser.add_argument("--overlap", type=int, default=0, help="切片重叠像素 (默认: 0)")
    parser.add_argument("--project-code", default="PROJECT001", help="项目代码")
    parser.add_argument("--img-time", help="图片时间 (默认: 当前时间)")
    parser.add_argument("--max-slices", type=int, help="最大切片数 (测试用)")
    parser.add_argument("--format", choices=["jpeg", "png"], default="jpeg", help="输出图片格式")
    parser.add_argument("--quality", type=int, default=95, help="JPEG 质量 (1-100, 默认: 95)")

    args = parser.parse_args()

    # 创建预处理器
    preprocessor = TIFPreprocessor(
        slice_size=args.size,
        overlap=args.overlap,
        output_format=args.format,
        quality=args.quality
    )

    # 处理 TIF
    slices = preprocessor.process_tif(args.tif_path, max_slices=args.max_slices)

    if not slices:
        print("错误: 没有生成任何切片")
        return

    # 转换为 JSON
    api_data = preprocessor.to_api_json(
        slices,
        project_code=args.project_code,
        img_time=args.img_time
    )

    # 保存输出
    output_path = args.output or f"{os.path.splitext(args.tif_path)[0]}_request.json"
    preprocessor.save_json(api_data, output_path)

    print(f"\n✅ 处理完成!")
    print(f"   输出文件: {output_path}")
    print(f"   切片数量: {len(slices)}")
    print(f"\n提示: 使用 api_client.py 调用检测 API")
    print(f"   python api_client.py detect {output_path}")


if __name__ == "__main__":
    main()