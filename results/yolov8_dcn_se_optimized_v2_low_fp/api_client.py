"""
API 客户端脚本
===============
用于调用检测 API 的独立客户端

使用流程：
1. 使用 tif_preprocessor.py 生成 JSON 文件
2. 使用本脚本调用检测 API

或者使用 main() 函数一键完成预处理+调用
"""

import os
import json
import logging
import argparse
from typing import Optional, Dict, Any

import requests

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DetectionAPIClient:
    """检测 API 客户端"""

    def __init__(self, api_url: str = "http://localhost:42266/detect"):
        """
        初始化客户端

        Args:
            api_url: API 地址
        """
        self.api_url = api_url
        self.health_url = api_url.rsplit('/', 1)[0] + "/health"

    def health_check(self) -> bool:
        """
        健康检查

        Returns:
            是否健康
        """
        try:
            response = requests.get(self.health_url, timeout=5)
            return response.status_code == 200
        except Exception as e:
            logger.error(f"健康检查失败: {e}")
            return False

    def detect_from_json_file(self, json_path: str, timeout: int = 300) -> Dict[str, Any]:
        """
        从 JSON 文件发送检测请求

        Args:
            json_path: JSON 文件路径
            timeout: 超时时间（秒）

        Returns:
            API 响应
        """
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"JSON 文件不存在: {json_path}")

        logger.info(f"发送检测请求: {json_path}")
        logger.info(f"API 地址: {self.api_url}")

        with open(json_path, 'rb') as f:
            files = {"file": (os.path.basename(json_path), f, "application/json")}
            response = requests.post(self.api_url, files=files, timeout=timeout)

        response.raise_for_status()
        result = response.json()

        logger.info(f"检测完成 | 结果数量: {len(result.get('imgList', []))}")
        return result

    def detect_from_data(self, data: Dict[str, Any], timeout: int = 300) -> Dict[str, Any]:
        """
        从字典数据发送检测请求

        Args:
            data: 请求数据
            timeout: 超时时间（秒）

        Returns:
            API 响应
        """
        # 保存到临时文件
        temp_json = "_temp_request.json"
        with open(temp_json, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)

        try:
            result = self.detect_from_json_file(temp_json, timeout)
            return result
        finally:
            if os.path.exists(temp_json):
                os.remove(temp_json)

    def save_result(self, result: Dict[str, Any], output_path: str):
        """
        保存检测结果

        Args:
            result: 检测结果
            output_path: 输出路径
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        logger.info(f"结果已保存: {output_path}")


def process_tif_and_detect(
    tif_path: str,
    api_url: str = "http://localhost:42266/detect",
    project_code: str = "PROJECT001",
    img_time: Optional[str] = None,
    slice_size: int = 640,
    overlap: int = 0,
    max_slices: Optional[int] = None,
    save_json: bool = True,
    save_result: bool = True,
    output_dir: Optional[str] = None
) -> Dict[str, Any]:
    """
    处理 TIF 并调用检测 API（一站式函数）

    Args:
        tif_path: TIF 文件路径
        api_url: API 地址
        project_code: 项目代码
        img_time: 图片时间
        slice_size: 切片尺寸
        overlap: 重叠像素
        max_slices: 最大切片数（测试用）
        save_json: 是否保存请求 JSON
        save_result: 是否保存检测结果
        output_dir: 输出目录

    Returns:
        检测结果
    """
    from tif_preprocessor import TIFPreprocessor

    # 1. 预处理 TIF
    logger.info(f"开始处理 TIF: {tif_path}")
    preprocessor = TIFPreprocessor(slice_size=slice_size, overlap=overlap)
    slices = preprocessor.process_tif(tif_path, max_slices=max_slices)

    # 2. 转换为 API 格式
    api_data = preprocessor.to_api_json(
        slices,
        project_code=project_code,
        img_time=img_time
    )

    # 3. 设置输出路径
    base_name = os.path.splitext(os.path.basename(tif_path))[0]
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    else:
        output_dir = os.path.dirname(tif_path) or "."

    json_path = os.path.join(output_dir, f"{base_name}_request.json")
    result_path = os.path.join(output_dir, f"{base_name}_result.json")

    # 4. 保存请求 JSON
    if save_json:
        preprocessor.save_json(api_data, json_path)

    # 5. 调用 API
    client = DetectionAPIClient(api_url)

    # 先检查健康状态
    if not client.health_check():
        logger.warning("API 服务健康检查失败，请确认服务是否启动")

    result = client.detect_from_data(api_data)

    # 6. 保存结果
    if save_result:
        client.save_result(result, result_path)

    return result


# ============ 命令行接口 ============
def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(description="检测 API 客户端")

    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # 子命令1: 从 JSON 文件调用
    json_parser = subparsers.add_parser("detect", help="从 JSON 文件发送检测请求")
    json_parser.add_argument("json_path", help="JSON 文件路径")
    json_parser.add_argument("--api-url", default="http://localhost:42266/detect", help="API 地址")
    json_parser.add_argument("-o", "--output", help="结果输出路径")

    # 子命令2: 处理 TIF 并调用
    tif_parser = subparsers.add_parser("process", help="处理 TIF 并调用检测 API")
    tif_parser.add_argument("tif_path", help="TIF 文件路径")
    tif_parser.add_argument("--api-url", default="http://localhost:42266/detect", help="API 地址")
    tif_parser.add_argument("--project-code", default="PROJECT001", help="项目代码")
    tif_parser.add_argument("--img-time", help="图片时间")
    tif_parser.add_argument("-s", "--slice-size", type=int, default=640, help="切片尺寸")
    tif_parser.add_argument("--overlap", type=int, default=0, help="重叠像素")
    tif_parser.add_argument("--max-slices", type=int, help="最大切片数 (测试用)")
    tif_parser.add_argument("--output-dir", help="输出目录")

    # 子命令3: 健康检查
    health_parser = subparsers.add_parser("health", help="健康检查")
    health_parser.add_argument("--api-url", default="http://localhost:42266/detect", help="API 地址")

    args = parser.parse_args()

    if args.command == "detect":
        client = DetectionAPIClient(args.api_url)
        result = client.detect_from_json_file(args.json_path)
        if args.output:
            client.save_result(result, args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))

    elif args.command == "process":
        result = process_tif_and_detect(
            tif_path=args.tif_path,
            api_url=args.api_url,
            project_code=args.project_code,
            img_time=args.img_time,
            slice_size=args.slice_size,
            overlap=args.overlap,
            max_slices=args.max_slices,
            output_dir=args.output_dir
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))

    elif args.command == "health":
        client = DetectionAPIClient(args.api_url)
        if client.health_check():
            print("✅ API 服务正常")
        else:
            print("❌ API 服务异常")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()