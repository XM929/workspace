# from flask import Flask, request, jsonify, send_file, make_response
from flask import Flask, request, jsonify
from collections import OrderedDict
from ultralytics import YOLO
import os
import cv2
# import random
# import datetime
import logging
# import requests
# import shutil
import json
# import time
# import traceback
# import inspect
# import io
import numpy as np
# from scipy.interpolate import interp1d
import math
import torch
import base64

import concurrent.futures

from tif_preprocessor import TIFPreprocessor
# 处理TIF影像

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
# os.environ['NCCL_DEBUG'] = "INFO"

# 日志文件
log_file_path = '/usr/output_dir/logs/base64_app.log'
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s %(message)s', datefmt='%m%d%Y %I:%M:%S %p', filename=log_file_path)
logger = logging.getLogger(__name__)

app = Flask(__name__)

'''
客户端 POST 请求 (JSON文件)
          ↓
      /detect 路由
          ↓
    check_input_file() → 解析JSON、base64解码
          ↓
    process_image() → OpenCV格式转换
          ↓
    批次分割 (每批最多15张)
          ↓
    ThreadPoolExecutor 多GPU并行推理
          ↓
    process_batch() → YOLO推理 + 选择中心最近的框
          ↓
    format_response() → 格式化输出
          ↓
    返回 JSON 响应
'''

class API:
    def __init__(self, model_dir='weights'):
        self.output_dir = '/usr/output_dir'
        self.model_dir = model_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.logger = logger
        self.num_gups = torch.cuda.device_count()
        
        # 如果没有检测到 GPU，使用 CPU（num_gups 设为 1）
        if self.num_gups == 0:
            self.logger.warning("No GPU detected, will use CPU for inference")
            self.num_gups = 1
        
        self.logger.info(f"Available GPUs: {self.num_gups}")

        # 模型列表
        self.model_list = ['best_new.pt']
        self.basedir = os.path.abspath(os.path.dirname(__file__))

        # 类别映射
        # self.label = {"JC-1": 0, "JC-2": 1, "LT-1": 2, "LT-2": 3, "JX": 4,}

        # self.label = {0: "JC-1", 1: "JC-2", 2: "LT-1", 3: "LT-2", 4: "JX"}
        # self.label = {"未开工": "0", "基础进行中": "1,1", "基础已完成": "1,2", "立塔进行中": "2,1", "立塔已完成": "2,2", "架线": "3"}

        # self.label = {0: "基础进行中", 1: "基础已完成", 2: "立塔进行中", 3: "立塔已完成", 4: "架线"}
        self.label = {
            0: "2,1", 
            1: "2,2", 
            2: "3,1", 
            3: "3,2", 
            4: "4"
        }

        #  self.label = {"1,1": "JC-1", "1,2": "JC-2", "2,1": "LT-1", "2,2": "LT-2", "3"："JX"}


        # 设置各模型阈值
        self.models_threshold = {"best_new.pt": {'conf': 0.1, 'iou': 0.4}}

        # 加载模型
        self.models = self.load_models()
    

    def load_models(self):
        """加载模型"""
        models = {}
        self.logger.info(f'loading models: {self.model_list}')
        self.logger.info(str(self.model_list))
        
        # 确定使用 CPU 还是 GPU
        use_cuda = torch.cuda.is_available()
        
        for model_name in self.model_list:
            model_path = os.path.join(self.basedir, self.model_dir, model_name)
            # 如果没有 GPU，只创建一个 CPU 模型实例
            if not use_cuda:
                models[model_name] = [YOLO(model_path).to('cpu')]
            else:
                # 有 GPU 时，为每个 GPU 创建一个模型实例
                models[model_name] = [
                    YOLO(model_path).to(f'cuda:{i}')
                    for i in range(self.num_gups)
                ]
        
        self.logger.info('Models loaded successfully！')
        return models
    
    def meters_to_degrees(self, meters, latitude):

        earth_radius = 6371393.0
        delta_lat = meters / earth_radius * (180.0 / math.pi) # 纬度
        delta_lon = meters / (earth_radius * math.cos(math.radians(latitude))) * (180.0 / math.pi) # 经度
        return delta_lat, delta_lon
    

    def check_input_file(self, request):
        if request.method == 'POST':
            if 'file' not in request.files:
                return {'message': 'No JSON file provided'}

            file = request.files['file']
            if not file.filename.endswith('.json'):
                return {'message': 'Invalid file type'}
            try:         
                json_data = json.load(file.stream)
                if not isinstance(json_data, dict):
                    return {'message': 'Invalid JSON format'}
                required_fields = ['imgType', 'projectCode', 'imgTime']
                if any(field not in json_data for field in required_fields):
                    return {'message': 'Missing required fields'}

                checked_files = []
                for img_item in json_data.get('imgList', []):
                    if not all(k in img_item for k in ['id', 'lnglat', 'tempId', 'value']):
                        continue

                    lnglat = img_item['lnglat']

                    if json_data.get('isFirstIssue') == 1:
                        delta_lat, _ = self.meters_to_degrees(15, lnglat[1])
                        lnglat[1] -= delta_lat
                    try:
                        image_data = base64.b64decode(img_item['value'])
                        checked_files.append((
                            image_data,
                            img_item['id'],
                            lnglat,
                            img_item['tempId']
                        ))
                    except Exception as e:
                        self.logger.error("Error decoding base64 image: %s", e)
                            
                if not checked_files:
                    return {'message': 'No valid images provided'}

                return (
                    checked_files,
                    json_data['imgType'],
                    json_data['projectCode'],
                    json_data['imgTime']
                )
            except Exception as e:
                self.logger.error(f'Error parsing Json file: {e}')
                return {'message': 'Error parsing Json file'}
    
    def process_image(self, image_data): 
        # 将 base64 编码的图片解码为 OpenCV 格式 (numpy数组)
        try: 
            img_np = np.frombuffer(image_data, dtype=np.uint8)
            img = cv2.imdecode(img_np, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Invalid image data")
            if img.shape[-1] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            return img
        except Exception as e:
            self.logger.error(f"Image processing error: {e}")
            return None

    def format_response(self, class_id, id, lnglat, tempId):
        defect_type = self.label.get(class_id, '1')
        return {
            'id': id,
            'lnglat': lnglat,
            'tempId': tempId,
            'value': defect_type
        }

    def process_batch(self, model, images, metadatas):
        self.logger.info(f"开始推理 | 图片数量：{len(images)} | 设备：{model.device}")
        try:
            # results = model.predict(
            #     images,
            #     conf=self.models_threshold['best_new.pt']['conf'],
            #     iou=self.models_threshold['best_new.pt']['iou'],
            #     device='cuda' if torch.cuda.is_available() else 'cpu',
            #     batch=len(images)
            # )
            # device_ids = ','.join(map(str, range(torch.cuda.device_count())))
            results = model.predict(
                images,
                conf=self.models_threshold['best_new.pt']['conf'],
                iou=self.models_threshold['best_new.pt']['iou'],
                device=model.device,
                batch=len(images),
                verbose = True
            )
            self.logger.debug(f"Multi-GPU模式 | 使用{self.num_gups}个GPU | 总批次: {len(images)}")


            processed = []
            for i, (result, (id, lnglat, tempId)) in enumerate(zip(results, metadatas)):
                boxes = result.boxes
                if not boxes:
                    processed.append(self.format_response(None, id, lnglat, tempId))
                    continue
                # self.logger.info(f"Detected bbox {boxes}")
                closest_bbox = None
                min_distance = float('inf')
                img_h, img_w = result.orig_shape
                center = (img_w//2, img_h//2)

                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    bbox_center = ((x1+x2)/2, (y1+y2)/2)
                    distance = (bbox_center[0]-center[0])**2 + (bbox_center[1]-center[1])**2

                    if distance < min_distance:
                        min_distance = distance
                        closest_bbox = box
                # self.logger.info(f"Closest box: {closest_bbox}")

                if closest_bbox:
                    class_id = int(closest_bbox.cls[0].item())
                    processed.append(self.format_response(class_id, id, lnglat, tempId))
                else:
                    processed.append(self.format_response(None, id, lnglat, tempId))
            
            del results
            if torch.cuda.is_available():
                torch.cuda.synchronize(model.device)
                torch.cuda.empty_cache()

            return processed

        except Exception as e:
            self.logger.error(f"batch processsing error: {e}")
            return [self.format_response(None, m[0], m[1], m[2]) for m in metadatas]
    
    def process(self):
        # info = {}
        try:
            # info['ip'] = request.remote_addr
            if request.method != 'POST':
                self.logger.warning(f"Non-POST request received: {request.method}")
                return jsonify({'message': 'Invalid request method'})
            check_result = self.check_input_file(request)
            if isinstance(check_result, dict):
                 return jsonify(check_result)

            checked_files, imgType, projectCode, imgTime = check_result
            batch_images = []
            batch_metadatas = []
            error_responses = []

            for file_data, id, lnglat, tempId in checked_files:
                img = self.process_image(file_data)
                if img is None:
                    error_responses.append(self.format_response(None, id, lnglat, tempId))
                    continue
                batch_images.append(img)
                batch_metadatas.append((id, lnglat, tempId))
            processed_results = []
            if batch_images:
                total_images = len(batch_images)
                gpu_count = max(1, self.num_gups)
                # per_gpu_batch = math.ceil(total_images / gpu_count)
                max_batch_size = 15
                # per_gpu_batch = min(math.ceil(total_images / gpu_count), max_batch_size)
                self.logger.info(
                    f"开始推理 | 总图片数：{total_images} | "
                    f"GPU数量：{gpu_count} | "
                    f"单卡批次：{max_batch_size}"
                )
                # split_batches = [
                #     batch_images[i:i+per_gpu_batch]
                #     for i in range(0, total_images, per_gpu_batch)
                # ]

                split_batches = [
                    batch_images[i:i+max_batch_size]
                    for i in range(0, total_images, max_batch_size)
                ]

                split_metadatas = [
                    batch_metadatas[i:i+max_batch_size]
                    for i in range(0, total_images, max_batch_size)
                ]
                self.logger.info(
                    f"分割批次：{len(split_batches)}个,"
                    f"各批次数量: {[len(b) for b in split_batches]}"
                )

                # split_metadatas = [
                #     batch_metadatas[i:i+per_gpu_batch]
                #     for i in range(0, total_images, per_gpu_batch)
                # ]

                # for model_name, model in self.models.items():
                #     for gpu_id, (sub_images, sub_metas) in enumerate(zip(split_batches, split_metadatas)):
                #         model = self.models['best_new.pt'][gpu_id]
                #         # model.to(f'cuda:{gpu_id}')
                #         results = self.process_batch(model, sub_images, sub_metas)
                    # break
                for model_name, model_group in self.models.items():
                    with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_gups) as executor:
                        futures = []

                        for batch_idx, (sub_images, sub_metas) in enumerate(zip(split_batches, split_metadatas)):
                            gpu_id = batch_idx % self.num_gups
                            current_model = model_group[gpu_id]
                            futures.append(
                                executor.submit(
                                    self.process_batch, 
                                    current_model, 
                                    sub_images, 
                                    sub_metas
                                )
                            )


                        # for gpu_id, (sub_images, sub_metas) in enumerate(zip(split_batches, split_metadatas)):
                        #     if gpu_id >= len(model_group):
                        #         continue
                        #     current_model = model_group[gpu_id]
                        #     futures.append(
                        #         executor.submit(
                        #             self.process_batch, 
                        #             current_model, 
                        #             sub_images, sub_metas
                        #         )
                        #     )
                        for future in concurrent.futures.as_completed(futures):
                            processed_results.extend(future.result())

            response_data = OrderedDict([
                ('imgType', imgType),
                ('projectCode', projectCode),
                ('imgTime', imgTime),
                ('imgList', processed_results + error_responses)
            ])
            return jsonify(response_data)
        except Exception as e:
            self.logger.error(f"Unexpected error in process method: {e}", exc_info=True)
            # 返回真实错误信息，便于调试
            return jsonify({
                'message': f'Processing error: {str(e)}',
                'error_type': type(e).__name__
            })

# 初始化API
api = API(model_dir='D:/FT_YOLOV8_file/workspace/results/yolov8_dcn_se_optimized_v2_low_fp/weights')

# index
@app.route("/detect", methods=['POST'])
def index():
    response = api.process()
    return response

# health
@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"health": True})


if __name__ == "__main__":
    # 简单测试 API 是否正常启动
    print("Starting server at http://0.0.0.0:42266")
    app.run(host="0.0.0.0", port=42266, debug=False)

