# YOLOv8 Docker训练指南

## 目录结构
```
workspace/
├── configs/              # 配置文件目录
│   ├── default.yaml     # YOLOv8默认配置
│   ├── yolov8_model.yaml # YOLOv8模型架构
│   └── dataset_example.yaml # 数据集配置示例
├── dataset.yaml         # 你的数据集配置文件
├── train_custom.yaml    # 自定义训练配置
├── train.py            # 训练脚本
├── datasets/           # 数据集目录
└── results/            # 训练结果目录
```

## 使用步骤

### 1. 准备数据集
将你的数据集放在 `workspace/datasets/` 目录下，按以下结构组织：
```
datasets/
├── images/
│   ├── train/          # 训练图像
│   ├── val/            # 验证图像
│   └── test/           # 测试图像（可选）
└── labels/
    ├── train/          # 训练标签（YOLO格式txt）
    ├── val/            # 验证标签
    └── test/           # 测试标签（可选）
```

### 2. 修改配置文件
编辑 `dataset.yaml` 文件，设置你的类别数量和名称。

编辑 `train_custom.yaml` 调整训练参数：
- `epochs`: 训练轮数（默认100）
- `batch`: 批次大小（默认16）
- `imgsz`: 图像大小（默认640）
- `lr0`: 初始学习率（默认0.01）
- 等等...

### 3. 进入Docker容器
```bash
docker exec -it yolov8_workspace bash
```

### 4. 运行训练

#### 方法A: 使用Python脚本
```bash
cd /workspace
python train.py
```

#### 方法B: 使用YOLOv8命令行
```bash
cd /usr/src/ultralytics
yolo train data=/workspace/dataset.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16 project=/workspace/results
```

#### 方法C: 使用配置文件
```bash
yolo cfg=/workspace/train_custom.yaml
```

### 5. 监控训练
训练结果会保存在 `workspace/results/` 目录下，包括：
- `weights/best.pt` - 最佳模型
- `weights/last.pt` - 最新模型
- `results.png` - 训练曲线图
- `confusion_matrix.png` - 混淆矩阵
- `train_batch*.jpg` - 训练批次样本

### 6. 验证模型
```bash
yolo val model=/workspace/results/exp/weights/best.pt data=/workspace/dataset.yaml
```

### 7. 推理预测
```bash
yolo predict model=/workspace/results/exp/weights/best.pt source=/workspace/dataset/images/test
```

## 常用命令

### 查看YOLOv8帮助
```bash
yolo help
```

### 导出模型
```bash
yolo export model=/workspace/results/exp/weights/best.pt format=onnx
```

### 查看GPU状态
```bash
nvidia-smi
```

## 调整训练参数说明

### 基础参数
- `epochs`: 训练轮数，增加可能提高精度但训练时间更长
- `batch`: 批次大小，受GPU内存限制，越大训练越快但占用内存越多
- `imgsz`: 输入图像大小，640是标准值，可以是320/416/512/640/1280等

### 学习率参数
- `lr0`: 初始学习率，一般0.01（SGD）或0.001（Adam）
- `lrf`: 最终学习率系数，最终lr = lr0 * lrf
- `momentum`: SGD动量，默认0.937
- `weight_decay`: 权重衰减，防止过拟合

### 数据增强参数
- `hsv_h/s/v`: 颜色空间增强
- `degrees`: 旋转角度
- `translate`: 平移范围
- `scale`: 缩放范围
- `fliplr`: 左右翻转概率
- `mosaic`: 马赛克增强（推荐保持1.0）

### 模型大小选择
- `yolov8n.pt`: Nano - 最快最小，精度较低
- `yolov8s.pt`: Small - 速度快，精度适中
- `yolov8m.pt`: Medium - 平衡速度和精度
- `yolov8l.pt`: Large - 精度高，速度较慢
- `yolov8x.pt`: XLarge - 最高精度，最慢

## 故障排除

### GPU不可用
如果GPU不可用（出现CUDA错误），使用CPU训练：
```bash
yolo train data=/workspace/dataset.yaml model=yolov8n.pt device=cpu
```

### 内存不足
减小batch size：
```bash
yolo train data=/workspace/dataset.yaml model=yolov8n.pt batch=8
```
或使用自动batch：
```bash
yolo train data=/workspace/dataset.yaml model=yolov8n.pt batch=-1
```

### 退出容器
```bash
exit
```

### 停止容器
```bash
docker stop yolov8_workspace
```

### 重新启动容器
```bash
docker start yolov8_workspace
docker exec -it yolov8_workspace bash
```
