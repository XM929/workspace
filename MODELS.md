# YOLOv8 预训练模型说明

## Docker镜像中包含的模型

本Docker镜像已包含以下预训练模型权重（已复制到 `/workspace/models/`）：

### 目标检测模型 (Detection)
| 模型文件 | 大小 | 参数量 | 用途 | 推荐场景 |
|---------|------|--------|------|----------|
| `yolov8n.pt` | 6.3MB | 3.2M | Nano - 最小最快 | 边缘设备、实时检测、资源受限 |
| `yolov8m.pt` | 50MB | 25.9M | Medium - 中等 | 平衡速度和精度的通用场景 |

### 实例分割模型 (Segmentation)
| 模型文件 | 大小 | 参数量 | 用途 |
|---------|------|--------|------|
| `yolov8n-seg.pt` | 6.8MB | 3.4M | Nano分割 | 轻量级实例分割 |
| `yolov8m-seg.pt` | 53MB | 27.3M | Medium分割 | 中等精度实例分割 |

### 旋转目标检测模型 (OBB - Oriented Bounding Box)
| 模型文件 | 大小 | 参数量 | 用途 |
|---------|------|--------|------|
| `yolov8n-obb.pt` | 6.3MB | 3.2M | Nano旋转框 | 遥感图像、文本检测 |
| `yolov8m-obb.pt` | 51MB | 26.4M | Medium旋转框 | 高精度旋转目标检测 |

## 缺失的模型尺寸

镜像中**未包含**以下尺寸（如需使用，训练时会自动下载）：
- `yolov8s.pt` (Small - 11.2M参数, 22MB)
- `yolov8l.pt` (Large - 43.7M参数, 87MB)
- `yolov8x.pt` (XLarge - 68.2M参数, 136MB)

## 使用方法

### 方法1：在训练脚本中使用
```python
from ultralytics import YOLO

# 使用workspace中的模型
model = YOLO('/workspace/models/yolov8n.pt')
# 或使用容器中的模型
model = YOLO('/usr/src/ultralytics/ultralytics/weights/yolov8m.pt')

results = model.train(data='/workspace/dataset.yaml', epochs=100)
```

### 方法2：命令行使用
```bash
# 使用workspace中的模型
yolo train model=/workspace/models/yolov8n.pt data=/workspace/dataset.yaml epochs=100

# 使用容器中的模型
yolo train model=/usr/src/ultralytics/ultralytics/weights/yolov8m.pt data=/workspace/dataset.yaml epochs=100
```

### 方法3：使用模型名称（自动查找）
```bash
# 如果在/usr/src/ultralytics目录下运行，可以直接用名称
cd /usr/src/ultralytics
yolo train model=yolov8n.pt data=/workspace/dataset.yaml epochs=100
```

## 不同任务使用不同模型

### 目标检测 (Detection)
```bash
yolo train model=/workspace/models/yolov8n.pt task=detect data=/workspace/dataset.yaml
```

### 实例分割 (Segmentation)
```bash
yolo train model=/workspace/models/yolov8n-seg.pt task=segment data=/workspace/dataset.yaml
```

### 旋转目标检测 (OBB)
```bash
yolo train model=/workspace/models/yolov8n-obb.pt task=obb data=/workspace/dataset.yaml
```

## 性能对比

### YOLOv8n vs YOLOv8m (在COCO数据集上)

**YOLOv8n (Nano)**
- 参数: 3.2M
- 速度: ~80 FPS (V100)
- mAP: ~37.3%
- 适用: 实时应用、边缘设备

**YOLOv8m (Medium)**
- 参数: 25.9M
- 速度: ~50 FPS (V100)
- mAP: ~50.2%
- 适用: 高精度应用、服务器部署

## 如何下载其他模型

如果需要使用镜像中没有的模型（如yolov8s/l/x），有两种方式：

### 方法1：训练时自动下载
```bash
# YOLOv8会自动从GitHub下载
yolo train model=yolov8s.pt data=/workspace/dataset.yaml epochs=100
```

### 方法2：手动下载到workspace
在容器内执行：
```bash
cd /workspace/models
wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt
wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8l.pt
wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8x.pt
```

## 模型选择建议

- **原型开发/快速测试**: yolov8n.pt
- **生产环境平衡**: yolov8m.pt
- **需要更高精度**: 下载yolov8l.pt或yolov8x.pt
- **实例分割任务**: yolov8n-seg.pt或yolov8m-seg.pt
- **旋转目标（遥感/文档）**: yolov8n-obb.pt或yolov8m-obb.pt

## 修改配置文件使用模型

编辑 `train_custom.yaml`:
```yaml
# 使用workspace中的模型
model: /workspace/models/yolov8n.pt

# 或使用容器中的模型
model: /usr/src/ultralytics/ultralytics/weights/yolov8m.pt
```
