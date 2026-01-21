# YOLOv8 Docker环境 - 完整配置说明

## 重要发现：镜像已包含预训练模型！✅

你的Docker镜像**已经包含**以下预训练模型权重，无需额外下载：

### 📦 已包含的模型（位于 `/workspace/models/`）

#### 1. 目标检测 (Detection)
- **yolov8n.pt** (6.3MB) - Nano版本，最快速度
- **yolov8m.pt** (50MB) - Medium版本，平衡性能

#### 2. 实例分割 (Instance Segmentation)
- **yolov8n-seg.pt** (6.8MB) - Nano分割
- **yolov8m-seg.pt** (53MB) - Medium分割

#### 3. 旋转目标检测 (Oriented Bounding Box)
- **yolov8n-obb.pt** (6.3MB) - Nano旋转框
- **yolov8m-obb.pt** (51MB) - Medium旋转框

**总计: 173MB 的预训练权重**

---

## 工作目录结构

```
d:\FT_YOLOV8_file\workspace\
├── models/                    # ✨ 预训练模型目录（已复制）
│   ├── yolov8n.pt            # 6.3MB
│   ├── yolov8m.pt            # 50MB
│   ├── yolov8n-seg.pt        # 6.8MB
│   ├── yolov8m-seg.pt        # 53MB
│   ├── yolov8n-obb.pt        # 6.3MB
│   └── yolov8m-obb.pt        # 51MB
│
├── configs/                   # YOLOv8配置文件
│   ├── default.yaml          # 默认配置
│   ├── yolov8_model.yaml     # 模型架构
│   └── dataset_example.yaml  # 数据集配置示例
│
├── datasets/                  # 你的训练数据集
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
│
├── results/                   # 训练结果输出
│
├── dataset.yaml              # 数据集配置文件（需要修改）
├── train_custom.yaml         # 自定义训练配置（需要修改）
├── train.py                  # Python训练脚本
├── README.md                 # 使用指南
└── MODELS.md                 # 模型详细说明
```

---

## 快速开始训练

### 步骤1：准备数据集
将你的数据集放入 `workspace/datasets/` 并编辑 `dataset.yaml`：

```yaml
path: /workspace/datasets
train: images/train
val: images/val

nc: 2  # 类别数量
names:
  0: class1
  1: class2
```

### 步骤2：修改训练参数
编辑 `train_custom.yaml`，选择合适的模型：

```yaml
# 选择模型（镜像已包含，无需下载！）
model: /workspace/models/yolov8n.pt  # 快速训练
# model: /workspace/models/yolov8m.pt  # 更高精度

# 训练参数
epochs: 100
batch: 16
imgsz: 640
```

### 步骤3：开始训练

**方法A：使用Python脚本**
```bash
docker exec -it yolov8_workspace bash
cd /workspace
python train.py
```

**方法B：使用命令行**
```bash
docker exec -it yolov8_workspace bash -c "cd /usr/src/ultralytics && yolo train model=/workspace/models/yolov8n.pt data=/workspace/dataset.yaml epochs=100 batch=16 imgsz=640 project=/workspace/results"
```

**方法C：使用配置文件**
```bash
docker exec -it yolov8_workspace bash -c "cd /usr/src/ultralytics && yolo cfg=/workspace/train_custom.yaml"
```

---

## 模型选择指南

### 🏃 速度优先 → yolov8n.pt
- 参数: 3.2M (6.3MB)
- 速度: ~80 FPS
- 适用: 实时检测、边缘设备、原型开发

### ⚖️ 平衡选择 → yolov8m.pt
- 参数: 25.9M (50MB)
- 速度: ~50 FPS
- 适用: 生产环境、一般应用

### 🎯 精度优先 → 需要手动下载
- yolov8l.pt (87MB) 或 yolov8x.pt (136MB)
- 训练时会自动从GitHub下载

### 🎨 实例分割任务
- yolov8n-seg.pt 或 yolov8m-seg.pt
- 需要设置 `task: segment`

### 📐 旋转目标检测（遥感/文档）
- yolov8n-obb.pt 或 yolov8m-obb.pt
- 需要设置 `task: obb`

---

## 关键训练参数说明

### 必须修改的参数
```yaml
model: /workspace/models/yolov8n.pt  # 选择模型
data: /workspace/dataset.yaml         # 数据集配置
nc: 2                                 # 类别数量（在dataset.yaml中）
names: [class1, class2]               # 类别名称（在dataset.yaml中）
```

### 常用调整参数
```yaml
epochs: 100        # 训练轮数 (50-300)
batch: 16          # 批次大小 (8/16/32，根据GPU内存)
imgsz: 640         # 图像大小 (320/416/640/1280)
lr0: 0.01         # 初始学习率 (0.001-0.01)
patience: 50       # 早停轮数
device: 0          # GPU编号 (0 或 cpu)
```

### 数据增强参数
```yaml
mosaic: 1.0        # 马赛克增强（强烈推荐保持1.0）
fliplr: 0.5        # 左右翻转
hsv_h: 0.015       # 色调增强
hsv_s: 0.7         # 饱和度增强
scale: 0.5         # 缩放范围
```

---

## 训练结果查看

训练完成后，结果保存在 `workspace/results/exp/`:

- `weights/best.pt` - 最佳模型权重
- `weights/last.pt` - 最后一轮权重
- `results.png` - 训练曲线（损失、精度、召回率）
- `confusion_matrix.png` - 混淆矩阵
- `val_batch0_labels.jpg` - 验证集标签
- `val_batch0_pred.jpg` - 验证集预测

---

## 常见问题

### Q: 需要联网下载模型吗？
**A: 不需要！** 镜像已包含yolov8n和yolov8m的所有变体（检测/分割/旋转框），可以直接使用。

### Q: 如何使用yolov8s/l/x？
**A:** 这些模型镜像中未包含，但训练时指定模型名称会自动下载：
```bash
yolo train model=yolov8s.pt data=/workspace/dataset.yaml
```

### Q: 内存不足怎么办？
**A:** 减小batch size或使用自动批次：
```yaml
batch: 8          # 减小批次
# 或
batch: -1         # 自动调整
```

### Q: 如何使用GPU？
**A:** 确保安装NVIDIA驱动和Docker GPU支持，然后启动容器时添加 `--gpus all`：
```bash
docker run -d --name yolov8_workspace --gpus all \
  -v "d:/FT_YOLOV8_file/workspace:/workspace" \
  yolov8:v8.25.0 bash -c "sleep infinity"
```

### Q: 如何更改任务类型？
**A:** 修改配置文件中的task参数：
```yaml
task: detect   # 目标检测
task: segment  # 实例分割
task: obb      # 旋转目标检测
task: pose     # 姿态估计
task: classify # 分类
```

---

## 容器管理命令

```bash
# 查看容器状态
docker ps -a

# 启动容器
docker start yolov8_workspace

# 停止容器
docker stop yolov8_workspace

# 进入容器
docker exec -it yolov8_workspace bash

# 查看容器日志
docker logs yolov8_workspace

# 删除容器
docker rm yolov8_workspace
```

---

## 下一步操作

1. ✅ 准备数据集（YOLO格式）
2. ✅ 编辑 `dataset.yaml` 配置类别
3. ✅ 编辑 `train_custom.yaml` 选择模型和参数
4. ✅ 运行训练命令
5. ✅ 查看 `workspace/results/` 中的结果

**所有模型已就绪，可以立即开始训练！** 🚀
