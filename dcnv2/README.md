# DCNv2 模块集成说明

## 概述

本模块将 DCNv2（可变形卷积 v2）集成到 YOLOv8 中，用于替换 backbone 末端的 C2f 模块，以提升模型对目标形变的适应能力。

---

## 文件结构

```
workspace/
├── dcnv2/                          # DCNv2 模块目录
│   ├── __init__.py                 # 模块导出
│   ├── dcn_v2.py                   # 核心代码
│   ├── setup.py                    # CUDA 编译脚本（可选）
│   └── README.md                   # 本说明文件
├── configs/
│   └── yolov8_dcn.yaml             # DCN 模型配置文件
├── register_dcn.py                 # 注册脚本
├── train_dcn.py                    # 训练脚本
├── dataset_local.yaml              # 本地数据集配置
└── dataset_docker.yaml             # Docker 数据集配置
```

---

## 核心模块说明

### dcn_v2.py 中的类

| 类名 | 说明 | 位置 |
|------|------|------|
| `DCNv2` | 基础可变形卷积模块 | 第 205-305 行 |
| `DCNv2Pack` | DCNv2 + BN + 激活函数 | 第 308-348 行 |
| `Bottleneck_DCN` | 使用 DCNv2 的 Bottleneck | 第 351-364 行 |
| `C2f_DCN` | 替换 C2f 的模块（关键） | 第 367-401 行 |

### 模块关系

```
C2f_DCN (替换 C2f 的模块)
  └── Bottleneck_DCN (内部使用)
        └── DCNv2Pack (第二个 3x3 卷积)
              └── DCNv2 (核心可变形卷积 v2)
```

---

## 集成步骤

### 步骤 1：DCNv2 模块文件

模块文件已存在于 `workspace/dcnv2/` 目录下，包含：

- `dcn_v2.py` - 核心实现，包含 DCNv2、C2f_DCN 等类
- `__init__.py` - 模块导出
- `setup.py` - 可选的 CUDA 编译脚本

 dcnv2/
  ├── __init__.py      # 模块导出
  ├── dcn_v2.py        # 核心代码，包含：
  │   ├── DCNv2        # 基础可变形卷积
  │   ├── DCNv2Pack    # DCNv2 + BN + 激活函数
  │   ├── Bottleneck_DCN  # 使用 DCNv2 的 Bottleneck
  │   └── C2f_DCN      # 替换 C2f 的模块 ← 关键！
  └── setup.py         # CUDA 编译脚本（可选）

  C2f_DCN 在 dcn_v2.py 第 367-401 行

### 步骤 2：创建模型配置文件

配置文件位置：`workspace/configs/yolov8_dcn.yaml`

关键修改 - backbone 第 8 层用 C2f_DCN 替换 C2f：

```yaml
backbone:
  - [-1, 1, Conv, [64, 3, 2]]       # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]      # 1-P2/4
  - [-1, 3, C2f, [128, True]]       # 2
  - [-1, 1, Conv, [256, 3, 2]]      # 3-P3/8
  - [-1, 6, C2f, [256, True]]       # 4
  - [-1, 1, Conv, [512, 3, 2]]      # 5-P4/16
  - [-1, 6, C2f, [512, True]]       # 6
  - [-1, 1, Conv, [1024, 3, 2]]     # 7-P5/32
  - [-1, 3, C2f_DCN, [1024, True]]  # 8 ← 里用 C2f_DCN 替换 C2f
  - [-1, 1, SPPF, [1024, 5]]        # 9
```

### 步骤 3：注册模块到 ultralytics

运行注册脚本：
脚本：D:\FT_YOLOV8_file\workspace\register_dcn.py

```bash
python register_dcn.py
```

该脚本会执行以下操作：

| 操作 | 目标文件 | 说明 |
|------|----------|------|
| 复制 dcnv2 目录 | `ultralytics/nn/modules/dcnv2/` | 把模块复制到 ultralytics 包内 |
| 修改 block.py | `ultralytics/nn/modules/block.py` | 添加 C2f_DCN 导入 |
| 修改 __init__.py | `ultralytics/nn/modules/__init__.py` | 导出 C2f_DCN |
| 修改 tasks.py | `ultralytics/nn/tasks.py` | 让模型解析器识别 C2f_DCN |


注册后文件位置：
- 本地 conda 环境：`D:\conda_envs\yolov8_gpu\lib\site-packages\ultralytics\nn\modules\dcnv2\`
- Docker 容器内：`/usr/src/ultralytics/ultralytics/nn/modules/dcnv2/`

### 步骤 4：训练/使用

```python
from ultralytics import YOLO

# 创建 DCN 模型
model = YOLO('configs/yolov8_dcn.yaml')

# 训练
model.train(data='dataset.yaml', epochs=100)

# 推理
results = model.predict('image.jpg')
```

---

## 流程图

```
┌─────────────────────────────────────────────────────────┐
│  1. dcnv2/dcn_v2.py                                     │
│     定义 DCNv2, C2f_DCN 等模块                          │
└─────────────────┬───────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────┐
│  2. configs/yolov8_dcn.yaml                             │
│     模型配置，指定使用 C2f_DCN                          │
└─────────────────┬───────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────┐
│  3. python register_dcn.py                              │
│     注册模块到 ultralytics 框架                         │
│     - 复制文件到 ultralytics/nn/modules/dcnv2/          │
│     - 修改 block.py, __init__.py, tasks.py              │
└─────────────────┬───────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────┐
│  4. 训练/推理                                           │
│     model = YOLO('configs/yolov8_dcn.yaml')             │
│     model.train(...)                                    │
└─────────────────────────────────────────────────────────┘
```

---

## 使用方法

### 本地 GPU 环境

```bash
# 1. 注册模块
python register_dcn.py

# 2. 测试模块
python train_dcn_se.py --test

# 3. 开始训练
python train_dcn_se.py --train
```

### Docker 环境

```bash
# 一键测试
docker run --rm -v "D:\FT_YOLOV8_file\workspace:/workspace" -w /workspace yolov8:v8.25.0 bash -c "python register_dcn.py && python train_dcn_se.py --test"

# 进入容器交互
docker run -it --rm -v "D:\FT_YOLOV8_file\workspace:/workspace" -w /workspace yolov8:v8.25.0 bash

# 在容器内
python register_dcn.py
python train_dcn_se.py --test
python train_dcn_se.py --train
```

### Docker CPU 训练（小参数）

```bash
python register_dcn.py && python -c "from ultralytics import YOLO; model = YOLO('configs/yolov8_dcn.yaml'); model.train(data='dataset_docker.yaml', epochs=10, batch=2, imgsz=320, workers=0, device='cpu', project='/workspace/results', name='dcn_docker_train')"
```

---

## 训练参数说明

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `data` | 数据集配置文件 | `dataset_local.yaml` (本地) / `dataset_docker.yaml` (Docker) |
| `epochs` | 训练轮数 | 100 |
| `batch` | 批次大小 | GPU: 16, CPU: 2 |
| `imgsz` | 图片尺寸 | GPU: 640, CPU: 320 |
| `workers` | 数据加载线程数 | GPU: 4-8, CPU: 0 |
| `device` | 训练设备 | `0` (GPU) / `cpu` |

---

## 恢复原始 ultralytics

如果需要恢复原始的 ultralytics 包：

```bash
python register_dcn.py --restore
```

---

## 验证结果

| 环境 | 模块测试 | 模型创建 | 前向传播 | 训练 |
|------|----------|----------|----------|------|
| 本地 GPU (RTX 3060) | ✅ | ✅ | ✅ | ✅ |
| Docker CPU | ✅ | ✅ | ✅ | ⚠️ 需小参数 |

---

## 注意事项

1. **每次新容器都要运行** `python register_dcn.py`，因为容器重启后修改会丢失
2. **Docker CPU 训练** 内存消耗大，建议使用小 batch 和小图片尺寸
3. **数据集路径**：本地用 `dataset_local.yaml`，Docker 用 `dataset_docker.yaml`
4. **训练结果** 保存在 `workspace/results/` 目录下
