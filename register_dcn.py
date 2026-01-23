# -*- coding: utf-8 -*-
"""
注册 DCNv2 + SE 注意力模块到 Ultralytics YOLOv8

使用方法:
    1. 首先运行此脚本注册模块:
       python register_dcn.py

    2. 然后使用自定义配置训练:
       from ultralytics import YOLO
       model = YOLO('configs/yolov8_dcn.yaml')      # DCNv2
       model = YOLO('configs/yolov8_dcn_se.yaml')   # DCNv2 + SE
       model.train(data='dataset.yaml', epochs=100)

注意:
    - 此脚本会修改 ultralytics 包的源文件
    - 建议先备份原始文件
    - 支持 CPU 和 GPU (CUDA 10.2+)
"""

import os
import sys
import shutil
from pathlib import Path


def get_ultralytics_path():
    """获取 ultralytics 安装路径"""
    try:
        import ultralytics
        return Path(ultralytics.__file__).parent
    except ImportError:
        raise ImportError("请先安装 ultralytics: pip install ultralytics")


def backup_file(file_path):
    """备份文件"""
    backup_path = str(file_path) + '.backup'
    if not os.path.exists(backup_path):
        shutil.copy(file_path, backup_path)
        print(f"已备份: {file_path} -> {backup_path}")
    return backup_path


def register_dcn_module():
    """注册 DCNv2 模块到 ultralytics"""
    ultralytics_path = get_ultralytics_path()
    print(f"Ultralytics 路径: {ultralytics_path}")

    # 复制 DCNv2 模块到 ultralytics/nn/modules/
    dcn_source = Path(__file__).parent / 'dcnv2'
    dcn_dest = ultralytics_path / 'nn' / 'modules' / 'dcnv2'

    if not dcn_source.exists():
        # 使用当前目录
        dcn_source = Path.cwd() / 'dcnv2'

    if dcn_source.exists():
        if dcn_dest.exists():
            shutil.rmtree(dcn_dest)
        shutil.copytree(dcn_source, dcn_dest)
        print(f"已复制 DCNv2 模块到: {dcn_dest}")
    else:
        print(f"警告: 找不到 DCNv2 源目录: {dcn_source}")
        print("请确保 dcnv2 目录与此脚本在同一目录下")

    # 修改 block.py - 添加 C2f_DCN 导入
    block_file = ultralytics_path / 'nn' / 'modules' / 'block.py'
    backup_file(block_file)

    with open(block_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # 添加导入
    if 'C2f_DCN' not in content:
        # 在文件末尾添加 C2f_DCN 和 SE 类
        dcn_class_code = '''

# DCNv2 可变形卷积模块 + SE 注意力机制
try:
    from .dcnv2.dcn_v2 import DCNv2, DCNv2Pack, C2f_DCN, Bottleneck_DCN
    from .dcnv2.se_attention import SE, C2f_SE
    HAS_DCN = True
except ImportError:
    HAS_DCN = False
    # 如果导入失败，提供占位符
    class C2f_DCN(nn.Module):
        """C2f_DCN 占位符 - 需要安装 DCNv2 扩展"""
        def __init__(self, *args, **kwargs):
            raise ImportError("DCNv2 模块未正确安装，请运行: python register_dcn.py")

    class SE(nn.Module):
        """SE 占位符"""
        def __init__(self, *args, **kwargs):
            raise ImportError("SE 模块未正确安装，请运行: python register_dcn.py")

    class C2f_SE(nn.Module):
        """C2f_SE 占位符"""
        def __init__(self, *args, **kwargs):
            raise ImportError("SE 模块未正确安装，请运行: python register_dcn.py")
'''
        content += dcn_class_code

        # 添加到 __all__ 列表
        if '__all__ = (' in content:
            content = content.replace(
                '"TorchVision",',
                '"TorchVision",\n    "C2f_DCN",\n    "SE",\n    "C2f_SE",'
            )

        with open(block_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"已修改: {block_file}")

    # 修改 __init__.py - 添加导出
    init_file = ultralytics_path / 'nn' / 'modules' / '__init__.py'
    backup_file(init_file)

    with open(init_file, 'r', encoding='utf-8') as f:
        content = f.read()

    if 'C2f_DCN' not in content:
        # 添加导入
        if 'from .block import (' in content:
            content = content.replace(
                'from .block import (',
                'from .block import (\n    C2f_DCN,\n    SE,\n    C2f_SE,'
            )

        # 添加到 __all__
        if '"TorchVision",' in content:
            content = content.replace(
                '"TorchVision",',
                '"TorchVision",\n    "C2f_DCN",\n    "SE",\n    "C2f_SE",'
            )

        with open(init_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"已修改: {init_file}")

    # 修改 tasks.py - 添加模块解析支持
    tasks_file = ultralytics_path / 'nn' / 'tasks.py'
    backup_file(tasks_file)

    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()

    if 'C2f_DCN' not in content:
        # 添加导入
        if 'C2f,' in content and 'C2f_DCN' not in content:
            content = content.replace(
                'C2f,',
                'C2f,\n    C2f_DCN,\n    SE,\n    C2f_SE,'
            )

        # 添加到 base_modules
        if 'C2f,' in content:
            # 在 base_modules frozenset 中添加
            content = content.replace(
                '            C2f,\n',
                '            C2f,\n            C2f_DCN,\n            SE,\n            C2f_SE,\n'
            )

        # 添加到 repeat_modules
        if 'C2f,' in content:
            # 确保只替换一次
            lines = content.split('\n')
            in_repeat_modules = False
            new_lines = []
            added = False
            for line in lines:
                new_lines.append(line)
                if 'repeat_modules = frozenset(' in line:
                    in_repeat_modules = True
                if in_repeat_modules and 'C2f,' in line and 'C2f_DCN' not in line and not added:
                    indent = len(line) - len(line.lstrip())
                    new_lines.append(' ' * indent + 'C2f_DCN,')
                    added = True
                if in_repeat_modules and '}' in line:
                    in_repeat_modules = False
            content = '\n'.join(new_lines)

        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"已修改: {tasks_file}")

    print("\n===== DCNv2 + SE 注意力模块注册完成 =====")
    print("\n后续步骤:")
    print("1. 编译 CUDA 扩展 (可选，用于 GPU 加速):")
    print("   cd dcnv2 && python setup.py build_ext --inplace")
    print("\n2. 使用 DCNv2 模型配置训练:")
    print("   from ultralytics import YOLO")
    print("   model = YOLO('configs/yolov8_dcn.yaml')")
    print("   model.train(data='dataset.yaml', epochs=100)")
    print("\n3. 使用 DCNv2 + SE 注意力模型配置训练:")
    print("   model = YOLO('configs/yolov8_dcn_se.yaml')")
    print("   model.train(data='dataset.yaml', epochs=100)")


def restore_original():
    """恢复原始文件"""
    ultralytics_path = get_ultralytics_path()

    files_to_restore = [
        ultralytics_path / 'nn' / 'modules' / 'block.py',
        ultralytics_path / 'nn' / 'modules' / '__init__.py',
        ultralytics_path / 'nn' / 'tasks.py',
    ]

    for file_path in files_to_restore:
        backup_path = str(file_path) + '.backup'
        if os.path.exists(backup_path):
            shutil.copy(backup_path, file_path)
            print(f"已恢复: {file_path}")
        else:
            print(f"备份不存在: {backup_path}")

    # 删除 DCNv2 目录
    dcn_dest = ultralytics_path / 'nn' / 'modules' / 'dcnv2'
    if dcn_dest.exists():
        shutil.rmtree(dcn_dest)
        print(f"已删除: {dcn_dest}")

    print("\n已恢复原始文件")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--restore':
        restore_original()
    else:
        register_dcn_module()
