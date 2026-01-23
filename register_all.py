# -*- coding: utf-8 -*-
"""
注册所有自定义模块到 Ultralytics YOLOv8

此脚本一次性注册所有模块，包括：
- DCNv2 可变形卷积
- SE (Squeeze-and-Excitation) 注意力机制
- GAM (Global Attention Mechanism) 注意力机制
- 所有组合模块

使用方法:
    1. 运行此脚本注册所有模块:
       python register_all.py

    2. 然后使用任意配置训练:
       # DCNv2 + SE
       from ultralytics import YOLO
       model = YOLO('configs/yolov8_dcn_se.yaml')
       model.train(data='dataset.yaml', epochs=100)

       # DCNv2 + GAM
       model = YOLO('configs/yolov8_dcn_gam.yaml')
       model.train(data='dataset.yaml', epochs=100)

注意:
    - 此脚本会修改 ultralytics 包的源文件
    - 建议先备份原始文件
    - 支持 CPU 和 GPU (CUDA 10.2+)
    - 注册了所有模块后，可以灵活使用任意配置

恢复原始文件:
    python register_all.py --restore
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


def register_all_modules():
    """注册所有自定义模块到 ultralytics"""
    ultralytics_path = get_ultralytics_path()
    print(f"Ultralytics 路径: {ultralytics_path}")

    # 复制所有模块到 ultralytics/nn/modules/
    module_source = Path(__file__).parent / 'dcnv2'
    module_dest = ultralytics_path / 'nn' / 'modules' / 'dcnv2'

    if not module_source.exists():
        # 使用当前目录
        module_source = Path.cwd() / 'dcnv2'

    if module_source.exists():
        if module_dest.exists():
            shutil.rmtree(module_dest)
        shutil.copytree(module_source, module_dest)
        print(f"已复制所有模块到: {module_dest}")
    else:
        print(f"警告: 找不到源目录: {module_source}")
        print("请确保 dcnv2 目录与此脚本在同一目录下")

    # 修改 block.py - 添加所有自定义模块导入
    block_file = ultralytics_path / 'nn' / 'modules' / 'block.py'
    backup_file(block_file)

    with open(block_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # 检查是否已注册
    if 'C2f_DCN_GAM' not in content:
        # 添加所有模块的导入代码
        import_code = '''

# 自定义模块：DCNv2 可变形卷积 + 注意力机制
try:
    # DCNv2 可变形卷积
    from .dcnv2.dcn_v2 import DCNv2, DCNv2Pack, C2f_DCN, Bottleneck_DCN

    # SE 注意力机制
    from .dcnv2.se_attention import SE, C2f_SE

    # DCNv2 + SE 组合
    from .dcnv2.dcn_se import C2f_DCN_SE

    # GAM 注意力机制
    from .dcnv2.gam_attention import GAM, C2f_GAM

    # DCNv2 + GAM 组合
    from .dcnv2.dcn_gam import GAM_Concat_C2f, C2f_DCN_GAM

    HAS_ALL_CUSTOM_MODULES = True
except ImportError:
    HAS_ALL_CUSTOM_MODULES = False
    # 如果导入失败，提供占位符
    class C2f_DCN(nn.Module):
        """占位符 - 请运行: python register_all.py"""
        def __init__(self, *args, **kwargs):
            raise ImportError("模块未正确安装，请运行: python register_all.py")

    class SE(nn.Module):
        """占位符"""
        def __init__(self, *args, **kwargs):
            raise ImportError("模块未正确安装，请运行: python register_all.py")

    class GAM(nn.Module):
        """占位符"""
        def __init__(self, *args, **kwargs):
            raise ImportError("模块未正确安装，请运行: python register_all.py")

    class C2f_DCN_SE(nn.Module):
        """占位符"""
        def __init__(self, *args, **kwargs):
            raise ImportError("模块未正确安装，请运行: python register_all.py")

    class C2f_DCN_GAM(nn.Module):
        """占位符"""
        def __init__(self, *args, **kwargs):
            raise ImportError("模块未正确安装，请运行: python register_all.py")
'''
        content += import_code

        # 添加到 __all__ 列表
        if '__all__ = (' in content:
            all_content = content[content.find('__all__ = ('):content.find(')', content.find('__all__ = (')) + 1]
            if '"GAM"' not in all_content:
                content = content.replace(
                    '"TorchVision",',
                    '"TorchVision",\n    "C2f_DCN",\n    "SE",\n    "C2f_SE",\n    "C2f_DCN_SE",\n    "GAM",\n    "C2f_GAM",\n    "GAM_Concat_C2f",\n    "C2f_DCN_GAM",'
                )

        with open(block_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"已修改: {block_file}")

    # 修改 __init__.py - 添加导出
    init_file = ultralytics_path / 'nn' / 'modules' / '__init__.py'
    backup_file(init_file)

    with open(init_file, 'r', encoding='utf-8') as f:
        content = f.read()

    if 'C2f_DCN_GAM' not in content:
        # 添加导入
        if 'from .block import (' in content:
            content = content.replace(
                'from .block import (',
                'from .block import (\n    C2f_DCN,\n    SE,\n    C2f_SE,\n    C2f_DCN_SE,\n    GAM,\n    C2f_GAM,\n    GAM_Concat_C2f,\n    C2f_DCN_GAM,'
            )

        # 添加到 __all__
        if '"TorchVision",' in content and '"GAM"' not in content:
            content = content.replace(
                '"TorchVision",',
                '"TorchVision",\n    "C2f_DCN",\n    "SE",\n    "C2f_SE",\n    "C2f_DCN_SE",\n    "GAM",\n    "C2f_GAM",\n    "GAM_Concat_C2f",\n    "C2f_DCN_GAM",'
            )

        with open(init_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"已修改: {init_file}")

    # 修改 tasks.py - 添加模块解析支持
    tasks_file = ultralytics_path / 'nn' / 'tasks.py'
    backup_file(tasks_file)

    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()

    if 'C2f_DCN_GAM' not in content:
        # 添加导入
        if 'C2f,' in content:
            content = content.replace(
                'C2f,',
                'C2f,\n    C2f_DCN,\n    SE,\n    C2f_SE,\n    C2f_DCN_SE,\n    GAM,\n    C2f_GAM,\n    GAM_Concat_C2f,\n    C2f_DCN_GAM,'
            )

        # 添加到 base_modules
        if 'C2f,' in content:
            lines = content.split('\n')
            in_base_modules = False
            new_lines = []
            added = False
            for line in lines:
                new_lines.append(line)
                if 'base_modules = frozenset(' in line:
                    in_base_modules = True
                if in_base_modules and 'SE,' in line and 'GAM,' not in line and not added:
                    indent = len(line) - len(line.lstrip())
                    new_lines.append(' ' * indent + 'GAM,')
                    new_lines.append(' ' * indent + 'C2f_GAM,')
                    new_lines.append(' ' * indent + 'GAM_Concat_C2f,')
                    new_lines.append(' ' * indent + 'C2f_DCN_GAM,')
                    added = True
                if in_base_modules and '}' in line:
                    in_base_modules = False
            content = '\n'.join(new_lines)

        # 添加到 repeat_modules
        if 'C2f,' in content:
            lines = content.split('\n')
            in_repeat_modules = False
            new_lines = []
            added = False
            for line in lines:
                new_lines.append(line)
                if 'repeat_modules = frozenset(' in line:
                    in_repeat_modules = True
                if in_repeat_modules and 'C2f,' in line and 'C2f_DCN_GAM' not in line and not added:
                    indent = len(line) - len(line.lstrip())
                    new_lines.append(' ' * indent + 'C2f_DCN,')
                    new_lines.append(' ' * indent + 'C2f_SE,')
                    new_lines.append(' ' * indent + 'C2f_DCN_SE,')
                    new_lines.append(' ' * indent + 'C2f_GAM,')
                    new_lines.append(' ' * indent + 'GAM_Concat_C2f,')
                    new_lines.append(' ' * indent + 'C2f_DCN_GAM,')
                    added = True
                if in_repeat_modules and '}' in line:
                    in_repeat_modules = False
            content = '\n'.join(new_lines)

        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"已修改: {tasks_file}")

    print("\n" + "=" * 60)
    print("所有自定义模块注册完成！")
    print("=" * 60)
    print("\n已注册的模块:")
    print("  DCNv2 相关:")
    print("    - C2f_DCN: DCNv2 可变形卷积的 C2f 模块")
    print("  SE 注意力:")
    print("    - SE: 独立的 SE 注意力模块")
    print("    - C2f_SE: 带 SE 的 C2f 模块")
    print("    - C2f_DCN_SE: DCNv2 + SE 组合模块")
    print("  GAM 注意力:")
    print("    - GAM: 独立的 GAM 注意力模块")
    print("    - C2f_GAM: 带 GAM 的 C2f 模块")
    print("    - GAM_Concat_C2f: Concat → GAM → C2f")
    print("    - C2f_DCN_GAM: DCNv2 + GAM 组合模块")

    print("\n" + "=" * 60)
    print("使用方法:")
    print("=" * 60)
    print("\n1. DCNv2 + SE (推荐用于轻量级/平衡场景)")
    print("   python train_dcn_se.py --data dataset.yaml --model configs/yolov8_dcn_se.yaml")
    print("\n2. DCNv2 + GAM (推荐用于高精度场景)")
    print("   python train_dcn_gam.py --data dataset.yaml --model configs/yolov8_dcn_gam.yaml")

    print("\n" + "=" * 60)
    print("说明:")
    print("=" * 60)
    print("- 注册了所有模块，可以灵活使用任意配置")
    print("- 不会使用的模块不会增加参数或计算量")
    print("- 一个脚本搞定所有，无需多次注册")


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

    # 删除自定义模块目录
    module_dest = ultralytics_path / 'nn' / 'modules' / 'dcnv2'
    if module_dest.exists():
        shutil.rmtree(module_dest)
        print(f"已删除: {module_dest}")

    print("\n已恢复原始文件")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--restore':
        restore_original()
    else:
        register_all_modules()
