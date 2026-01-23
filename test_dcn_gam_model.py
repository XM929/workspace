# -*- coding: utf-8 -*-
"""
测试 DCNv2 + GAM 模型加载和推理

用法:
    python test_dcn_gam_model.py
"""

import torch
from ultralytics import YOLO
from pathlib import Path


def test_model_loading():
    """测试模型加载"""
    print("=" * 60)
    print("测试 DCNv2 + GAM 模型")
    print("=" * 60)

    # 测试配置文件
    config_path = Path('configs/yolov8_dcn_gam.yaml')

    if not config_path.exists():
        print(f"\n错误: 找不到配置文件 {config_path}")
        print("请确保配置文件存在")
        return False

    print(f"\n配置文件: {config_path}")

    try:
        # 加载模型
        print("\n加载模型...")
        model = YOLO(str(config_path))
        print("✓ 模型加载成功!")

        # 显示模型信息
        print("\n模型结构:")
        model.info()

        # 测试前向传播
        print("\n测试前向传播...")
        dummy_input = torch.randn(1, 3, 640, 640)

        if torch.cuda.is_available():
            print("使用 GPU 测试...")
            model.model = model.model.cuda()
            dummy_input = dummy_input.cuda()
        else:
            print("使用 CPU 测试...")

        with torch.no_grad():
            output = model.model(dummy_input)

        print(f"✓ 前向传播成功!")
        print(f"  输入形状: {dummy_input.shape}")
        if isinstance(output, (list, tuple)):
            for i, out in enumerate(output):
                if hasattr(out, 'shape'):
                    print(f"  输出 {i} 形状: {out.shape}")
        elif hasattr(output, 'shape'):
            print(f"  输出形状: {output.shape}")

        # 统计参数量
        total_params = sum(p.numel() for p in model.model.parameters())
        trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)

        print(f"\n模型参数量:")
        print(f"  总参数: {total_params:,}")
        print(f"  可训练参数: {trainable_params:,}")
        print(f"  参数量 (M): {total_params / 1e6:.2f}M")

        # 检查关键模块
        print(f"\n检查关键模块:")

        # 检查 DCNv2（通过名称）
        has_dcn = False
        for name, module in model.model.named_modules():
            if 'DCN' in name or 'dcn' in name:
                has_dcn = True
                print(f"  ✓ DCNv2 模块: {name}")
                break

        if not has_dcn:
            print(f"  ✗ 未找到 DCNv2 模块")

        # 检查 GAM（通过模块类型，更准确）
        has_gam = False
        gam_count = 0
        for name, module in model.model.named_modules():
            module_type = type(module).__name__
            if 'GAM' in module_type:
                has_gam = True
                gam_count += 1

        if has_gam:
            print(f"  ✓ GAM 模块: 找到 {gam_count} 个 GAM 相关模块")
            # 显示前几个示例
            shown = 0
            for name, module in model.model.named_modules():
                module_type = type(module).__name__
                if 'GAM' in module_type and shown < 3:
                    print(f"      - {name}: {module_type}")
                    shown += 1
        else:
            print(f"  ✗ 未找到 GAM 模块")

        print("\n" + "=" * 60)
        print("测试通过!")
        print("=" * 60)

        return True

    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_modules():
    """测试各个模块"""
    print("\n" + "=" * 60)
    print("测试各个模块")
    print("=" * 60)

    try:
        from ultralytics.nn.modules.block import GAM, C2f_GAM, GAM_Concat_C2f, C2f_DCN_GAM
        from ultralytics.nn.modules.dcnv2.dcn_v2 import C2f_DCN
        from ultralytics.nn.modules.dcnv2.gam_attention import GAM_Channel, GAM_Spatial
        from ultralytics.nn.modules.dcnv2.dcn_gam import Bottleneck_DCN_GAM

        print("\n✓ 所有模块导入成功!")

        # 测试 GAM_Channel
        print("\n测试 GAM_Channel:")
        x = torch.randn(1, 64, 32, 32)
        gam_ch = GAM_Channel(64, 32)
        out = gam_ch(x)
        print(f"  输入: {x.shape}")
        print(f"  输出: {out.shape}")
        print(f"  ✓ GAM_Channel 测试通过")

        # 测试 GAM
        print("\n测试 GAM:")
        gam = GAM(64)
        out = gam(x)
        print(f"  输入: {x.shape}")
        print(f"  输出: {out.shape}")
        print(f"  ✓ GAM 测试通过")

        # 测试 C2f_GAM
        print("\n测试 C2f_GAM:")
        c2f_gam = C2f_GAM(256, 256, n=3)
        x = torch.randn(1, 256, 32, 32)
        out = c2f_gam(x)
        print(f"  输入: {x.shape}")
        print(f"  输出: {out.shape}")
        print(f"  ✓ C2f_GAM 测试通过")

        # 测试 C2f_DCN
        print("\n测试 C2f_DCN:")
        c2f_dcn = C2f_DCN(1024, 1024, n=3)
        x = torch.randn(1, 1024, 20, 20)
        out = c2f_dcn(x)
        print(f"  输入: {x.shape}")
        print(f"  输出: {out.shape}")
        print(f"  ✓ C2f_DCN 测试通过")

        # 测试 GAM_Concat_C2f
        print("\n测试 GAM_Concat_C2f:")
        gam_concat = GAM_Concat_C2f(1024, 512, n=3)
        x = torch.randn(1, 1024, 20, 20)
        out = gam_concat(x)
        print(f"  输入 (Concat 后): {x.shape}")
        print(f"  输出: {out.shape}")
        print(f"  ✓ GAM_Concat_C2f 测试通过")

        print("\n" + "=" * 60)
        print("所有模块测试通过!")
        print("=" * 60)

        return True

    except Exception as e:
        print(f"\n✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "=" * 60)
    print(" DCNv2 + GAM 模型测试")
    print("=" * 60)

    # 检查环境
    print(f"\nPyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA 版本: {torch.version.cuda}")
        print(f"GPU 设备: {torch.cuda.get_device_name(0)}")

    # 测试模块
    modules_ok = test_modules()

    # 测试模型
    model_ok = test_model_loading()

    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    print(f"模块测试: {'✓ 通过' if modules_ok else '✗ 失败'}")
    print(f"模型测试: {'✓ 通过' if model_ok else '✗ 失败'}")

    if modules_ok and model_ok:
        print("\n✓ 所有测试通过! 可以开始训练了")
        print("\n训练命令:")
        print("  python train_dcn_gam.py --data dataset.yaml")
        print("\n或使用自定义参数:")
        print("  python train_dcn_gam.py --data dataset.yaml --epochs 200 --batch 16")
    else:
        print("\n✗ 测试失败，请检查错误信息")

    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
