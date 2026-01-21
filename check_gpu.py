#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU环境检查脚本
用于诊断YOLOv8 GPU训练环境配置
"""

import sys
import subprocess

def print_section(title):
    """打印分节标题"""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def check_nvidia_gpu():
    """检查NVIDIA GPU"""
    print_section("1. 检查NVIDIA GPU")
    try:
        result = subprocess.run(['nvidia-smi'],
                              capture_output=True,
                              text=True,
                              timeout=5)
        if result.returncode == 0:
            print("✓ 找到NVIDIA GPU:")
            print(result.stdout)
            return True
        else:
            print("✗ nvidia-smi命令失败")
            return False
    except FileNotFoundError:
        print("✗ 未找到nvidia-smi命令")
        print("  可能原因：")
        print("  - 系统没有NVIDIA GPU")
        print("  - NVIDIA驱动未安装")
        print("  - Docker容器未启用GPU支持")
        return False
    except Exception as e:
        print(f"✗ 检查GPU时出错: {e}")
        return False

def check_pytorch_cuda():
    """检查PyTorch CUDA支持"""
    print_section("2. 检查PyTorch CUDA支持")
    try:
        import torch
        print(f"PyTorch版本: {torch.__version__}")
        print(f"CUDA是否可用: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"✓ CUDA版本: {torch.version.cuda}")
            print(f"✓ cuDNN版本: {torch.backends.cudnn.version()}")
            print(f"✓ GPU数量: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  - GPU {i}: {torch.cuda.get_device_name(i)}")
                props = torch.cuda.get_device_properties(i)
                print(f"    显存: {props.total_memory / 1024**3:.2f} GB")
            return True
        else:
            print("✗ PyTorch无法使用CUDA")
            print("  可能原因：")
            print("  - PyTorch安装的是CPU版本")
            print("  - CUDA版本不匹配")
            print("  - Docker容器未启用GPU支持")
            return False
    except ImportError:
        print("✗ 未安装PyTorch")
        return False
    except Exception as e:
        print(f"✗ 检查PyTorch时出错: {e}")
        return False

def check_ultralytics():
    """检查Ultralytics库"""
    print_section("3. 检查Ultralytics库")
    try:
        import ultralytics
        print(f"✓ Ultralytics版本: {ultralytics.__version__}")

        # 检查YOLO是否可以使用GPU
        from ultralytics import YOLO, checks
        print("✓ Ultralytics库已正确安装")

        # 运行环境检查
        print("\n运行Ultralytics环境检查...")
        checks()
        return True
    except ImportError:
        print("✗ 未安装Ultralytics")
        return False
    except Exception as e:
        print(f"✗ 检查Ultralytics时出错: {e}")
        return False

def check_docker_gpu():
    """检查Docker GPU配置"""
    print_section("4. 检查Docker GPU配置")
    try:
        # 检查是否在Docker容器中
        with open('/proc/1/cgroup', 'r') as f:
            if 'docker' in f.read():
                print("✓ 运行在Docker容器中")

                # 检查NVIDIA Container Toolkit
                result = subprocess.run(['nvidia-smi'],
                                      capture_output=True,
                                      text=True,
                                      timeout=5)
                if result.returncode == 0:
                    print("✓ Docker容器已启用GPU支持")
                    return True
                else:
                    print("✗ Docker容器未启用GPU支持")
                    print("  需要使用 --gpus all 参数启动容器")
                    return False
            else:
                print("- 不在Docker容器中运行")
                return None
    except FileNotFoundError:
        print("- 无法确定是否在Docker中")
        return None
    except Exception as e:
        print(f"检查Docker时出错: {e}")
        return None

def print_recommendations(results):
    """打印配置建议"""
    print_section("配置建议")

    has_gpu = results.get('nvidia_gpu', False)
    has_pytorch_cuda = results.get('pytorch_cuda', False)
    has_ultralytics = results.get('ultralytics', False)
    docker_gpu = results.get('docker_gpu', None)

    if has_gpu and has_pytorch_cuda and has_ultralytics:
        print("✓ 恭喜！您的环境已完全配置好GPU训练")
        print("\n可以修改train.py中的device参数：")
        print("  device='cuda'  # 或 device=0 使用第一个GPU")
        return

    print("\n缺少的配置：\n")

    if not has_gpu:
        print("1. NVIDIA GPU/驱动问题")
        print("   - 确保主机有NVIDIA GPU")
        print("   - 在主机上安装NVIDIA驱动: https://www.nvidia.com/Download/index.aspx")
        print("   - 验证: 在主机运行 nvidia-smi\n")

    if docker_gpu is False:
        print("2. Docker GPU支持问题")
        print("   - 安装NVIDIA Container Toolkit:")
        print("     # Ubuntu/Debian")
        print("     distribution=$(. /etc/os-release;echo $ID$VERSION_ID)")
        print("     curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -")
        print("     curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \\")
        print("       sudo tee /etc/apt/sources.list.d/nvidia-docker.list")
        print("     sudo apt-get update && sudo apt-get install -y nvidia-docker2")
        print("     sudo systemctl restart docker\n")
        print("   - 使用 --gpus all 启动容器:")
        print("     docker run --gpus all -it your_image\n")

    if not has_pytorch_cuda:
        print("3. PyTorch CUDA版本问题")
        print("   - 重新安装PyTorch GPU版本:")
        print("     # 查看CUDA版本")
        print("     nvidia-smi")
        print("     # 根据CUDA版本安装PyTorch (例如CUDA 11.8)")
        print("     pip uninstall torch torchvision")
        print("     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118\n")

    if not has_ultralytics:
        print("4. Ultralytics库问题")
        print("   - 安装Ultralytics:")
        print("     pip install ultralytics\n")

def main():
    """主函数"""
    print("="*60)
    print("  YOLOv8 GPU环境诊断工具")
    print("="*60)

    results = {}
    results['nvidia_gpu'] = check_nvidia_gpu()
    results['pytorch_cuda'] = check_pytorch_cuda()
    results['ultralytics'] = check_ultralytics()
    results['docker_gpu'] = check_docker_gpu()

    print_recommendations(results)

    print("\n" + "="*60)
    print("  检查完成")
    print("="*60)

if __name__ == '__main__':
    main()
