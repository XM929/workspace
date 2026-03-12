import requests
import json
import base64
import numpy as np
from PIL import Image
import io

print("=" * 60)
print("API 测试脚本")
print("=" * 60)

# 1. 测试健康检查接口
print("\n[1/3] 测试健康检查接口...")
try:
    response = requests.get("http://localhost:42266/health")
    print(f"✅ Health check passed: {response.json()}")
except Exception as e:
    print(f"❌ Health check failed: {e}")
    print("请确认后端服务是否正常运行")
    exit(1)

# 2. 创建测试 JSON 文件
print("\n[2/3] 创建测试数据...")
img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
buffered = io.BytesIO()
Image.fromarray(img).save(buffered, format="JPEG")
img_base64 = base64.b64encode(buffered.getvalue()).decode()

test_data = {
    "imgType": "test",
    "projectCode": "TEST001",
    "imgTime": "2024-01-01 00:00:00",
    "isFirstIssue": 0,
    "imgList": [
        {
            "id": "test_img_001",
            "lnglat": [116.4074, 39.9042],
            "tempId": "T001",
            "value": img_base64
        }
    ]
}

with open("test_request.json", "w") as f:
    json.dump(test_data, f, indent=2)
print("✅ 测试数据已保存到 test_request.json")

# 3. 发送 POST 请求
print("\n[3/3] 发送检测请求...")
try:
    with open("test_request.json", "rb") as f:
        files = {"file": ("test_request.json", f, "application/json")}
        response = requests.post("http://localhost:42266/detect", files=files)
        
        print(f"\n📊 响应状态码：{response.status_code}")
        print(f"📄 响应内容：{json.dumps(response.json(), indent=2, ensure_ascii=False)}")
        
        if response.status_code == 200:
            print("\n✅ 检测成功！")
        else:
            print(f"\n⚠️  检测返回异常，请查看后端日志")
            
except Exception as e:
    print(f"\n❌ 请求失败：{e}")
    print("可能原因:")
    print("  1. 后端服务未启动")
    print("  2. 模型加载失败")
    print("  3. 端口被占用")
finally:
    # 清理临时文件
    import os
    if os.path.exists("test_request.json"):
        os.remove("test_request.json")
        print("\n🧹 已清理临时文件")

print("\n" + "=" * 60)
