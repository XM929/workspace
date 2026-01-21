from ultralytics import YOLO
import os
import cv2

def main():
    # 加载训练好的模型
    model_path = 'results/local_gpu_experiment/weights/best.pt'
    
    if not os.path.exists(model_path):
        print(f"错误: 找不到模型文件 {model_path}")
        return
    
    model = YOLO(model_path)
    
    # 输入和输出路径
    input_folder = 'fzcj_data'
    output_folder = 'fzcj_data_result'
    
    # 创建输出文件夹
    os.makedirs(output_folder, exist_ok=True)
    
    # 设置设备
    device = 'cpu'  # 或者 '0' 如果有GPU支持
    
    print(f"正在使用设备 {device} 对 {input_folder} 文件夹中的图片进行检测...")
    print(f"检测结果将保存到 {output_folder} 文件夹中")
    
    # 获取输入文件夹中的所有图片文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
    image_files = []
    
    for file in os.listdir(input_folder):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(file)
    
    if not image_files:
        print(f"在 {input_folder} 中没有找到图片文件")
        return
    
    print(f"找到 {len(image_files)} 张图片")
    
    # 逐个处理图片
    for i, image_file in enumerate(image_files):
        print(f"正在处理 ({i+1}/{len(image_files)}): {image_file}")
        
        input_path = os.path.join(input_folder, image_file)
        
        # 进行预测
        results = model.predict(
            source=input_path,
            device=device,
            save=True,  # 保存结果
            project=output_folder,  # 输出项目目录
            name='predictions',  # 输出子目录名
            exist_ok=True  # 允许覆盖现有结果
        )
    
    print(f"检测完成，结果已保存到 {output_folder}/predictions 文件夹中")
    print("注意：YOLO预测结果默认保存在runs/predict目录中，但可通过project和name参数自定义保存位置")

if __name__ == "__main__":
    main()