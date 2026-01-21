@echo off
wsl -d Ubuntu-20.04 -- docker run --runtime=nvidia --rm -v /mnt/d/FT_YOLOV8_file/workspace:/workspace yolov8:v8.25.0 python /workspace/check_gpu.py
pause
