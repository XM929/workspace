@echo off
wsl -d Ubuntu-20.04 -- docker run --shm-size=8g --rm -v /mnt/d/FT_YOLOV8_file/workspace:/workspace yolov8:v8.25.0 python /workspace/train.py
pause
