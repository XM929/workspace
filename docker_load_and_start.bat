@echo off
REM YOLOv8 Docker 镜像加载和启动脚本

set IMAGE_FILE=D:\FT_YOLOV8_file\file\yolov8.tar.gz
set CONTAINER_NAME=yolov8_workspace
set WORKSPACE_DIR=D:/FT_YOLOV8_file/workspace

echo ======================================
echo YOLOv8 Docker 环境管理
echo ======================================
echo.

REM 检查Docker是否运行
docker info >nul 2>&1
if errorlevel 1 (
    echo 错误: Docker 未运行，请先启动 Docker Desktop
    pause
    exit /b 1
)

REM 菜单
:menu
echo.
echo 请选择操作:
echo 1) 加载镜像（如果还未加载）
echo 2) 启动容器（GPU支持）
echo 3) 进入容器
echo 4) 停止容器
echo 5) 删除容器
echo 6) 查看镜像和容器状态
echo 0) 退出
echo.
set /p choice=请输入选项 [0-6]:

if "%choice%"=="1" goto load_image
if "%choice%"=="2" goto start_container
if "%choice%"=="3" goto enter_container
if "%choice%"=="4" goto stop_container
if "%choice%"=="5" goto remove_container
if "%choice%"=="6" goto show_status
if "%choice%"=="0" goto end
echo 无效选项
goto menu

:load_image
echo.
echo ======================================
echo 加载 Docker 镜像
echo ======================================
echo 镜像文件: %IMAGE_FILE%
echo 文件大小: 约 18GB
echo 预计时间: 5-15 分钟
echo.
echo 开始加载...
docker load -i "%IMAGE_FILE%"
if errorlevel 1 (
    echo.
    echo ❌ 镜像加载失败!
) else (
    echo.
    echo ✅ 镜像加载成功!
    docker images | findstr yolov8
)
pause
goto menu

:start_container
echo.
echo ======================================
echo 启动容器
echo ======================================
echo.

REM 检查容器是否已存在
docker ps -a --format "{{.Names}}" | findstr /c:"%CONTAINER_NAME%" >nul
if not errorlevel 1 (
    echo 容器 %CONTAINER_NAME% 已存在
    set /p confirm=是否删除并重新创建? (y/n):
    if /i "!confirm!"=="y" (
        docker rm -f %CONTAINER_NAME%
    ) else (
        docker start %CONTAINER_NAME%
        echo ✅ 容器已启动
        pause
        goto menu
    )
)

REM 获取镜像名称（假设镜像名是 yolov8 或类似）
for /f %%i in ('docker images -q ^| findstr /v "^$"') do set IMAGE_ID=%%i
if not defined IMAGE_ID (
    echo 错误: 未找到镜像，请先加载镜像
    pause
    goto menu
)

echo 使用镜像 ID: %IMAGE_ID%
docker run -d --name %CONTAINER_NAME% --gpus all --ipc=host -v "%WORKSPACE_DIR%:/workspace" -w /workspace %IMAGE_ID% bash -c "sleep infinity"

if errorlevel 1 (
    echo.
    echo ❌ 容器启动失败!
) else (
    echo.
    echo ✅ 容器启动成功!
    echo 容器名称: %CONTAINER_NAME%
    echo.
    echo 接下来的步骤:
    echo 1. 进入容器: docker exec -it %CONTAINER_NAME% bash
    echo 2. 注册模块: python register_all.py
    echo 3. 测试模型: python train_dcn_gam.py --test
    echo 4. 训练模型: python train_dcn_gam.py --train-gam
)
pause
goto menu

:enter_container
echo.
echo 进入容器...
docker ps --format "{{.Names}}" | findstr /c:"%CONTAINER_NAME%" >nul
if errorlevel 1 (
    echo ❌ 容器 %CONTAINER_NAME% 未运行
    echo 请先启动容器
    pause
    goto menu
)
docker exec -it %CONTAINER_NAME% bash
goto menu

:stop_container
echo.
echo 停止容器...
docker stop %CONTAINER_NAME%
echo ✅ 容器已停止
pause
goto menu

:remove_container
echo.
echo 删除容器...
docker rm -f %CONTAINER_NAME%
echo ✅ 容器已删除
pause
goto menu

:show_status
echo.
echo ======================================
echo 镜像列表
echo ======================================
docker images
echo.
echo ======================================
echo 容器状态
echo ======================================
docker ps -a
pause
goto menu

:end
echo 退出
exit /b 0
