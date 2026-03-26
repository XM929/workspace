#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
推理结果JSON转GeoJSON工具

将YOLOv8推理输出的JSON文件转换为GeoJSON矢量格式，
可在QGIS、ArcGIS等GIS软件中直接显示。

使用方法:
    python result_to_geojson.py --input result.json --output result.geojson
    python result_to_geojson.py --input result.json --output result.geojson --style
    python result_to_geojson.py --input result.json --output result.geojson --polygon --size 100 --gsd 0.5
"""

import argparse
import json
import math
import os
from datetime import datetime
from pathlib import Path


# 类别名称映射
CLASS_NAMES = {
    "1": "无检测",
    "2,1": "基础进行中",
    "2,2": "基础已完成",
    "3,1": "立塔进行中",
    "3,2": "立塔已完成",
    "4": "架线"
}

# 类别颜色映射 (十六进制颜色)
CLASS_COLORS = {
    "1": "#808080",    # 灰色
    "2,1": "#00FF00",  # 绿色
    "2,2": "#FFFF00",  # 黄色
    "3,1": "#0000FF",  # 蓝色
    "3,2": "#FF00FF",  # 紫色
    "4": "#FFA500"     # 橙色
}


def meters_to_degrees(meters, latitude):
    """
    将米转换为经纬度度数

    Args:
        meters: 距离（米）
        latitude: 纬度（用于计算经度偏移）

    Returns:
        (纬度偏移, 经度偏移) 度数
    """
    earth_radius = 6371393.0  # 地球半径（米）
    delta_lat = meters / earth_radius * (180.0 / math.pi)
    delta_lon = meters / (earth_radius * math.cos(math.radians(latitude))) * (180.0 / math.pi)
    return delta_lat, delta_lon


def create_point_geometry(lng, lat):
    """创建点几何"""
    return {
        "type": "Point",
        "coordinates": [lng, lat]
    }


def create_polygon_geometry(lng, lat, size_pixels, gsd):
    """
    创建以(lng, lat)为中心的正方形面几何

    Args:
        lng: 中心经度
        lat: 中心纬度
        size_pixels: 正方形边长（像素）
        gsd: 地面采样距离（米/像素）

    Returns:
        Polygon几何字典
    """
    # 计算实际地理尺寸（米）
    size_meters = size_pixels * gsd
    half_size = size_meters / 2

    # 将米转换为度
    delta_lat, delta_lon = meters_to_degrees(half_size, lat)

    # 计算四个角点坐标（闭合多边形）
    coords = [
        [lng - delta_lon, lat - delta_lat],  # 左下
        [lng + delta_lon, lat - delta_lat],  # 右下
        [lng + delta_lon, lat + delta_lat],  # 右上
        [lng - delta_lon, lat + delta_lat],  # 左上
        [lng - delta_lon, lat - delta_lat],  # 闭合
    ]

    return {
        "type": "Polygon",
        "coordinates": [coords]
    }


def result_to_geojson(input_json, output_geojson, add_style=True, use_polygon=False, polygon_size=100, gsd=0.5):
    """
    将推理结果JSON转换为GeoJSON格式

    Args:
        input_json: 输入的推理结果JSON文件路径
        output_geojson: 输出的GeoJSON文件路径
        add_style: 是否添加QGIS样式属性
        use_polygon: 是否生成面矢量（False则生成点矢量）
        polygon_size: 面矢量边长（像素）
        gsd: 地面采样距离（米/像素）
    """
    # 读取输入JSON
    with open(input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    img_list = data.get('imgList', [])
    project_code = data.get('projectCode', 'unknown')
    img_time = data.get('imgTime', '')

    print(f"[INFO] 输入文件: {input_json}")
    print(f"[INFO] 项目: {project_code}, 时间: {img_time}")
    print(f"[INFO] 总点位数: {len(img_list)}")

    if use_polygon:
        actual_size = polygon_size * gsd
        print(f"[INFO] 矢量类型: 面(Polygon), 边长: {polygon_size}像素, GSD: {gsd}米/像素")
        print(f"[INFO] 实际地理尺寸: {actual_size}米 x {actual_size}米")
    else:
        print(f"[INFO] 矢量类型: 点(Point)")

    # 构建GeoJSON结构
    features = []
    class_counts = {}

    for item in img_list:
        point_id = item.get('id', 'unknown')
        lnglat = item.get('lnglat', [0, 0])
        class_value = item.get('value', '1')
        temp_id = item.get('tempId', '')

        # 统计
        class_counts[class_value] = class_counts.get(class_value, 0) + 1

        # 获取类别名称和颜色
        class_name = CLASS_NAMES.get(class_value, class_value)
        color = CLASS_COLORS.get(class_value, "#FFFFFF")

        # 创建几何（点或面）
        if use_polygon:
            geometry = create_polygon_geometry(lnglat[0], lnglat[1], polygon_size, gsd)
        else:
            geometry = create_point_geometry(lnglat[0], lnglat[1])

        # 构建Feature
        feature = {
            "type": "Feature",
            "properties": {
                "id": point_id,
                "class": class_value,
                "className": class_name,
                "tempId": temp_id,
                "projectCode": project_code,
                "imgTime": img_time,
                "lng": lnglat[0],
                "lat": lnglat[1]
            },
            "geometry": geometry
        }

        # 添加QGIS样式属性
        if add_style:
            feature["properties"]["color"] = color
            if not use_polygon:
                feature["properties"]["marker-size"] = "medium"
                feature["properties"]["marker-symbol"] = "tower"

        features.append(feature)

    # 构建完整的GeoJSON
    geojson = {
        "type": "FeatureCollection",
        "name": project_code,
        "crs": {
            "type": "name",
            "properties": {
                "name": "urn:ogc:def:crs:OGC:1.3:CRS84"
            }
        },
        "features": features
    }

    # 保存GeoJSON
    output_path = Path(output_geojson)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(geojson, f, ensure_ascii=False, indent=2)

    print(f"\n[统计] 各类别数量:")
    for cls, count in sorted(class_counts.items()):
        name = CLASS_NAMES.get(cls, cls)
        print(f"  {cls} ({name}): {count}")

    print(f"\n[DONE] GeoJSON已保存: {output_path}")
    print(f"[INFO] 可在QGIS中直接打开查看")

    return geojson


def create_qml_style(geojson_path, use_polygon=False):
    """
    创建QGIS样式文件(.qml)，用于在QGIS中显示不同颜色

    Args:
        geojson_path: GeoJSON文件路径
        use_polygon: 是否为面矢量
    """
    if use_polygon:
        # 面矢量样式
        qml_content = '''<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28">
  <renderer-v2 attr="class" symbollevels="0" type="categorizedSymbol">
    <categories>
      <category render="true" symbol="0" label="无检测" value="1"/>
      <category render="true" symbol="1" label="基础进行中" value="2,1"/>
      <category render="true" symbol="2" label="基础已完成" value="2,2"/>
      <category render="true" symbol="3" label="立塔进行中" value="3,1"/>
      <category render="true" symbol="4" label="立塔已完成" value="3,2"/>
      <category render="true" symbol="5" label="架线" value="4"/>
    </categories>
    <symbols>
      <symbol alpha="0.6" clip_to_extent="1" type="fill" name="0">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="128,128,128,255"/>
          <prop k="style" v="solid"/>
        </layer>
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="0,0,0,255"/>
          <prop k="width" v="0.5"/>
        </layer>
      </symbol>
      <symbol alpha="0.6" clip_to_extent="1" type="fill" name="1">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="0,255,0,255"/>
          <prop k="style" v="solid"/>
        </layer>
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="0,100,0,255"/>
          <prop k="width" v="0.5"/>
        </layer>
      </symbol>
      <symbol alpha="0.6" clip_to_extent="1" type="fill" name="2">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="255,255,0,255"/>
          <prop k="style" v="solid"/>
        </layer>
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="128,128,0,255"/>
          <prop k="width" v="0.5"/>
        </layer>
      </symbol>
      <symbol alpha="0.6" clip_to_extent="1" type="fill" name="3">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="0,0,255,255"/>
          <prop k="style" v="solid"/>
        </layer>
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="0,0,128,255"/>
          <prop k="width" v="0.5"/>
        </layer>
      </symbol>
      <symbol alpha="0.6" clip_to_extent="1" type="fill" name="4">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="255,0,255,255"/>
          <prop k="style" v="solid"/>
        </layer>
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="128,0,128,255"/>
          <prop k="width" v="0.5"/>
        </layer>
      </symbol>
      <symbol alpha="0.6" clip_to_extent="1" type="fill" name="5">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="255,165,0,255"/>
          <prop k="style" v="solid"/>
        </layer>
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="128,82,0,255"/>
          <prop k="width" v="0.5"/>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>'''
    else:
        # 点矢量样式
        qml_content = '''<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28">
  <renderer-v2 attr="class" symbollevels="0" type="categorizedSymbol">
    <categories>
      <category render="true" symbol="0" label="无检测" value="1"/>
      <category render="true" symbol="1" label="基础进行中" value="2,1"/>
      <category render="true" symbol="2" label="基础已完成" value="2,2"/>
      <category render="true" symbol="3" label="立塔进行中" value="3,1"/>
      <category render="true" symbol="4" label="立塔已完成" value="3,2"/>
      <category render="true" symbol="5" label="架线" value="4"/>
    </categories>
    <symbols>
      <symbol alpha="1" clip_to_extent="1" type="marker" name="0">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="128,128,128,255"/>
          <prop k="size" v="6"/>
          <prop k="shape" v="circle"/>
        </layer>
      </symbol>
      <symbol alpha="1" clip_to_extent="1" type="marker" name="1">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="0,255,0,255"/>
          <prop k="size" v="6"/>
          <prop k="shape" v="circle"/>
        </layer>
      </symbol>
      <symbol alpha="1" clip_to_extent="1" type="marker" name="2">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="255,255,0,255"/>
          <prop k="size" v="6"/>
          <prop k="shape" v="circle"/>
        </layer>
      </symbol>
      <symbol alpha="1" clip_to_extent="1" type="marker" name="3">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="0,0,255,255"/>
          <prop k="size" v="6"/>
          <prop k="shape" v="circle"/>
        </layer>
      </symbol>
      <symbol alpha="1" clip_to_extent="1" type="marker" name="4">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="255,0,255,255"/>
          <prop k="size" v="6"/>
          <prop k="shape" v="circle"/>
        </layer>
      </symbol>
      <symbol alpha="1" clip_to_extent="1" type="marker" name="5">
        <layer pass="0" locked="0" enabled="1">
          <prop k="color" v="255,165,0,255"/>
          <prop k="size" v="6"/>
          <prop k="shape" v="circle"/>
        </layer>
      </symbol>
    </symbols>
  </renderer-v2>
</qgis>'''

    qml_path = Path(geojson_path).with_suffix('.qml')
    with open(qml_path, 'w', encoding='utf-8') as f:
        f.write(qml_content)

    print(f"[INFO] QGIS样式文件已保存: {qml_path}")


def main():
    parser = argparse.ArgumentParser(
        description='推理结果JSON转GeoJSON工具',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 基本转换（点矢量）
  python result_to_geojson.py --input result.json --output result.geojson

  # 生成面矢量（100像素边长，GSD=0.5米/像素）
  python result_to_geojson.py --input result.json --output result.geojson --polygon --size 100 --gsd 0.5

  # 同时生成QGIS样式文件
  python result_to_geojson.py --input result.json --output result.geojson --polygon --style
        '''
    )

    parser.add_argument('--input', '-i', required=True, help='输入的推理结果JSON文件')
    parser.add_argument('--output', '-o', required=True, help='输出的GeoJSON文件')
    parser.add_argument('--style', '-s', action='store_true', help='生成QGIS样式文件(.qml)')
    parser.add_argument('--polygon', '-p', action='store_true', help='生成面矢量(Polygon)，默认生成点矢量(Point)')
    parser.add_argument('--size', type=float, default=100, help='面矢量边长（像素），默认100')
    parser.add_argument('--gsd', type=float, default=0.5, help='地面采样距离（米/像素），默认0.5')

    args = parser.parse_args()

    # 检查输入文件
    if not os.path.exists(args.input):
        print(f"[ERROR] 输入文件不存在: {args.input}")
        return 1

    # 转换
    result_to_geojson(
        args.input,
        args.output,
        add_style=True,
        use_polygon=args.polygon,
        polygon_size=args.size,
        gsd=args.gsd
    )

    # 生成样式文件
    if args.style:
        create_qml_style(args.output, use_polygon=args.polygon)

    return 0


if __name__ == '__main__':
    exit(main())