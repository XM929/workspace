"""
GeoTIFF Point Slicer for YOLOv8 Inference

This tool extracts image slices centered on engineering points from GeoJSON files
and generates JSON input for the YOLOv8 inference API.

Usage:
    python geo_point_slicer.py --tiff <path_to_tiff> --geojson <path_to_geojson> --output <output_json>
"""

import argparse
import base64
import json
import os
from datetime import datetime
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import numpy as np
import rasterio
from PIL import Image


class GeoPointSlicer:
    """
    Extract image slices centered on GeoJSON point features from GeoTIFF images.

    Attributes:
        slice_size (int): Size of the square slice in pixels (default 640).
        image_format (str): Output image format for base64 encoding (default 'JPEG').
    """

    def __init__(self, slice_size: int = 640, image_format: str = 'JPEG'):
        """
        Initialize the GeoPointSlicer.

        Args:
            slice_size: Size of square slices in pixels.
            image_format: Image format for encoding ('JPEG' or 'PNG').
        """
        self.slice_size = slice_size
        self.image_format = image_format

    def load_geojson_points(self, geojson_path: str) -> List[Dict]:
        """
        Load point features from a GeoJSON file.

        Args:
            geojson_path: Path to the GeoJSON file.

        Returns:
            List of dictionaries with point info: [{'name': str, 'lng': float, 'lat': float}, ...]
        """
        with open(geojson_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        points = []
        for feature in data.get('features', []):
            if feature.get('geometry', {}).get('type') != 'Point':
                continue

            coords = feature['geometry']['coordinates']
            properties = feature.get('properties', {})
            name = properties.get('Name', f"point_{len(points)}")

            # coords format: [lng, lat, altitude] or [lng, lat]
            lng = coords[0]
            lat = coords[1]

            points.append({
                'name': name,
                'lng': lng,
                'lat': lat
            })

        return points

    def geo_to_pixel(self, lng: float, lat: float, transform) -> Tuple[int, int]:
        """
        Convert geographic coordinates (lng, lat) to pixel coordinates (row, col).

        Args:
            lng: Longitude.
            lat: Latitude.
            transform: Rasterio affine transform.

        Returns:
            Tuple of (row, col) pixel coordinates.
        """
        # Apply inverse transform: (col, row) = ~transform * (lng, lat)
        col, row = ~transform * (lng, lat)
        return int(row), int(col)

    def pixel_to_geo(self, row: int, col: int, transform) -> Tuple[float, float]:
        """
        Convert pixel coordinates (row, col) to geographic coordinates (lng, lat).

        Args:
            row: Pixel row.
            col: Pixel column.
            transform: Rasterio affine transform.

        Returns:
            Tuple of (lng, lat) geographic coordinates.
        """
        lng, lat = transform * (col, row)
        return lng, lat

    def extract_slice_at_point(
        self,
        src: rasterio.DatasetReader,
        point: Dict,
        img_height: int,
        img_width: int
    ) -> Optional[Tuple[np.ndarray, Tuple[float, float]]]:
        """
        Extract an image slice centered on a geographic point.

        Handles boundary conditions by adjusting slice position if the point
        is too close to the image edge.

        Args:
            src: Open rasterio dataset.
            point: Point dictionary with 'name', 'lng', 'lat'.
            img_height: Total image height in pixels.
            img_width: Total image width in pixels.

        Returns:
            Tuple of (image_array, actual_center_lnglat) or None if extraction fails.
        """
        # Convert geo coords to pixel coords
        row, col = self.geo_to_pixel(point['lng'], point['lat'], src.transform)

        # Calculate slice boundaries
        half_size = self.slice_size // 2
        row_start = row - half_size
        row_end = row + half_size
        col_start = col - half_size
        col_end = col + half_size

        # Adjust boundaries if they exceed image limits
        if row_start < 0:
            row_end -= row_start  # Shift end up
            row_start = 0
        if row_end > img_height:
            row_start -= (row_end - img_height)
            row_end = img_height
        if col_start < 0:
            col_end -= col_start
            col_start = 0
        if col_end > img_width:
            col_start -= (col_end - img_width)
            col_end = img_width

        # Final boundary check
        if row_start < 0 or col_start < 0 or row_end > img_height or col_end > img_width:
            print(f"Warning: Point '{point['name']}' is outside image bounds, skipping.")
            return None

        # Check if slice is large enough
        actual_height = row_end - row_start
        actual_width = col_end - col_start
        if actual_height < self.slice_size or actual_width < self.slice_size:
            print(f"Warning: Point '{point['name']}' too close to edge, slice will be smaller.")

        # Read the slice (all bands)
        window = rasterio.windows.Window(col_start, row_start, actual_width, actual_height)
        slice_data = src.read(window=window)

        # Handle different band counts
        if slice_data.shape[0] == 1:
            # Single band - convert to RGB
            slice_rgb = np.stack([slice_data[0]] * 3, axis=-1)
        elif slice_data.shape[0] == 3:
            # RGB - transpose to HWC
            slice_rgb = np.transpose(slice_data, (1, 2, 0))
        elif slice_data.shape[0] == 4:
            # RGBA - drop alpha channel
            slice_rgb = np.transpose(slice_data[:3], (1, 2, 0))
        else:
            print(f"Warning: Unexpected band count {slice_data.shape[0]} for point '{point['name']}'")
            return None

        # Pad if necessary
        if slice_rgb.shape[0] < self.slice_size or slice_rgb.shape[1] < self.slice_size:
            padded = np.zeros((self.slice_size, self.slice_size, 3), dtype=slice_rgb.dtype)
            padded[:slice_rgb.shape[0], :slice_rgb.shape[1]] = slice_rgb
            slice_rgb = padded

        # Calculate actual center coordinates
        actual_row_center = (row_start + row_end) / 2
        actual_col_center = (col_start + col_end) / 2
        center_lng, center_lat = self.pixel_to_geo(actual_row_center, actual_col_center, src.transform)

        return slice_rgb, (center_lng, center_lat)

    def slice_to_base64(self, slice_array: np.ndarray) -> str:
        """
        Convert a numpy image array to base64 encoded string.

        Args:
            slice_array: Numpy array of shape (H, W, C).

        Returns:
            Base64 encoded image string.
        """
        # Ensure correct data type
        if slice_array.dtype != np.uint8:
            # Normalize to 0-255 range
            slice_array = ((slice_array - slice_array.min()) / (slice_array.max() - slice_array.min() + 1e-8) * 255).astype(np.uint8)

        # Convert to PIL Image
        img = Image.fromarray(slice_array.astype(np.uint8))

        # Encode to base64
        buffer = BytesIO()
        img.save(buffer, format=self.image_format)
        b64_string = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return b64_string

    def process(
        self,
        tiff_path: str,
        geojson_path: str,
        project_code: str = None,
        img_time: str = None,
        is_first_issue: int = 0
    ) -> Dict:
        """
        Process a GeoTIFF file and extract slices at all GeoJSON points.

        Args:
            tiff_path: Path to the GeoTIFF file.
            geojson_path: Path to the GeoJSON file with engineering points.
            project_code: Project identifier (default: extracted from GeoJSON filename).
            img_time: Image timestamp (default: current time).
            is_first_issue: Flag for first issue (0 or 1).

        Returns:
            Dictionary ready for JSON output compatible with the inference API.
        """
        # Load points
        points = self.load_geojson_points(geojson_path)
        print(f"Loaded {len(points)} engineering points from GeoJSON.")

        # Extract project code from GeoJSON filename if not provided
        if project_code is None:
            project_code = os.path.splitext(os.path.basename(geojson_path))[0]

        # Default image time
        if img_time is None:
            img_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Open GeoTIFF
        img_list = []
        with rasterio.open(tiff_path) as src:
            img_height = src.height
            img_width = src.width
            print(f"GeoTIFF dimensions: {img_width} x {img_height} pixels")
            print(f"CRS: {src.crs}")
            print(f"Bounds: {src.bounds}")

            for i, point in enumerate(points):
                result = self.extract_slice_at_point(src, point, img_height, img_width)

                if result is None:
                    continue

                slice_array, center_lnglat = result
                b64_image = self.slice_to_base64(slice_array)

                img_list.append({
                    'id': point['name'],
                    'lnglat': [round(center_lnglat[0], 7), round(center_lnglat[1], 7)],
                    'tempId': f"T{str(i+1).zfill(3)}",
                    'value': b64_image
                })

                if (i + 1) % 10 == 0:
                    print(f"Processed {i+1}/{len(points)} points...")

        # Build output structure
        output = {
            'imgType': 'jpeg' if self.image_format == 'JPEG' else 'png',
            'projectCode': project_code,
            'imgTime': img_time,
            'isFirstIssue': is_first_issue,
            'imgList': img_list
        }

        return output

    def save_json(self, data: Dict, output_path: str):
        """
        Save the output data to a JSON file.

        Args:
            data: Output dictionary.
            output_path: Path for the output JSON file.
        """
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(data['imgList'])} slices to: {output_path}")


def main():
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description='Extract image slices from GeoTIFF at GeoJSON point locations.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python geo_point_slicer.py --tiff image.tif --geojson points.geojson --output slices.json
    python geo_point_slicer.py --tiff image.tif --geojson points.geojson --output slices.json --slice-size 512
        """
    )

    parser.add_argument(
        '--tiff', '-t',
        required=True,
        help='Path to the input GeoTIFF file.'
    )
    parser.add_argument(
        '--geojson', '-g',
        required=True,
        help='Path to the GeoJSON file with engineering points.'
    )
    parser.add_argument(
        '--output', '-o',
        required=True,
        help='Path for the output JSON file.'
    )
    parser.add_argument(
        '--slice-size', '-s',
        type=int,
        default=640,
        help='Size of square slices in pixels (default: 640).'
    )
    parser.add_argument(
        '--project-code', '-p',
        help='Project identifier (default: extracted from GeoJSON filename).'
    )
    parser.add_argument(
        '--img-time',
        help='Image timestamp (default: current time).'
    )
    parser.add_argument(
        '--is-first-issue',
        type=int,
        default=0,
        choices=[0, 1],
        help='First issue flag (default: 0).'
    )
    parser.add_argument(
        '--format', '-f',
        choices=['JPEG', 'PNG'],
        default='JPEG',
        help='Output image format (default: JPEG).'
    )

    args = parser.parse_args()

    # Validate inputs
    if not os.path.exists(args.tiff):
        print(f"Error: GeoTIFF file not found: {args.tiff}")
        return 1

    if not os.path.exists(args.geojson):
        print(f"Error: GeoJSON file not found: {args.geojson}")
        return 1

    # Create slicer and process
    slicer = GeoPointSlicer(slice_size=args.slice_size, image_format=args.format)

    try:
        output_data = slicer.process(
            tiff_path=args.tiff,
            geojson_path=args.geojson,
            project_code=args.project_code,
            img_time=args.img_time,
            is_first_issue=args.is_first_issue
        )
        slicer.save_json(output_data, args.output)
        return 0
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())