import cv2
import numpy as np
import sys
import tifffile as tiff
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from SIFT.core import RigorousImageStitcher 


def read_tiff_image(image_path):
    image = np.moveaxis(tiff.imread(image_path), 0, -1)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def write_tiff_image(image_path, image):
    output = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tiff.imwrite(image_path, output, photometric="rgb")

def main():
    project_root = PROJECT_ROOT
    data_dir = project_root / "data"
    output_dir = project_root / "results" / "sift"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 业务配置
    img_path1 = data_dir / "GF2_PMS1_E116_2_N40_RGB.tif"
    img_path2 = data_dir / "GF2_PMS2_E116_2_N40_RGB.tif"
    output_path = output_dir / "stitched_result.tif"
    
    print("[INFO] 正在读取遥感影像...")
    img1 = read_tiff_image(img_path1)
    img2 = read_tiff_image(img_path2)

    print("[INFO] 实例化融合引擎 (SIFT + MAGSAC++ + Exposure Compensation + Multiband Blending)...")
    stitcher = RigorousImageStitcher(blend_levels=6)
    
    print("[INFO] 正在执行特征匹配与多频段融合，请稍候...")
    stitched_result = stitcher.process(img1, img2)
    print("[INFO] 拼接完成！")
    
    # 2. 结果保存
    write_tiff_image(output_path, stitched_result)
    print(f"[SUCCESS] 融合图像已保存至: {output_path}")

if __name__ == "__main__":
    main()