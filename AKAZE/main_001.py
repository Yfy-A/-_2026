import cv2
import numpy as np
import tifffile as tiff
from pathlib import Path
from core_001 import RigorousImageStitcher 


def read_tiff_image(image_path):
    # tifffile 读取形状通常是 (Bands, H, W) 或 (H, W, Bands)
    # moveaxis 将波段从第一个维度移到最后一个维度（适应于遥感图特征）
    image = np.moveaxis(tiff.imread(image_path), 0, -1)
    # OpenCV 默认使用 BGR 处理
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

def write_tiff_image(image_path, image):
    # 保存前转回 RGB
    output = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tiff.imwrite(image_path, output, photometric="rgb")

def main():
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    output_dir = project_root / "results" / "aka"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 业务配置
    img_path1 = data_dir / "GF2_PMS1_E116_2_N40_RGB.tif"
    img_path2 = data_dir / "GF2_PMS2_E116_2_N40_RGB.tif"
    output_path = output_dir / "stitched_result_001.tif"
    
    print("[INFO] 正在读取遥感影像...")
    img1 = read_tiff_image(img_path1)
    img2 = read_tiff_image(img_path2)

    print("[INFO] 实例化融合引擎 (AKAZE + MAGSAC++ + Exposure Compensation + Multiband Blending)...")
    stitcher = RigorousImageStitcher(blend_levels=6)
    
    print("[INFO] 正在执行特征匹配与多频段融合，请稍候...")
    stitched_result = stitcher.process(img1, img2)
    print("[INFO] 拼接完成！")
    
    # 2. 结果保存
    write_tiff_image(output_path, stitched_result)
    print(f"[SUCCESS] 融合图像已保存至: {output_path}")

if __name__ == "__main__":
    main()