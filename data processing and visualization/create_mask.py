# create_mask.py

import geopandas as gpd
import rasterio
from rasterio import features
from rasterio.transform import from_bounds
import numpy as np
import matplotlib.pyplot as plt  # <-- 新增导入

# --- 配置部分 ---
# 您的高原边界 shapefile 文件路径
SHP_FILE_PATH = 'TPBoundary_HF/TPBoundary_HF.shp'

# 您数据网格的参数
LAT_MIN, LAT_MAX = 25.7455, 41.2
LON_MIN, LON_MAX = 72.04, 105.6455
HEIGHT, WIDTH = 464, 1008

# 输出的掩膜数据文件名
OUTPUT_MASK_FILE = 'tp_mask.npy'

# --- 新增：输出的可视化图片文件名 ---
OUTPUT_IMAGE_FILE = 'tp_mask_visualization.png'


# --- 新增：可视化并保存掩膜的函数 ---
def visualize_and_save_mask(mask_array, output_path):
    """
    使用 Matplotlib 将布尔掩膜数组可视化，并保存为图片。
    """
    print(f"Generating visualization for the mask...")
    
    # 计算合适的图像尺寸以匹配数据的宽高比
    aspect_ratio = mask_array.shape[1] / mask_array.shape[0] # 宽度 / 高度
    fig_height = 6
    fig_width = fig_height * aspect_ratio
    
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    # 使用 imshow 绘制掩膜数组。True/1 会显示为一种颜色，False/0 为另一种。
    im = ax.imshow(mask_array, cmap='viridis') # 'gray' 或 'viridis' 是不错的选择
    
    # 添加标题和坐标轴标签
    ax.set_title('Generated Mask for Tibetan Plateau')
    ax.set_xlabel('Pixel Column (Width)')
    ax.set_ylabel('Pixel Row (Height)')
    
    # 添加颜色条 (显示 0 和 1)
    fig.colorbar(im, ax=ax, ticks=[0, 1], label='Mask Value (0: Outside, 1: Inside)')
    
    # 保存图像
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig) # 关闭图像以释放内存
    print(f"Visualization saved to: {output_path}")


def create_mask_from_shp():
    """
    根据 shapefile 和目标栅格的参数，创建一个布尔掩膜。
    """
    print(f"Loading shapefile from: {SHP_FILE_PATH}")
    try:
        gdf = gpd.read_file(SHP_FILE_PATH)
        if gdf.crs.to_epsg() != 4326:
            print(f"Reprojecting shapefile from {gdf.crs} to EPSG:4326...")
            gdf = gdf.to_crs(epsg=4326)
        
        geometries = gdf.geometry.tolist()
        
        transform = from_bounds(west=LON_MIN, south=LAT_MIN, east=LON_MAX, north=LAT_MAX,
                                width=WIDTH, height=HEIGHT)
        
        print("Rasterizing shapefile to create mask...")
        mask_array = features.rasterize(
            shapes=geometries,
            out_shape=(HEIGHT, WIDTH),
            transform=transform,
            fill=0,
            all_touched=True,
            default_value=1
        )
        
        mask_bool = mask_array.astype(bool)
        
        # 保存为 .npy 数据文件
        np.save(OUTPUT_MASK_FILE, mask_bool)
        
        print(f"\nMask data created successfully!")
        print(f"Shape: {mask_bool.shape}")
        print(f"Grid cells inside TP: {mask_bool.sum()}")
        print(f"Mask data saved to: {OUTPUT_MASK_FILE}")

        # --- 新增：调用可视化函数 ---
        visualize_and_save_mask(mask_array, OUTPUT_IMAGE_FILE)

    except Exception as e:
        print(f"\nAn error occurred: {e}")

if __name__ == '__main__':
    create_mask_from_shp()