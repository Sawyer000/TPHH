# 1. --- 导入所有需要的库 ---
import matplotlib.pyplot as plt
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os
import geopandas as gpd
import rasterio
import numpy as np


# --- 2. 配置部分 (您需要修改的主要区域) ---

# 定义您想要绘制的所有变量的列表
VARIABLES_TO_PLOT = [
    'cld', 'dtr', 'frs', 'pet', 'pre', 
    'tmn', 'tmp', 'tmx', 'vap', 'wet'
]

# !! 修改这里为您数据所在的文件夹路径 !!
DATA_DIRECTORY = 'ncdata/cru_1901-2023/' 
BASE_NC_FILE = os.path.join(DATA_DIRECTORY, 'cru_m_199205.nc')

# 让所有变量都读取同一个文件。您可以按需修改，让不同变量指向不同文件。
FILE_MAPPING = {var: BASE_NC_FILE for var in VARIABLES_TO_PLOT}

# 定义每个变量的详细信息，用于美化图表（标题、单位、颜色等）
VARIABLE_INFO = {
    'cld': {'name': 'Cloudiness', 'unit': '%', 'cmap': 'Blues'},
    'dtr': {'name': 'Diurnal Temperature Range', 'unit': '°C', 'cmap': 'YlOrRd'},
    'frs': {'name': 'Frost Day Frequency', 'unit': 'days', 'cmap': 'BuPu'},
    'pet': {'name': 'Potential Evapotranspiration', 'unit': 'mm/day', 'cmap': 'Greens'},
    'pre': {'name': 'Precipitation', 'unit': 'mm', 'cmap': 'GnBu'},
    'tmn': {'name': 'Minimum Temperature', 'unit': '°C', 'cmap': 'coolwarm'},
    'tmp': {'name': 'Mean Temperature', 'unit': '°C', 'cmap': 'coolwarm'},
    'tmx': {'name': 'Maximum Temperature', 'unit': '°C', 'cmap': 'coolwarm'},
    'vap': {'name': 'Vapour Pressure', 'unit': 'hPa', 'cmap': 'PuBuGn'},
    'wet': {'name': 'Wet Day Frequency', 'unit': 'days', 'cmap': 'YlGnBu'}
}

# (可选) 定义shapefile和DEM文件的路径
SHP_FILE_PATH = 'TPBoundary_HF/TPBoundary_HF.shp'
DEM_FILE_PATH = '../GEE_MOD09GQ/NASA_DEM_TP.tif'

# 定义输出图片的文件夹
OUTPUT_DIR = 'vis_output/cru/output_maps_199205/'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --- 3. 核心绘图函数 ---

def create_cru_map(variable_name, nc_file_path, output_filename):
    """
    根据指定的变量名和NC文件路径，生成并保存一张地图。
    """
    print(f"--- Processing variable: {variable_name} from file: {nc_file_path} ---")

    # 3.1 读取数据并自动获取地理范围
    try:
        ds = xr.open_dataset(nc_file_path)
        data_to_plot = ds[variable_name]
    except (FileNotFoundError, KeyError) as e:
        print(f"Error reading data for {variable_name}: {e}. Skipping.")
        return

    lon_min, lon_max = ds['lon'].min().item(), ds['lon'].max().item()
    lat_min, lat_max = ds['lat'].min().item(), ds['lat'].max().item()
    extent = [lon_min, lon_max, lat_min, lat_max]

    # 3.2 创建画布和地图
    aspect_ratio = (lon_max - lon_min) / (lat_max - lat_min)
    fig = plt.figure(figsize=(10, 10 / aspect_ratio))
    
    projection = ccrs.PlateCarree()
    ax = fig.add_subplot(1, 1, 1, projection=projection)
    ax.set_extent(extent, crs=projection)

    # 3.3 添加背景和地理要素
    ax.stock_img()
    ax.add_feature(cfeature.RIVERS.with_scale('10m'), linewidth=0.6, edgecolor='#74a9cf')
    ax.add_feature(cfeature.LAKES.with_scale('10m'), alpha=0.5, linewidth=0.6, facecolor='none', edgecolor='#74a9cf')
    
    '''
    # (可选) 添加DEM等高线 - 如果需要，请取消本段注释
    try:
        with rasterio.open(DEM_FILE_PATH) as dem_dataset:
            elevation = dem_dataset.read(1)
            dem_extent = [dem_dataset.bounds.left, dem_dataset.bounds.right, 
                          dem_dataset.bounds.bottom, dem_dataset.bounds.top]
            ax.contour(
                elevation, extent=dem_extent, transform=ccrs.PlateCarree(),
                levels=[1500, 3000, 4500, 6000], colors='white', linewidths=0.5, alpha=0.6
            )
            print("Contour lines added.")
    except Exception as e:
        print(f"Could not plot DEM file '{DEM_FILE_PATH}'. Skipping. Error: {e}")
    '''

    # 3.4 绘制核心数据 (使用 pcolormesh + Gouraud 着色)
    info = VARIABLE_INFO.get(variable_name, {})
    cmap = info.get('cmap', 'viridis')
    #cbar_label = f"{info.get('name', variable_name.upper())} ({info.get('unit', '')})"

    mesh = ax.pcolormesh(
        ds['lon'], ds['lat'], data_to_plot,
        transform=projection, cmap=cmap, shading='gouraud', alpha=0.7
    )
    #cbar = fig.colorbar(mesh, ax=ax, shrink=0.7, orientation='vertical')
    #cbar.set_label(cbar_label)

    # 3.5 叠加矢量边界和其他要素
    try:
        tp_boundary = gpd.read_file(SHP_FILE_PATH)
        print("Shapefile loaded. Original CRS:", tp_boundary.crs)

        # 将 shapefile 重投影到 PlateCarree (EPSG:4326) 坐标系
        tp_boundary_proj = tp_boundary.to_crs(epsg=4326)
        print("Shapefile reprojected to EPSG:4326.")

        # 使用重投影后的数据进行绘制
        tp_boundary_proj.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.2, transform=ccrs.PlateCarree())

        print("Tibetan Plateau boundary added.")
    except Exception as e:
        print(f"Could not plot shapefile '{SHP_FILE_PATH}'. Skipping boundary. Error: {e}")

    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    #ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.6)
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.left_labels = False
    gl.bottom_labels = False
    
    # 3.6 设置标题、保存并关闭
    title = f"{info.get('name', variable_name.upper())} over Tibetan Plateau (May 1992)"
    #ax.set_title(title, fontsize=14)
    plt.savefig(output_filename, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    print(f"Successfully saved map to: {output_filename}")

# --- 4. 主程序循环 ---
if __name__ == '__main__':
    for var in VARIABLES_TO_PLOT:
        file_path = FILE_MAPPING.get(var)
        if not file_path:
            print(f"Warning: No file path defined for variable '{var}'. Skipping.")
            continue
            
        output_file = os.path.join(OUTPUT_DIR, f"map_{var}_199205.png")
        
        create_cru_map(variable_name=var, nc_file_path=file_path, output_filename=output_file)
    
    print("\n--- All plotting tasks completed. ---")