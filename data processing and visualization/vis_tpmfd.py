# 1. --- 导入所有需要的库 ---
import matplotlib.pyplot as plt
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os
import geopandas as gpd

# --- 2. 配置部分 ---

# 定义您想要绘制的TPMFD变量列表 (请确保这些变量名在NC文件中存在)
VARIABLES_TO_PLOT = [
    'temp', 'shum', 'pres'
]

# 数据根目录
DATA_DIRECTORY = 'ncdata/tpmfd/' 

# 变量信息
VARIABLE_INFO = {
    'temp': {'name': '2m Temperature', 'unit': 'K', 'cmap': 'coolwarm'},
    'shum': {'name': '2m Specific Humidity', 'unit': 'kg/kg', 'cmap': 'PuBuGn'},
    'pres': {'name': 'Surface Pressure', 'unit': 'Pa', 'cmap': 'plasma'}
}

# (可选) shapefile路径
SHP_FILE_PATH = 'TPBoundary_HF/TPBoundary_HF.shp'

# 输出目录
OUTPUT_DIR = 'vis_output/tpmfd/output_maps_1992_monthly/'
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_YEAR = 1992

# --- 3. 核心绘图函数 (保持不变) ---
def create_tpmfd_map(variable_name, nc_file_path, output_filename, year, month):
    print(f"--- Processing {variable_name} for {year}-{month:02d} from: {nc_file_path} ---")

    try:
        ds = xr.open_dataset(nc_file_path)
        
        # 检查变量是否存在
        if variable_name not in ds:
            print(f"Warning: Variable '{variable_name}' not found in file. Available vars: {list(ds.keys())}")
            return
            
        data_to_plot = ds[variable_name]
        
    except (FileNotFoundError, KeyError, OSError) as e:
        print(f"Error reading data: {e}. Skipping.")
        return

    lon_min, lon_max = ds['lon'].min().item(), ds['lon'].max().item()
    lat_min, lat_max = ds['lat'].min().item(), ds['lat'].max().item()
    extent = [lon_min, lon_max, lat_min, lat_max]

    # 创建画布
    aspect_ratio = (lon_max - lon_min) / (lat_max - lat_min)
    fig = plt.figure(figsize=(10, 10 / aspect_ratio))
    
    projection = ccrs.PlateCarree()
    ax = fig.add_subplot(1, 1, 1, projection=projection)
    ax.set_extent(extent, crs=projection)

    # 背景
    ax.stock_img()
    ax.add_feature(cfeature.RIVERS.with_scale('10m'), linewidth=0.6, edgecolor='#74a9cf')
    ax.add_feature(cfeature.LAKES.with_scale('10m'), alpha=0.5, linewidth=0.6, facecolor='none', edgecolor='#74a9cf')
    
    # 绘制数据
    info = VARIABLE_INFO.get(variable_name, {})
    cmap = info.get('cmap', 'viridis')
    #cbar_label = f"{info.get('name', variable_name.upper())} ({info.get('unit', '')})"

    mesh = ax.pcolormesh(
        ds['lon'], ds['lat'], data_to_plot,
        transform=projection, cmap=cmap, shading='gouraud', alpha=0.7
    )
    #cbar = fig.colorbar(mesh, ax=ax, shrink=0.7, orientation='vertical')
    #cbar.set_label(cbar_label)

    # 边界
    try:
        if os.path.exists(SHP_FILE_PATH):
            tp_boundary = gpd.read_file(SHP_FILE_PATH)
            if tp_boundary.crs != 'EPSG:4326':
                tp_boundary_proj = tp_boundary.to_crs(epsg=4326)
            else:
                tp_boundary_proj = tp_boundary
            tp_boundary_proj.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.2, transform=ccrs.PlateCarree())
    except Exception as e:
        print(f"Shapefile error: {e}")

    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    #ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.6)

    # 标题与保存
    #title = f"{info.get('name', variable_name.upper())} over TP ({year}-{month:02d})"
    #ax.set_title(title, fontsize=14)
    
    plt.savefig(output_filename, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    print(f"Saved: {output_filename}")

# --- 4. 主程序循环 (已修正文件名逻辑) ---
if __name__ == '__main__':
    print(f"Starting batch processing for year {TARGET_YEAR}...")

    # 外层循环：月份
    for month in range(1, 13):
        month_str = f"{TARGET_YEAR}{month:02d}" # "199201"
        
        # 🟢 修正点：文件名不包含变量名，因为所有变量在同一个文件里
        # 假设文件名格式为 tpmfd_m_199201.nc
        filename = f"tpmfd_m_{month_str}.nc" 
        file_path = os.path.join(DATA_DIRECTORY, filename)
        
        # 内层循环：变量 (对同一个文件处理多次，提取不同变量绘图)
        for var in VARIABLES_TO_PLOT:
            
            output_file = os.path.join(OUTPUT_DIR, f"map_{var}_{month_str}.png")
            
            create_tpmfd_map(
                variable_name=var, 
                nc_file_path=file_path, 
                output_filename=output_file,
                year=TARGET_YEAR,
                month=month
            )
    
    print("\n--- All 1992 monthly maps generated. ---")