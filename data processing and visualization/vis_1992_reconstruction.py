import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
import os
import numpy as np
import pandas as pd  # <--- 🟢 修复点：确保在这里导入 pandas

# ================= 配置部分 =================
# 输入文件路径
NC_FILE_PATH = 'ESSD_OOF/ESSD_OOF_1979_2023_cru_dem_2_tpmfd_3var_grid_norm_V2.1.nc'

# 青藏高原边界文件
SHP_FILE_PATH = 'TPBoundary_HF/TPBoundary_HF.shp'

# 输出目录
OUTPUT_DIR = 'vis_output/1992_reconstruction_clean/'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 目标年份
TARGET_YEAR = 1992

# 变量配置
VAR_INFO = {
    'temp': {'cmap': 'coolwarm', 'unit': '°C', 'scale': -273.15, 'op': 'add'}, # K -> °C
    'shum': {'cmap': 'PuBuGn',   'unit': 'g/kg', 'scale': 1000,    'op': 'mul'}, # kg/kg -> g/kg
    'pres': {'cmap': 'plasma',   'unit': 'hPa',  'scale': 1,       'op': 'mul'}  # 假设单位已经是hPa，如果原单位是Pa，请将scale改为0.01
}
# ===========================================

def plot_clean_map(data_da, var_name, date_str, output_path):
    """绘制极简地图"""
    
    # 兼容不同的经纬度命名
    lon = data_da.longitude if 'longitude' in data_da.coords else data_da.lon
    lat = data_da.latitude if 'latitude' in data_da.coords else data_da.lat
    
    lon_min, lon_max = lon.min().item(), lon.max().item()
    lat_min, lat_max = lat.min().item(), lat.max().item()
    
    # 设置画布
    aspect = (lon_max - lon_min) / (lat_max - lat_min)
    fig = plt.figure(figsize=(8, 8/aspect))
    
    # 设置地图投影
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())

    # --- 核心绘图 ---
    info = VAR_INFO.get(var_name, {'cmap': 'viridis', 'unit': ''})
    
    # 绘制数据
    mesh = ax.pcolormesh(
        lon, lat, data_da.values,
        transform=ccrs.PlateCarree(),
        cmap=info['cmap'],
        shading='gouraud'
    )

    # 添加极简的青藏高原边界 (黑色细线)
    if os.path.exists(SHP_FILE_PATH):
        try:
            gdf = gpd.read_file(SHP_FILE_PATH)
            if gdf.crs != 'EPSG:4326':
                gdf = gdf.to_crs('EPSG:4326')
            gdf.plot(ax=ax, facecolor='none', edgecolor='black', linewidth=0.8, transform=ccrs.PlateCarree())
        except Exception as e:
            print(f"Warning: Could not plot shapefile. {e}")

    # --- 去除多余信息 ---
    ax.axis('off') # 关闭坐标轴边框和刻度
    
    # 保存
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {output_path}")

def main():
    if not os.path.exists(NC_FILE_PATH):
        print(f"Error: Data file not found at {NC_FILE_PATH}")
        return

    print(f"Loading dataset: {NC_FILE_PATH}...")
    ds = xr.open_dataset(NC_FILE_PATH)
    
    # 1. 时间切片：选择 1992 年
    try:
        ds_1992 = ds.sel(time=str(TARGET_YEAR))
        print(f"Selected data for year {TARGET_YEAR}. Time steps: {len(ds_1992.time)}")
    except KeyError:
        print(f"Error: Year {TARGET_YEAR} not found in dataset.")
        return

    # 2. 循环处理变量和月份
    vars_to_plot = [v for v in VAR_INFO.keys() if v in ds]
    
    for var in vars_to_plot:
        print(f"\nProcessing variable: {var}")
        
        # 提取该变量数据
        da_var = ds_1992[var]
        
        # 单位转换处理
        conf = VAR_INFO[var]
        if conf['op'] == 'add':
            da_var = da_var + conf['scale']
        elif conf['op'] == 'mul':
            da_var = da_var * conf['scale']

        # 循环 1-12 月
        for month_idx in range(len(da_var.time)):
            # 获取当前时间步的数据
            da_month = da_var.isel(time=month_idx)
            
            # 🟢 修复点：时间解析逻辑
            try:
                # 尝试获取标量时间值
                raw_time = da_month.time.values
                # 使用 pandas 转换为 datetime 对象
                ts = pd.to_datetime(raw_time)
                # 格式化为字符串
                date_str = ts.strftime('%Y-%m')
            except Exception as e:
                # 如果自动解析失败，使用简单的索引回退方案
                print(f"Time parsing warning: {e}")
                date_str = f"{TARGET_YEAR}-{month_idx+1:02d}"

            filename = f"recon_{var}_{date_str}.png"
            out_path = os.path.join(OUTPUT_DIR, filename)
            
            plot_clean_map(da_month, var, date_str, out_path)

    print("\n✅ All visualizations completed.")

if __name__ == "__main__":
    main()