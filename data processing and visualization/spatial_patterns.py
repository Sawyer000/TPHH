import os
import xarray as xr
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import regionmask
import copy

# --- 1. 配置部分 ---
RECONSTRUCTED_FILE = './1901-1978/cru_2_tpmfd_3var_grid_norm_V2.1/reconstructed_1901-1978_ensemble_mean_cru_2_tpmfd_3var_grid_norm_V2.1.nc'

# 定义输出文件夹
OUTPUT_DIR = Path('./Spatial_Patterns')
SHP_FILE_PATH = 'TPBoundary_HF/TPBoundary_HF.shp'

# 定义要处理的变量和其绘图信息
VARIABLES_TO_PLOT = ['temp', 'shum', 'pres']

VARIABLE_INFO = {
    'temp': {'name': 'Temperature', 'unit': '°C', 'cmap': 'coolwarm'},
    'shum': {'name': 'Specific Humidity', 'unit': 'g/Kg', 'cmap': 'PuBuGn'},
    'pres': {'name': 'Pressure', 'unit': 'hPa', 'cmap': 'plasma'}
}

# --- 2. 核心功能函数 ---

def get_tp_mask(ds_template, shp_path):
    """
    生成青藏高原掩膜 (Xarray 稳健版本)
    """
    print(f"🔹 Preparing Spatial Mask from: {shp_path}")
    try:
        gdf = gpd.read_file(shp_path)
        if gdf.crs != 'EPSG:4326':
            gdf = gdf.to_crs('EPSG:4326')
            
        tp_region = regionmask.Regions(gdf.geometry, name='Tibetan Plateau')
        
        # 自动检测经纬度名称
        lat_name = 'lat' if 'lat' in ds_template.coords else 'latitude'
        lon_name = 'lon' if 'lon' in ds_template.coords else 'longitude'
        
        # 返回 DataArray (包含坐标信息)，Xarray 会自动处理对齐
        mask = tp_region.mask(ds_template[lon_name], ds_template[lat_name])
        return ~np.isnan(mask)
    except Exception as e:
        print(f"❌ Error creating mask: {e}")
        return None

def plot_spatial_pattern_map(data_array, var, output_file):
    """
    绘制空间分布图，包含字体增大、经纬度优化及标题Pad。
    """
    print(f"  - Plotting map for: {var}...")
    
    # --- 字体大小统一配置 ---
    TITLE_SIZE = 22
    LABEL_SIZE = 18
    TICK_SIZE = 16
    CBAR_SIZE = 20

    info = VARIABLE_INFO.get(var, {})
    unit = info.get('unit', '')
    var_fullname = info.get('name', var.upper())
    cmap_name = info.get('cmap', 'viridis')
    
    # 1. 设置 Colormap
    current_cmap = copy.copy(plt.get_cmap(cmap_name))
    current_cmap.set_bad(color='white', alpha=0)
    
    aspect_ratio = len(data_array.lon) / len(data_array.lat)
    fig = plt.figure(figsize=(10 * aspect_ratio, 8)) # 稍微调大画布
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    
    # 2. 动态范围优化
    vals = data_array.values.flatten()
    valid_vals = vals[~np.isnan(vals)]
    if len(valid_vals) == 0: return
    vmin, vmax = np.percentile(valid_vals, 2), np.percentile(valid_vals, 98)
    
    # 3. 绘图
    mesh = ax.pcolormesh(
        data_array['lon'], 
        data_array['lat'], 
        data_array.values,
        transform=ccrs.PlateCarree(),
        cmap=current_cmap,
        vmin=vmin,
        vmax=vmax,
        shading='auto'
    )
    
    # 4. 颜色条优化
    cbar_label = f'Long-term Mean {var_fullname} ({unit})'
    # extend='both' 会在两端画三角形，代表超出 vmin/vmax 的范围
    cbar = fig.colorbar(mesh, ax=ax, shrink=0.7, orientation='vertical', extend='both', pad=0.02)
    cbar.set_label(cbar_label, fontsize=CBAR_SIZE, labelpad=15)
    cbar.ax.tick_params(labelsize=TICK_SIZE) # 增大 Colorbar 刻度字体

    # 5. 地理要素与网格线
    ax.coastlines(linewidth=1.0)
    
    # 叠加青藏高原边界
    try:
        if os.path.exists(SHP_FILE_PATH):
            tp_boundary = gpd.read_file(SHP_FILE_PATH).to_crs(epsg=4326)
            tp_boundary.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=1.5, zorder=5)
    except Exception as e:
        print(f"Warning: {e}")

    # 6. 经纬度标签优化
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.6)
    gl.top_labels = False
    gl.right_labels = False
    
    # 增大经纬度字体大小
    gl.xlabel_style = {'size': LABEL_SIZE}
    gl.ylabel_style = {'size': LABEL_SIZE}
    
    # 7. 标题优化 (增加 pad)
    ax.set_title(f'Mean Spatial Pattern of {var_fullname} (1901-1978)', 
                 fontsize=TITLE_SIZE, 
                 fontweight='bold',
                 pad=25) # 增加标题与图的间距
    
    # 保存
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  - Map saved to: {output_file}")

# --- 3. 主程序 ---
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"🔹 Loading full reconstructed dataset from: {RECONSTRUCTED_FILE}")
    try:
        ds = xr.open_dataset(RECONSTRUCTED_FILE)
    except FileNotFoundError:
        print(f"❌ Error: Reconstructed file not found.")
        return

    # 初始化掩膜缓存
    spatial_mask = None

    for var in VARIABLES_TO_PLOT:
        if var not in ds.variables:
            print(f"Warning: Variable '{var}' not found in the dataset. Skipping.")
            continue
        
        print(f"\nProcessing variable: '{var}'")
        data_full = ds[var]

        # 📌 步骤 A: 生成掩膜 (只在第一次)
        if spatial_mask is None and os.path.exists(SHP_FILE_PATH):
            spatial_mask = get_tp_mask(ds, SHP_FILE_PATH)

        # 📌 步骤 B: 计算长期均值 (Reduce time dimension)
        # 先求均值再掩膜/换算，计算量更小
        print("  - Calculating long-term mean...")
        data_mean = data_full.mean(dim='time')

        # 📌 步骤 C: 应用掩膜
        if spatial_mask is not None:
            print("  - Applying spatial mask...")
            data_mean = data_mean.where(spatial_mask)
        
        # 📌 步骤 D: 单位换算
        # 注意：这里判断的是变量名，目标单位已在 VARIABLE_INFO 定义
        if var == 'temp':
            print("  - Converting temperature from K to °C...")
            data_mean = data_mean - 273.15
        elif var == 'shum':
            print("  - Converting specific humidity from kg/kg to g/Kg...")
            data_mean = data_mean * 1000
            
        output_file_path = OUTPUT_DIR / f'spatial_pattern_mean_{var}.png'
        plot_spatial_pattern_map(data_mean, var, output_file_path)
            
    print(f"\n✅ All masked spatial pattern plots saved to: {OUTPUT_DIR}")

if __name__ == '__main__':
    main()