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
BASE_DIR = '../GEE_MOD09GQ/build_model/tibetnet/cru_dem_2_tpmfd_3var_grid_norm_V2.1/'
OUTPUT_DIR = Path('./Spatial_Metric_Maps')
SHP_FILE_PATH = 'TPBoundary_HF/TPBoundary_HF.shp'

VARIABLES_TO_PLOT = ['temp', 'shum', 'pres']
METRICS_TO_CALC = ['RMSE', 'R2', 'MAE', 'IOA']

VARIABLE_INFO = {
    'temp': {'name': 'Temperature', 'unit': '°C'},
    'shum': {'name': 'Specific Humidity', 'unit': 'g/Kg'},
    'pres': {'name': 'Pressure', 'unit': 'hPa'}
}

METRIC_CMAPS = {
    'RMSE': 'Reds',
    'R2': 'viridis',
    'MAE': 'Reds',
    'IOA': 'viridis'
}

# --- 2. 核心功能函数 ---

def get_tp_mask(ds_template, shp_path):
    """生成青藏高原掩膜"""
    print(f"🔹 Preparing Spatial Mask from: {shp_path}")
    try:
        gdf = gpd.read_file(shp_path)
        if gdf.crs != 'EPSG:4326':
            gdf = gdf.to_crs('EPSG:4326')
        tp_region = regionmask.Regions(gdf.geometry, name='Tibetan Plateau')
        lat_name = 'lat' if 'lat' in ds_template.coords else 'latitude'
        lon_name = 'lon' if 'lon' in ds_template.coords else 'longitude'
        mask = tp_region.mask(ds_template[lon_name], ds_template[lat_name])
        return ~np.isnan(mask)
    except Exception as e:
        print(f"❌ Error creating mask: {e}")
        return None

def load_spatial_data_for_variable(var):
    """加载并掩膜数据"""
    print(f"\n🔹 Loading spatial data for: '{var}'...")
    truth_arrays, pred_arrays = [], []
    spatial_mask = None 
    
    for kfold_idx in range(1, 10):
        print(f"  - Reading K-Fold {kfold_idx}/9")
        for test_idx in range(60):
            gt_path = os.path.join(BASE_DIR + str(kfold_idx), f'compare/y_{test_idx}.nc')
            pred_path = os.path.join(BASE_DIR + str(kfold_idx), f'compare/out_{test_idx}.nc')
            
            if os.path.exists(gt_path) and os.path.exists(pred_path):
                ds_gt = xr.open_dataset(gt_path)
                ds_pred = xr.open_dataset(pred_path)
                
                if spatial_mask is None and os.path.exists(SHP_FILE_PATH):
                    spatial_mask = get_tp_mask(ds_gt, SHP_FILE_PATH)
                
                truth_arrays.append(ds_gt[var])
                pred_arrays.append(ds_pred[var])
    
    if not truth_arrays:
        return None, None
        
    print(f"Concatenating {len(truth_arrays)} time steps...")
    O_all = xr.concat(truth_arrays, dim='time')
    S_all = xr.concat(pred_arrays, dim='time')
    
    # 📌 关键步骤：应用掩膜
    if spatial_mask is not None:
        print("  - Applying mask (Setting outside to NaN)...")
        O_all = O_all.where(spatial_mask)
        S_all = S_all.where(spatial_mask)

    # 单位换算
    if var == 'temp':
        O_all = O_all - 273.15
        S_all = S_all - 273.15
    elif var == 'shum':
        O_all = O_all * 1000
        S_all = S_all * 1000
    
    return O_all, S_all

def pearson_r2(x, y, dim='time'):
    """
    📌 修正版 R2 计算：
    使用 min_count=1 确保如果全是 NaN (掩膜外)，结果保持 NaN，而不是 0。
    """
    vx = x - x.mean(dim=dim)
    vy = y - y.mean(dim=dim)
    
    # 关键修改：添加 min_count=1
    numerator = (vx * vy).sum(dim=dim, min_count=1)
    denominator = np.sqrt((vx**2).sum(dim=dim, min_count=1) * (vy**2).sum(dim=dim, min_count=1))
    
    r = numerator / (denominator + 1e-9)
    return r**2

def calculate_spatial_metrics(O, S):
    """
    📌 修正版指标计算：确保 NaN 传播
    """
    print("  - Calculating metrics (RMSE, MAE, R2, IOA)...")
    metrics = {}
    
    # RMSE & MAE (mean 默认处理 NaN，如果全为 NaN 则返回 NaN，这没问题)
    metrics['RMSE'] = np.sqrt(((S - O)**2).mean(dim='time'))
    metrics['MAE'] = np.abs(S - O).mean(dim='time')
    
    # R2 (使用修正后的函数)
    metrics['R2'] = pearson_r2(S, O, dim='time')
    
    # IOA (同样需要修正 sum 的行为)
    o_mean = O.mean(dim='time')
    # 关键修改：添加 min_count=1
    numerator_ioa = ((S - O)**2).sum(dim='time', min_count=1)
    denominator_ioa = ((np.abs(S - o_mean) + np.abs(O - o_mean))**2).sum(dim='time', min_count=1)
    metrics['IOA'] = 1 - (numerator_ioa / (denominator_ioa + 1e-9))
    
    return metrics

def plot_metric_map(metric_data, var, metric_name, output_file):
    print(f"  - Plotting map for: {var} - {metric_name}")
    
    # --- 1. 定义大字号常量 ---
    TITLE_SIZE = 26
    LABEL_SIZE = 22
    TICK_SIZE = 16
    CBAR_SIZE = 26

    # --- 2. 固定画布尺寸 ---
    # 不要让画布无限变大，固定宽度可以让字号比例更显著
    fig = plt.figure(figsize=(14, 8)) 
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    
    # 强制设置显示范围，减少周围留白
    ax.set_extent([73, 105, 25, 41], crs=ccrs.PlateCarree())

    info = VARIABLE_INFO.get(var, {})
    unit = info.get('unit', '')
    var_fullname = info.get('name', var.upper())
    
    display_metric = "$R^2$" if metric_name == 'R2' else metric_name
    cmap_name = METRIC_CMAPS.get(metric_name, 'viridis')
    current_cmap = copy.copy(plt.get_cmap(cmap_name))
    current_cmap.set_bad(color='white', alpha=0)
    
    # 数据范围计算保持不变
    valid_vals = metric_data.values.flatten()[~np.isnan(metric_data.values.flatten())]
    if len(valid_vals) == 0: return
    vmin, vmax = (max(0.0, np.percentile(valid_vals, 2)), 1.0) if metric_name in ['R2', 'IOA'] else (0, np.percentile(valid_vals, 98))

    # --- 3. 绘图 ---
    im = metric_data.plot.pcolormesh(
        ax=ax, transform=ccrs.PlateCarree(), 
        cmap=current_cmap, vmin=vmin, vmax=vmax, add_colorbar=False
    )
    
    # --- 4. 颜色条：显著加大 ---
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.04, extend='both')
    cbar_label = f'{display_metric} ({unit})' if unit and metric_name in ['RMSE', 'MAE'] else display_metric
    cbar.set_label(cbar_label, fontsize=CBAR_SIZE, labelpad=15)
    cbar.ax.tick_params(labelsize=TICK_SIZE)

    ax.coastlines(linewidth=1.2)
    
    try:
        if os.path.exists(SHP_FILE_PATH):
            tp_boundary = gpd.read_file(SHP_FILE_PATH).to_crs(epsg=4326)
            tp_boundary.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=2.0)
    except: pass

    # --- 5. 网格文字：暴力放大 ---
    gl = ax.gridlines(draw_labels=True, linestyle='--', color='gray', alpha=0.4)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {'size': TICK_SIZE}
    gl.ylabel_style = {'size': TICK_SIZE}

    # --- 6. 标题：绝对大字号 ---
    ax.set_title(f'Spatial Distribution of {display_metric} ({var_fullname})', 
                 fontsize=TITLE_SIZE, pad=15)
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close(fig)

# --- 3. 主程序 ---
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for var in VARIABLES_TO_PLOT:
        var_output_dir = OUTPUT_DIR / var
        var_output_dir.mkdir(parents=True, exist_ok=True)
        
        O_data, S_data = load_spatial_data_for_variable(var)
        if O_data is None: continue
            
        metric_maps = calculate_spatial_metrics(O_data, S_data)
        
        for metric_name, metric_map_data in metric_maps.items():
            nc_output_path = var_output_dir / f'spatial_metric_{metric_name}_{var}.nc'
            metric_map_data.name = f'{var}_{metric_name}'
            metric_map_data.to_netcdf(nc_output_path)
            
            plot_output_path = var_output_dir / f'spatial_metric_{metric_name}_{var}.png'
            plot_metric_map(metric_map_data, var, metric_name, plot_output_path)
            
    print(f"\n✅ All fixed plots saved to: {OUTPUT_DIR}")

if __name__ == '__main__':
    main()