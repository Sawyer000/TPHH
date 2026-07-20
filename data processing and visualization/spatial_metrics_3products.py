import os
import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
import regionmask
import copy
from taylor_diagram_utils import open_dataset_robustly

# --- 1. 路径与配置 ---
PATHS = {
    'ours': 'ESSD_OOF/ESSD_OOF_1979_2023_cru_2_tpmfd_3var_grid_norm_V2.1.nc',
    'peng': 'TP0.1°TEMP1901-2020/tmp_1979-2024_clipped_standard.nc',
    'yang': 'Yang,Y.,et.al./t2m_1901_2020.nc', 
    'tpmfd': '../TPMFD/TPMFD',
    'shp': 'TPBoundary_HF/TPBoundary_HF.shp'
}

OUTPUT_DIR = Path('./Triple_Comparison_Results')
VAR = 'temp'
UNIT = '°C'
METRICS = ['RMSE', 'MAE', 'R2', 'IOA']
DATASETS = ['Ours', 'Peng2019', 'Yang2023']
titles = {'Ours': 'TPHH', 'Peng2019': 'Peng, S. (2019).', 'Yang2023': 'Yang, Y. (2023).'}

# --- 2. 核心功能函数 ---

def calculate_extent_from_shp(shp_path, buffer=1.5):
    """根据SHP文件范围动态计算对称的TP_EXTENT"""
    print(f"🔹 Calculating extent from SHP: {shp_path}")
    gdf = gpd.read_file(shp_path)
    if gdf.crs != 'EPSG:4326':
        gdf = gdf.to_crs('EPSG:4326')
    bounds = gdf.total_bounds  # [minx, miny, maxx, maxy]
    # 对称留白处理
    extent = [bounds[0] - buffer, bounds[2] + buffer, bounds[1] - buffer, bounds[3] + buffer]
    print(f"   [Extent] Set to: {extent}")
    return extent

def get_tp_mask(ds, shp_path):
    gdf = gpd.read_file(shp_path).to_crs('EPSG:4326')
    tp_region = regionmask.Regions(gdf.geometry)
    lon_name = 'lon' if 'lon' in ds.coords else 'longitude'
    lat_name = 'lat' if 'lat' in ds.coords else 'latitude'
    mask = tp_region.mask(ds[lon_name], ds[lat_name])
    return ~np.isnan(mask)

def load_tpmfd_full(var, start_year=1979, end_year=2023):
    print(f"🔹 Step 1: Loading Ground Truth (TPMFD)...")
    arrays = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            path = f"{PATHS['tpmfd']}/{var}/monthly/tpmfd_{var}_m_{y}{m:02d}.nc"
            if os.path.exists(path):
                with open_dataset_robustly(path) as ds:
                    data = ds[var].load()
                    data = data.expand_dims(time=[pd.to_datetime(f"{y}-{m:02d}-01")])
                    arrays.append(data)
    return xr.concat(arrays, dim='time')

def process_and_calc_one(ds_name, S_tpmfd_base, shp_mask_tpmfd):
    """读取本地缓存或执行运算"""
    results_nc = {}
    # 检查当前数据集的所有指标是否都有NC缓存
    nc_paths = [OUTPUT_DIR / f"MapData_{ds_name}_{m}.nc" for m in METRICS]
    
    if all(p.exists() for p in nc_paths):
        print(f"✅ [{ds_name}] Metric NC files found. Skipping calculation.")
        for m in METRICS:
            # 自动识别内部变量名
            ds_tmp = xr.open_dataset(OUTPUT_DIR / f"MapData_{ds_name}_{m}.nc")
            var_name = f"{ds_name}_{m}"
            results_nc[m] = ds_tmp[var_name].load()
        return results_nc

    print(f"🔹 [{ds_name}] Calculating metrics from scratch...")
    path_key = ds_name.lower().split('2')[0]
    ds_raw = open_dataset_robustly(PATHS[path_key])
    
    # 变量名映射
    O = ds_raw['temp'] if ds_name == 'Ours' else (ds_raw['tmp'] if ds_name == 'Peng2019' else ds_raw['t2m'])

    common_t = np.intersect1d(O.time, S_tpmfd_base.time)
    O, S = O.sel(time=common_t), S_tpmfd_base.sel(time=common_t)

    if float(O.mean()) > 100: O -= 273.15
    if float(S.mean()) > 100: S -= 273.15
    
    # 维度对齐
    s_space = [d for d in S.dims if d != 'time']
    o_space = [d for d in O.dims if d != 'time']
    O = O.rename(dict(zip(o_space, s_space)))

    if ds_name == 'Yang2023':
        S_aligned = S.interp_like(O, method='linear').assign_coords(coords=O.coords)
        O_aligned = O
        m_mask = get_tp_mask(O_aligned, PATHS['shp'])
    else:
        O_aligned = O.interp_like(S, method='linear').assign_coords(coords=S.coords)
        S_aligned = S
        m_mask = shp_mask_tpmfd

    O_f, S_f = O_aligned.where(m_mask), S_aligned.where(m_mask)
    
    diff = S_f - O_f
    res = {
        'RMSE': np.sqrt((diff**2).mean(dim='time')),
        'MAE': np.abs(diff).mean(dim='time')
    }
    
    vx, vy = S_f - S_f.mean(dim='time'), O_f - O_f.mean(dim='time')
    res['R2'] = ((vx * vy).sum(dim='time', min_count=1))**2 / \
                ((vx**2).sum(dim='time', min_count=1) * (vy**2).sum(dim='time', min_count=1) + 1e-9)
    
    o_mean = O_f.mean(dim='time')
    ioa_num = ((S_f - O_f)**2).sum(dim='time', min_count=1)
    ioa_den = ((np.abs(S_f - o_mean) + np.abs(O_f - o_mean))**2).sum(dim='time', min_count=1)
    res['IOA'] = 1 - (ioa_num / (ioa_den + 1e-9))
    
    for m, data in res.items():
        data.name = f"{ds_name}_{m}"
        data.to_netcdf(OUTPUT_DIR / f"MapData_{ds_name}_{m}.nc")
    return res

def plot_single_pdf_png(data, ds_name, m, v_lim, extent, output_base):
    """绘图函数：锁定视口，对称留白，双格式保存"""
    print(f"🖼️ Plotting: {ds_name} - {m}")
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    
    # 📌 动态锁定视口
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    cmap_name = 'Reds' if m in ['RMSE', 'MAE'] else 'viridis'
    current_cmap = copy.copy(plt.get_cmap(cmap_name))
    current_cmap.set_bad('white', alpha=0)

    im = data.plot.pcolormesh(
        ax=ax, transform=ccrs.PlateCarree(), cmap=current_cmap,
        vmin=v_lim['vmin'], vmax=v_lim['vmax'], add_colorbar=False
    )
    
    # 叠加边界与特征
    ax.coastlines(resolution='10m', linewidth=0.8)
    if os.path.exists(PATHS['shp']):
        gpd.read_file(PATHS['shp']).to_crs(epsg=4326).plot(
            ax=ax, edgecolor='black', facecolor='none', linewidth=1.5, zorder=5
        )

    # 网格线标注
    gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.6)
    gl.top_labels = gl.right_labels = False

    # Colorbar
    cbar = fig.colorbar(im, ax=ax, shrink=0.7, extend='both', pad=0.03)
    cbar.set_label(f"{m} ({UNIT})" if m in ['RMSE', 'MAE'] else m)

    ax.set_title(f"{ds_name} - {m}\nMean: {np.nanmean(data):.3f}", fontsize=14)
    
    # 双格式保存
    plt.savefig(f"{output_base}.pdf", bbox_inches='tight')
    plt.savefig(f"{output_base}.png", bbox_inches='tight', dpi=300)
    plt.close()

# --- 3. 执行逻辑 ---

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. 动态获取视口范围
    tp_extent = calculate_extent_from_shp(PATHS['shp'])

    # 2. 判断是否需要大内存运算
    need_calc = False
    for ds in DATASETS:
        if not all((OUTPUT_DIR / f"MapData_{ds}_{m}.nc").exists() for m in METRICS):
            need_calc = True
            break
    
    S_tpmfd = load_tpmfd_full(VAR) if need_calc else None
    shp_mask = get_tp_mask(S_tpmfd, PATHS['shp']) if need_calc else None

    # 3. 数据获取 (缓存或计算)
    results = {ds: process_and_calc_one(ds, S_tpmfd, shp_mask) for ds in DATASETS}

    # 4. 统计处理 (均值保存与阈值同步)
    v_limits = {}
    stats_path = OUTPUT_DIR / "comparison_stats_summary.txt"
    # 检查 stats 文件是否已存在，若存在可选择跳过写入，这里默认更新
    with open(stats_path, "w") as f:
        for m in METRICS:
            all_valid = []
            for ds in DATASETS:
                valid = results[ds][m].values[~np.isnan(results[ds][m].values)]
                all_valid.append(valid)
                f.write(f"{ds} {m} Mean: {np.nanmean(valid):.4f}\n")
            
            combined = np.concatenate(all_valid)
            if m in ['RMSE', 'MAE']:
                v_limits[m] = {'vmin': 0, 'vmax': np.nanpercentile(combined, 98)}
            else:
                v_limits[m] = {'vmin': max(0.0, np.nanpercentile(combined, 5)), 'vmax': 1.0}

    # 5. 绘图
    print(f"\n🔹 Step 4: Generating Maps (PDF & PNG)...")
    for m in METRICS:
        for ds in DATASETS:
            plot_base = OUTPUT_DIR / f"MapPlot_{ds}_{m}"
            plot_single_pdf_png(results[ds][m], titles[ds], m, v_limits[m], tp_extent, plot_base)

    print(f"\n🚀 Done! All maps saved to: {OUTPUT_DIR}")

if __name__ == '__main__':
    main()