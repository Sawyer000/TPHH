#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import xarray as xr
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.stats import linregress
from pathlib import Path
import geopandas as gpd
import regionmask

# ----------------------
# 1. 配置部分
# ----------------------
TITLE_SIZE = 22
LABEL_SIZE = 18
TICK_SIZE = 18
TEXT_SIZE = 16
LEGEND_SIZE = 16

tpmfd_vars = ['temp', 'shum', 'pres']
lat_range = slice(25.7455, 41.2)
lon_range = slice(72.04, 105.6455)

true_nc_dir = '../TPMFD/TPMFD'
fig_dir = Path('./figs_1901-2023_mean_trend')
fig_dir.mkdir(exist_ok=True)
SHP_FILE_PATH = 'TPBoundary_HF/TPBoundary_HF.shp'

VARIABLE_INFO = { 
    'temp': {'unit': '°C', 'name': 'Temperature'}, 
    'pres': {'unit': 'hPa', 'name': 'Pressure'}, 
    'shum': {'unit': 'g/Kg', 'name': 'Specific Humidity'} 
}

# 📌 硬编码的【总体线性趋势】结果 (仅用于左上角文字展示)
# 这些值是你之前计算出的 1901-2023 总体线性趋势
TREND_RESULTS_OVERALL = {
    'temp': {'trend': '+0.0729', 'p_value': '< 0.0001'},
    'shum': {'trend': '+0.0208', 'p_value': '< 0.0001'},
    'pres': {'trend': '+0.0458', 'p_value': '< 0.0001'}
}

def get_tp_mask(ds_template, shp_path):
    """生成青藏高原掩膜 (Xarray 稳健版本)"""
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


def load_tpmfd_data(file_path, var):
    if os.path.exists(file_path):
        ds = xr.open_dataset(file_path)
        data_sel = ds[var].sel(longitude=slice(lon_range.start, lon_range.stop),
                               latitude=slice(lat_range.stop, lat_range.start))
        val = data_sel.values; ds.close()
        return val
    return None

def read_ensemble_model_data():
    paths = [f'./1901-1978/cru_2_tpmfd_3var_grid_norm_V2.1/tpmfd_1901-1978_{k}.nc' for k in range(1, 10)]
    all_data = {var: [] for var in tpmfd_vars}
    mask_template_ds = None
    for path in paths:
        if not os.path.exists(path): continue
        ds = xr.open_dataset(path)
        if mask_template_ds is None: mask_template_ds = ds 
        for var in tpmfd_vars: all_data[var].append(ds[var].values)
        ds.close()

    ensemble_mean = {}
    for var in tpmfd_vars:
        if all_data[var]:
            stacked = np.stack(all_data[var], axis=0)
            ensemble_mean[var] = np.mean(stacked, axis=0)
        else:
            raise FileNotFoundError("没有找到任何重建数据文件")

    base_time = pd.date_range("1901-01", periods=ensemble_mean[tpmfd_vars[0]].shape[0], freq="MS")
    return ensemble_mean, base_time, mask_template_ds

def read_true_data():
    true_data = {var: [] for var in tpmfd_vars}; time_index = []
    for year in range(1979, 2024):
        for month in range(1, 13):
            time_index.append(datetime(year, month, 1))
            for var in tpmfd_vars:
                path = f'{true_nc_dir}/{var}/monthly/tpmfd_{var}_m_{year}{month:02d}.nc'
                arr = load_tpmfd_data(path, var)
                if arr is not None: true_data[var].append(arr)
                else: true_data[var].append(np.full((464, 1008), np.nan))
    for var in tpmfd_vars: true_data[var] = np.stack(true_data[var], axis=0)
    return true_data, pd.DatetimeIndex(time_index)

# --- 核心绘图函数 A：年平均时间序列 ---
def plot_monthly_stats(model_data, model_time, true_data, true_time, spatial_mask):
    full_time = model_time.append(true_time)

    for var in tpmfd_vars:
        mask_np = spatial_mask.values if hasattr(spatial_mask, 'values') else spatial_mask
        data_combined = np.concatenate([model_data[var], true_data[var]], axis=0)
        if mask_np is not None: data_combined[:, ~mask_np] = np.nan

        spatial_mean_series = np.nanmean(data_combined, axis=(1, 2))
        ts_monthly = pd.Series(spatial_mean_series, index=full_time)
        ts_annual = ts_monthly.resample('YE').mean()
        
        years = ts_annual.index.year.values
        values = ts_annual.values
        
        fig, ax = plt.subplots(figsize=(14, 7))

        # 1. 绘制基础数据
        mask_model = years <= 1978
        mask_true = years > 1978
        ax.plot(years[mask_model], values[mask_model], marker='o', markersize=4, 
                linestyle='--', linewidth=1.2, color='gray', alpha=0.5, label='Reconstructed (1901-1978)')
        ax.plot(years[mask_true], values[mask_true], marker='o', markersize=4, 
                linestyle='-', linewidth=1.2, color='cornflowerblue', alpha=0.7, label='Reference (1979-2023)')
        
        # 2. 绘制 LOESS 趋势线
        valid_mask = ~np.isnan(values)
        x_fit, y_fit = years[valid_mask], values[valid_mask]
        if len(x_fit) > 3:
            loess_result = sm.nonparametric.lowess(y_fit, x_fit, frac=0.45)
            ax.plot(loess_result[:, 0], loess_result[:, 1], color='tab:orange', 
                    linewidth=3.0, alpha=0.9, label='Non-linear Evolution (LOESS)')

        # 3. 统计文本框 (增大字号)
        info = VARIABLE_INFO.get(var, {})
        unit = info.get('unit', 'units')
        trend_res = TREND_RESULTS_OVERALL[var]
        trend_text = (f"Overall Linear Trend: {trend_res['trend']} {unit}/10a\n"
                      f"Significance: {trend_res['p_value']}")
        
        ax.text(0.02, 0.96, trend_text, transform=ax.transAxes, fontsize=TEXT_SIZE, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='gray'))
        
        # 4. 坐标轴范围
        if len(y_fit) > 0:
            dmin, dmax = np.min(y_fit), np.max(y_fit)
            padding = (dmax - dmin) * 0.5
            ax.set_ylim(dmin - padding, dmax + padding)

        # 5. 字体与间距优化
        ax.tick_params(axis='both', which='major', labelsize=TICK_SIZE)
        ax.set_title(f'Annual Mean Time Series with Non-linear Trend for {info.get("name")}', 
                     fontsize=TITLE_SIZE, fontweight='bold', pad=25) 
        ax.set_xlabel('Year', fontsize=LABEL_SIZE, labelpad=15)
        ax.set_ylabel(f'Annual Mean {info.get("name")} ({unit})', fontsize=LABEL_SIZE, labelpad=15)
        
        ax.legend(loc='lower right', fontsize=LEGEND_SIZE, framealpha=0.9)
        ax.grid(True, linestyle='--', alpha=0.4)
        
        fig.tight_layout()
        out_dir = fig_dir / var
        out_dir.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_dir / 'nonlinear_trend_timeseries.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

# --- 核心绘图函数 B：分月演变序列 ---
def plot_annual_month_stats(model_data, model_time, true_data, true_time, spatial_mask):
    mask_np = spatial_mask.values if hasattr(spatial_mask, 'values') else spatial_mask
    full_time = model_time.append(true_time)
    df_time = pd.DataFrame({'year': full_time.year, 'month': full_time.month})

    for var in tpmfd_vars:
        data_combined = np.concatenate([model_data[var], true_data[var]], axis=0)
        if mask_np is not None: data_combined[:, ~mask_np] = np.nan
        spatial_means = np.nanmean(data_combined, axis=(1, 2))
        
        for m in range(1, 13):
            month_mask = df_time['month'] == m
            years_m = df_time.loc[month_mask, 'year'].values
            vals_m = spatial_means[month_mask.values]
            
            fig, ax = plt.subplots(figsize=(12, 6))

            # 1. 基础绘制
            ax.plot(years_m[years_m<=1978], vals_m[years_m<=1978], marker='o', markersize=4, 
                    linestyle='--', color='gray', alpha=0.5, label='Reconstructed')
            ax.plot(years_m[years_m>1978], vals_m[years_m>1978], marker='o', markersize=4, 
                    linestyle='-', color='cornflowerblue', alpha=0.7, label='Reference')

            # 2. LOESS 曲线与线性统计
            valid = ~np.isnan(vals_m)
            x_v, y_v = years_m[valid], vals_m[valid]
            if len(x_v) > 3:
                loess = sm.nonparametric.lowess(y_v, x_v, frac=0.45)
                ax.plot(loess[:, 0], loess[:, 1], color='tab:orange', linewidth=2.5, label='Non-linear Trend')
                
                slope, _, _, p_val, _ = linregress(x_v, y_v)
                p_str = "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}"
                info = VARIABLE_INFO.get(var, {})
                trend_text = (f"Linear Trend (Month {m:02d}): {slope*10:+.4f} {info['unit']}/10a\n"
                              f"p-value: {p_str}")
                ax.text(0.02, 0.95, trend_text, transform=ax.transAxes, fontsize=TEXT_SIZE-1, 
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            # 3. 坐标轴范围
            if len(y_v) > 0:
                dmin, dmax = np.min(y_v), np.max(y_v)
                padding = (dmax - dmin) * 0.5
                ax.set_ylim(dmin - padding, dmax + padding)

            # 4. 字体与间距优化
            ax.tick_params(axis='both', labelsize=TICK_SIZE-2)
            ax.set_title(f'{info["name"]} - Month {m:02d} Interannual Variation', 
                         fontsize=TITLE_SIZE-2, fontweight='bold', pad=20)
            ax.set_xlabel('Year', fontsize=LABEL_SIZE-2, labelpad=12)
            ax.set_ylabel(f'{info["name"]} ({info["unit"]})', fontsize=LABEL_SIZE-2, labelpad=12)
            
            ax.legend(loc='lower right', fontsize=LEGEND_SIZE-2)
            ax.grid(True, linestyle='--', alpha=0.4)
            
            fig.tight_layout()
            out_dir = fig_dir / var / f'month'
            out_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(out_dir / f'month{m:02d}_timeseries.png', dpi=300, bbox_inches='tight')
            plt.close(fig)
# ----------------------
# 4. 主程序
# ----------------------
def main():
    print("🔹 Loading Data...")
    m_data, m_time, tmpl = read_ensemble_model_data()
    t_data, t_time = read_true_data()
    
    spatial_mask = None
    if os.path.exists(SHP_FILE_PATH):
        spatial_mask = get_tp_mask(tmpl, SHP_FILE_PATH)

    # Unit Conversion
    if 'temp' in m_data:
        m_data['temp'] -= 273.15; t_data['temp'] -= 273.15
    if 'shum' in m_data:
        m_data['shum'] *= 1000; t_data['shum'] *= 1000
    
    print("📈 Plotting...")
    plot_monthly_stats(m_data, m_time, t_data, t_time, spatial_mask)
    plot_annual_month_stats(m_data, m_time, t_data, t_time, spatial_mask)
    
    print("✅ Done.")

if __name__ == '__main__':
    main()