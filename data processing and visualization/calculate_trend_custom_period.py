#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import xarray as xr
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.stats import linregress
import warnings
import geopandas as gpd
import regionmask

# 忽略运行时的一些NaN切片警告
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ----------------------
# 1. 配置部分
# ----------------------
tpmfd_vars = ['temp', 'shum', 'pres']
lat_range = slice(25.7455, 41.2)
lon_range = slice(72.04, 105.6455)

# !! 请修改为您数据的实际路径 !!
TRUE_NC_DIR = '../TPMFD/TPMFD'
RECON_DIR = './1901-1978/cru_dem_2_tpmfd_3var_grid_norm_V2.1/' 
SHP_FILE_PATH = 'TPBoundary_HF/TPBoundary_HF.shp'

VARIABLE_INFO = {
    'temp': {'unit': '°C', 'name': 'Temperature'},
    'shum': {'unit': 'g/kg', 'name': 'Specific Humidity'},
    'pres': {'unit': 'hPa', 'name': 'Pressure'}
}

# ----------------------
# 2. 核心功能函数
# ----------------------

def get_tp_mask(ds_template, shp_path):
    """
    📌 新增：生成青藏高原掩膜 (Xarray 稳健版本)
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

def load_tpmfd_data(file_path, var):
    """读取单个月份的TPMFD数据并裁剪到指定范围"""
    if os.path.exists(file_path):
        with xr.open_dataset(file_path) as ds:
            # 假设 lat 是从高到低 (41 -> 25)
            data_sel = ds[var].sel(
                longitude=slice(lon_range.start, lon_range.stop),
                latitude=slice(lat_range.stop, lat_range.start)
            )
            return data_sel.values
    return None

def read_full_dataset():
    """读取并拼接 1901-2023 的完整数据序列"""
    print("🔹 正在加载数据，这可能需要几十秒，请稍候...")
    
    # --- A. 读取重建数据 (1901-1978) ---
    print("  - Loading Reconstructed Data (1901-1978)...")
    temp_ensemble = {var: [] for var in tpmfd_vars}
    
    # 获取模板 DS 用于生成掩膜
    mask_template_ds = None

    for k in range(1, 10):
        file_path = os.path.join(RECON_DIR, f'tpmfd_1901-1978_{k}.nc')
        if not os.path.exists(file_path):
            continue
        with xr.open_dataset(file_path) as ds:
            if mask_template_ds is None: mask_template_ds = ds # 保存模板
            for var in tpmfd_vars:
                temp_ensemble[var].append(ds[var].values)
    
    recon_mean = {}
    for var in tpmfd_vars:
        if temp_ensemble[var]:
            stacked = np.stack(temp_ensemble[var], axis=0)
            recon_mean[var] = np.mean(stacked, axis=0)
        else:
             # fallback
             fallback_path = os.path.join(RECON_DIR, 'reconstructed_1901-1978_ensemble_mean_cru_dem_2_tpmfd_3var_grid_norm_V2.1.nc')
             if os.path.exists(fallback_path):
                 print(f"    (Fallback: Reading {fallback_path})")
                 with xr.open_dataset(fallback_path) as ds:
                     if mask_template_ds is None: mask_template_ds = ds
                     recon_mean[var] = ds[var].values
             else:
                raise FileNotFoundError(f"未找到重建数据文件")

    recon_time = pd.date_range("1901-01", periods=recon_mean['temp'].shape[0], freq="MS")

    # --- B. 读取真值数据 (1979-2023) ---
    print("  - Loading Reference Data (1979-2023)...")
    true_data_list = {var: [] for var in tpmfd_vars}
    true_time_list = []

    for year in range(1979, 2024):
        for month in range(1, 13):
            true_time_list.append(datetime(year, month, 1))
            for var in tpmfd_vars:
                path = f'{TRUE_NC_DIR}/{var}/monthly/tpmfd_{var}_m_{year}{month:02d}.nc'
                arr = load_tpmfd_data(path, var)
                if arr is not None:
                    true_data_list[var].append(arr)
                else:
                    shape = recon_mean[var].shape[1:] 
                    true_data_list[var].append(np.full(shape, np.nan))

    true_arrays = {var: np.stack(data, axis=0) for var, data in true_data_list.items()}
    true_time = pd.DatetimeIndex(true_time_list)

    # --- C. 合并数据 ---
    full_data = {}
    for var in tpmfd_vars:
        # 单位转换 (保留原有逻辑)
        if var == 'temp':
            recon_mean[var] = recon_mean[var] - 273.15
            true_arrays[var] = true_arrays[var] - 273.15
        if var == 'shum':
            recon_mean[var] = recon_mean[var] * 1000
            true_arrays[var] = true_arrays[var] * 1000
        
        full_data[var] = np.concatenate([recon_mean[var], true_arrays[var]], axis=0)
    
    full_time = recon_time.append(true_time)
    
    # 📌 D.生成并返回掩膜 (Numpy Boolean Array)
    spatial_mask = None
    if mask_template_ds is not None and os.path.exists(SHP_FILE_PATH):
        # 获取 Xarray 掩膜
        mask_da = get_tp_mask(mask_template_ds, SHP_FILE_PATH)
        if mask_da is not None:
            # 转为 Numpy 数组，方便后续直接计算
            spatial_mask = mask_da.values
    else:
        print("⚠️ Warning: Shapefile not found or template ds missing. No masking will be applied.")

    return full_data, full_time, spatial_mask

# ----------------------
# 3. 核心计算逻辑 (修改版)
# ----------------------

def calculate_annual_trend(data_dict, time_index, spatial_mask, start_year, end_year):
    """
    1. 筛选时间段
    2. 📌 应用掩膜 (关键新增)
    3. 计算空间平均 -> 得到月度序列
    4. 重采样为年平均 (Annual Mean)
    5. 计算线性趋势和P值
    """
    
    # 1. 筛选时间
    mask_time = (time_index.year >= start_year) & (time_index.year <= end_year)
    selected_time = time_index[mask_time]
    
    if len(selected_time) == 0:
        print(f"❌ 错误: 时间段 {start_year}-{end_year} 内没有数据。")
        return

    print(f"\n📊 --- 计算结果 (基于年平均 Annual Mean): {start_year} 年 至 {end_year} 年 ---")
    print(f"   (已应用青藏高原掩膜)")
    print(f"{'变量 (Variable)':<20} | {'趋势 (Trend / decade)':<25} | {'P值 (Significance)':<15} | {'年均值 (Mean)':<15}")
    print("-" * 85)

    results = {}

    for var in tpmfd_vars:
        # 获取该时间段的原始数据 (Month, Lat, Lon)
        var_data_all = data_dict[var]
        var_data_period = var_data_all[mask_time]

        # 📌 2. 应用掩膜
        # 如果 spatial_mask 存在，将掩膜外的数据设为 NaN
        if spatial_mask is not None:
            # 广播掩膜到时间维度 (Time, Lat, Lon)
            # 假设 spatial_mask 是 (Lat, Lon)
            # var_data_period 是 (Time, Lat, Lon)
            # 使用 Numpy 广播机制，或者直接利用 nanmean 的特性
            # 为了安全，我们显式地设置 NaN
            
            # 创建一个全为 NaN 的数组，或者直接操作副本
            # 更高效的方法：利用 boolean indexing (仅用于求 mean)
            # 但为了保持 (Time, Lat, Lon) 结构进行 mean，我们使用 where 逻辑
            
            # 注意：var_data_period 是 numpy array, spatial_mask 也是 numpy array
            # 只有当 spatial_mask 为 True (Inside TP) 时保留数据
            # ~spatial_mask 为 True (Outside TP) 时设为 NaN
            var_data_period[:, ~spatial_mask] = np.nan

        # 3. 计算区域空间平均 (Spatial Mean)
        # nanmean 会忽略我们刚才设置的 NaN (即掩膜外区域)
        spatial_mean_monthly = np.nanmean(var_data_period, axis=(1, 2))
        
        # 4. 转换为 Pandas Series 并重采样为 年平均
        ts_monthly = pd.Series(spatial_mean_monthly, index=selected_time)
        ts_annual = ts_monthly.groupby(ts_monthly.index.year).mean()
        
        # 准备回归数据
        x_years = ts_annual.index.values 
        y_values = ts_annual.values 
        
        # 移除 NaN
        valid_idx = ~np.isnan(y_values)
        
        if np.sum(valid_idx) < 2:
            print(f"{var:<20} | 有效年数据不足 (<2)，无法计算")
            continue

        # 5. 线性回归
        slope, intercept, r_value, p_value, std_err = linregress(
            x_years[valid_idx], 
            y_values[valid_idx]
        )

        # 转换单位
        trend_per_decade = slope * 10
        
        mean_val = np.nanmean(y_values)
        unit = VARIABLE_INFO[var]['unit']
        
        # 打印结果
        if p_value < 0.0001:
            p_str = "< 0.0001" 
        else:
            p_str = f"{p_value:.4f}"
            
        trend_str = f"{trend_per_decade:+.4f} {unit}/10a"
        mean_str = f"{mean_val:.2f} {unit}"
        
        print(f"{VARIABLE_INFO[var]['name']:<20} | {trend_str:<25} | {p_str:<15} | {mean_str:<15}")
        
        results[var] = {
            'trend': trend_per_decade,
            'p_value': p_value
        }
    
    print("-" * 85)

# ----------------------
# 4. 主程序
# ----------------------
def main():
    parser = argparse.ArgumentParser(description="计算青藏高原气象变量在指定年份区间的线性趋势 (基于年平均)。")
    parser.add_argument("start_year", type=int, help="起始年份 (例如 1950)")
    parser.add_argument("end_year", type=int, help="结束年份 (例如 1980)")
    
    args = parser.parse_args()
    
    if args.start_year < 1901 or args.end_year > 2023:
        print("⚠️ 警告: 数据范围仅覆盖 1901-2023。超出部分将被忽略。")
    if args.start_year > args.end_year:
        print("❌ 错误: 起始年份必须小于或等于结束年份。")
        return

    # 1. 加载全部数据 (含掩膜)
    full_data_dict, full_time_index, spatial_mask = read_full_dataset()
    
    # 2. 计算趋势 (传入掩膜)
    calculate_annual_trend(full_data_dict, full_time_index, spatial_mask, args.start_year, args.end_year)

if __name__ == "__main__":
    main()