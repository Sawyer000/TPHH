import os
import glob
import numpy as np
import xarray as xr
import pandas as pd

tpmfd_vars = ['temp', 'shum', 'pres']
base_dir = './build_model/tibetnet/'
model_name = 'cru_2_tpmfd_3var_grid_norm_V2.1' 

mask_path = '../cru_ts_408/tp_mask.npy'
file_1901_1978 = '../cru_ts_408/1901-1978/cru_2_tpmfd_3var_grid_norm_V2.1/reconstructed_1901-1978_ensemble_mean_cru_2_tpmfd_3var_grid_norm_V2.1.nc'

# Fold 对应的真实测试年份 (1979-2023)
fold_years_map = {
    1: [1979, 1983, 1987, 2017, 2019],
    2: [1982, 1992, 1997, 1998, 2011],
    3: [1980, 1984, 1989, 2001, 2021],
    4: [1990, 1999, 2000, 2012, 2018],
    5: [1988, 1994, 2004, 2005, 2015],
    6: [1981, 1985, 2002, 2007, 2010],
    7: [1986, 2006, 2009, 2022, 2023],
    8: [1993, 1996, 2013, 2014, 2016],
    9: [1991, 1995, 2003, 2008, 2020]
}

# 默认坐标 (如果读取 1901-1978 成功，将自动使用其坐标以防拼接错位)
lat_arr = np.linspace(25.7455, 41.2, 464)[::-1]
lon_arr = np.linspace(72.04, 105.6455, 1008)

try:
    tp_mask = np.load(mask_path).astype(bool)
    print(f"✅ Mask loaded successfully. Valid grid points: {tp_mask.sum()}")
except FileNotFoundError:
    print(f"⚠️ Mask '{mask_path}' not found! Calculating for the entire area.")
    tp_mask = np.ones((464, 1008), dtype=bool)


all_global_results = []
# 用于按真实年份（1979-2023）存储对应的 12 个月的预测(out)与真值(y)
monthly_data_by_year = {year: {var: {'y': None, 'out': None} for var in tpmfd_vars} for year in range(1979, 2024)}

def get_file_idx(filepath):
    # 确保文件按后缀数字严格排序: y_0.nc, y_1.nc ... y_59.nc
    return int(os.path.basename(filepath).split('_')[1].split('.')[0])

for kfold in range(1, 10):
    print(f"\n🚀 Processing Fold {kfold}...")
    fold_dir = os.path.join(base_dir, f"{model_name}/{kfold}", "compare/")
    
    y_files = sorted(glob.glob(os.path.join(fold_dir, 'y_*.nc')), key=get_file_idx)
    out_files = sorted(glob.glob(os.path.join(fold_dir, 'out_*.nc')), key=get_file_idx)

    if not y_files or len(y_files) != len(out_files):
        print(f"❌ Error in Fold {kfold}: Files missing or count mismatch (found {len(y_files)}).")
        continue
    
    actual_years = fold_years_map[kfold]
    num_months = len(y_files) # 应为 60
        
    dict_y = {var: np.zeros((num_months, 464, 1008), dtype=np.float32) for var in tpmfd_vars}
    dict_out = {var: np.zeros((num_months, 464, 1008), dtype=np.float32) for var in tpmfd_vars}
    
    # 将文件数据载入内存
    for i, (y_f, out_f) in enumerate(zip(y_files, out_files)):
        with xr.open_dataset(y_f) as ds_y, xr.open_dataset(out_f) as ds_out:
            for var in tpmfd_vars:
                y_val = ds_y[var].values
                out_val = ds_out[var].values
                dict_y[var][i] = y_val
                dict_out[var][i] = out_val

    for var in tpmfd_vars:
        # -----------------------------------------------------------
        # Task 1: 提取掩膜内像素，计算该 Fold 的绝对全局验证指标
        # -----------------------------------------------------------
        y_flat = dict_y[var][:, tp_mask].flatten()
        out_flat = dict_out[var][:, tp_mask].flatten()
        
        if var == 'shum':
            y_flat = y_flat * 1000.0
            out_flat = out_flat * 1000.0
        
        y_mean = np.mean(y_flat)
        out_mean = np.mean(out_flat)
        
        rmse = np.sqrt(np.mean((out_flat - y_flat)**2))
        mae = np.mean(np.abs(out_flat - y_flat))
        
        num_r2 = np.sum((out_flat - out_mean) * (y_flat - y_mean))
        den_r2 = np.sqrt(np.sum((out_flat - out_mean)**2)) * np.sqrt(np.sum((y_flat - y_mean)**2))
        r2 = (num_r2 / (den_r2 + 1e-6))**2
        
        num_ioa = np.sum((out_flat - y_flat)**2)
        den_ioa = np.sum((np.abs(out_flat - out_mean) + np.abs(y_flat - y_mean))**2)
        ioa = 1 - (num_ioa / (den_ioa + 1e-6))
        
        all_global_results.append({
            'Fold': f"Fold {kfold}", 'Variable': var,
            'RMSE': rmse, 'R2': r2, 'MAE': mae, 'IOA': ioa
        })

        # -----------------------------------------------------------
        # 数据分发: 将 60 个月按每 12 个月切割，装入对应的真实年份
        # -----------------------------------------------------------
        for idx, year in enumerate(actual_years):
            start_m = idx * 12
            end_m = (idx + 1) * 12
            
            y_chunk = dict_y[var][start_m:end_m].copy()
            out_chunk = dict_out[var][start_m:end_m].copy()
            
            
            monthly_data_by_year[year][var]['y'] = y_chunk
            monthly_data_by_year[year][var]['out'] = out_chunk

# ---------------- 输出 1: 9-Fold 指标表格 ----------------
print("\n" + "="*80)
print("📊 Task 1: Saving 9-Fold Global Metrics Table")
print("="*80)
if all_global_results:
    df = pd.DataFrame(all_global_results)
    df_journal = df.pivot_table(index=['Variable', 'Fold'], values=['RMSE', 'R2', 'MAE', 'IOA']).reset_index()
    df_journal = df_journal[['Variable', 'Fold', 'RMSE', 'R2', 'MAE', 'IOA']]
    df_journal['Fold_Num'] = df_journal['Fold'].astype(str).str.extract('(\d+)').astype(int)
    df_journal = df_journal.sort_values(by=['Variable', 'Fold_Num']).drop(columns=['Fold_Num'])

    df_journal.to_csv('TPHH_9folds_metrics_1979_2023.csv', index=False)
    print("✅ Table saved to: TPHH_9folds_metrics_1979_2023.csv")


# 尝试提取老数据的坐标（极度关键，防止 xr.concat 因极微小浮点误差拼接失败）
if os.path.exists(file_1901_1978):
    ds_early = xr.open_dataset(file_1901_1978)
    actual_lat = ds_early.coords['lat'].values if 'lat' in ds_early.coords else lat_arr
    actual_lon = ds_early.coords['lon'].values if 'lon' in ds_early.coords else lon_arr
else:
    ds_early = None
    actual_lat, actual_lon = lat_arr, lon_arr

time_index_modern = pd.date_range(start="1979-01-01", end="2023-12-31", freq="MS")


# ---------------- 输出 2: 1979-2023 预测与真值的逐月对齐输出 ----------------
print("\n" + "="*80)
print("🗺️  Task 2: Saving 1979-2023 Monthly Maps (y and out)")
print("="*80)
data_vars_task2 = {}
for var in tpmfd_vars:
    # 按照 1979 到 2023 严格顺序拼接 540 个月
    y_concat = np.concatenate([monthly_data_by_year[y][var]['y'] for y in range(1979, 2024)], axis=0)
    out_concat = np.concatenate([monthly_data_by_year[y][var]['out'] for y in range(1979, 2024)], axis=0)
    
    data_vars_task2[f"{var}_y"] = (["time", "lat", "lon"], y_concat)
    data_vars_task2[f"{var}_out"] = (["time", "lat", "lon"], out_concat)

ds_task2 = xr.Dataset(data_vars_task2, coords={"time": time_index_modern, "lat": actual_lat, "lon": actual_lon})
ds_task2.to_netcdf('TPHH_monthly_output_and_tpmfd_maps_1979_2023.nc')
print("✅ 1979-2023 预测与真值逐月文件已保存: TPHH_monthly_output_and_tpmfd_maps_1979_2023.nc")


# ---------------- 输出 3: 拼接生成 1901-2023 的最终模型输出数据集 ----------------
print("\n" + "="*80)
print("🌍 Task 3: Assembling Full Output Dataset (1901-2023)")
print("="*80)

if ds_early is not None:
    print("🔹 Compiling 1979-2023 modern 'out' data for merging...")
    data_vars_task3 = {}
    for var in tpmfd_vars:
        # 只取模型输出值 out
        out_concat = np.concatenate([monthly_data_by_year[y][var]['out'] for y in range(1979, 2024)], axis=0)
        data_vars_task3[var] = (["time", "lat", "lon"], out_concat)

    ds_modern_out = xr.Dataset(data_vars_task3, coords={"time": time_index_modern, "lat": actual_lat, "lon": actual_lon})

    print("🔹 Concatenating entire century (1901-2023)...")
    ds_full = xr.concat([ds_early, ds_modern_out], dim='time')
    
    final_dataset_name = 'TPHH_1901_2023.nc'
    ds_full.to_netcdf(final_dataset_name)
    ds_early.close()
    
    print(f"🎉 成功！最终的 1901-2023 全时间序列数据集已保存至: {final_dataset_name}")
else:
    print(f"❌ 警告: 找不到 1901-1978 年的数据文件！请检查路径: {file_1901_1978}")
    print("    目前已跳过 Task 3 最终合并阶段。")