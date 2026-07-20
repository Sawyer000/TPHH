import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# --- 1. 配置部分 ---
tpmfd_vars = ['temp', 'shum', 'pres']

STATION_REF_FILE_PRE = 'SURF_CLI_CHN_MON_HOMO/TP_stations_monthly_allvars_pre1978.nc'
STATION_REF_FILE_POST = 'SURF_CLI_CHN_MON_HOMO/TP_stations_monthly_allvars_post1979.nc'
RECONSTRUCTED_FILE = '../GEE_MOD09GQ/TPHH_1901_2023.nc'

OUTPUT_DIR = Path('./TimeSeries_Validation_Stations')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VARIABLE_INFO = {
    'temp': {'name': 'Temperature', 'unit': 'K'},
    'shum': {'name': 'Specific Humidity', 'unit': 'kg/kg'}, 
    'pres': {'name': 'Pressure', 'unit': 'hPa'}
}

# --- 2. 辅助函数 ---
def align_time_to_month_start(ds):
    if not isinstance(ds.indexes['time'], pd.DatetimeIndex):
        ds['time'] = pd.to_datetime(ds.indexes['time'].astype(str))
    ds['time'] = ds.indexes['time'].to_period('M').to_timestamp()
    return ds

# --- 3. 主程序 ---
if __name__ == '__main__':
    print(f"🔹 Loading and merging CMA station reference data...")
    try:
        ds_ref_pre = xr.open_dataset(STATION_REF_FILE_PRE)
        ds_ref_post = xr.open_dataset(STATION_REF_FILE_POST)
        
        ds_ref_pre = align_time_to_month_start(ds_ref_pre)
        ds_ref_post = align_time_to_month_start(ds_ref_post)
        
        ds_ref = xr.concat([ds_ref_pre, ds_ref_post], dim='time')
        _, index = np.unique(ds_ref['time'], return_index=True)
        ds_ref = ds_ref.isel(time=index)
        ds_ref = ds_ref.sortby('time')
        
        station_ids = ds_ref.station.values
        num_stations = len(station_ids)
        print(f"✅ Successfully loaded and merged {num_stations} stations (Time range: {ds_ref.time.values[0].astype('M8[M]')} to {ds_ref.time.values[-1].astype('M8[M]')}).")
    except Exception as e:
        print(f"❌ Error loading station data: {e}")
        exit()

    print(f"🔹 Loading reconstructed data...")
    try:
        ds_mod = xr.open_dataset(RECONSTRUCTED_FILE)
        ds_mod = align_time_to_month_start(ds_mod)
    except Exception as e:
        print(f"❌ Error loading reconstructed data: {e}")
        exit()

    for var in tpmfd_vars:
        if var not in ds_ref or var not in ds_mod:
            print(f"⚠️ Variable {var} missing in datasets, skipping...")
            continue
            
        print(f"\n" + "="*60)
        print(f"🚀 Processing variable: {var}")
        
        da_ref = ds_ref[var]
        da_mod = ds_mod[var]
        
        print("   - Aligning to UNION of time periods...")
        union_times = np.union1d(da_ref.time.values, da_mod.time.values)
        
        if len(union_times) == 0:
            print(f"⚠️ No time range found for {var}, skipping...")
            continue
            
        da_ref_aligned = da_ref.reindex(time=union_times)
        da_mod_aligned = da_mod.reindex(time=union_times)
        
        # 取最后一个月的经纬度，确保所有 135 个站的坐标都不是 NaN
        lat_vals = ds_ref.latitude.isel(time=-1).values if 'time' in ds_ref.latitude.dims else ds_ref.latitude.values
        lon_vals = ds_ref.longitude.isel(time=-1).values if 'time' in ds_ref.longitude.dims else ds_ref.longitude.values
        
        lat_indexer = xr.DataArray(lat_vals, dims=['station'], coords={'station': station_ids})
        lon_indexer = xr.DataArray(lon_vals, dims=['station'], coords={'station': station_ids})
        
        print("   - Interpolating model data to station coordinates...")
        da_mod_stat_aligned = da_mod_aligned.interp(lat=lat_indexer, lon=lon_indexer, method='linear')

        time_index = union_times
        
        info = VARIABLE_INFO.get(var, {})
        unit = info.get('unit', '')
        full_name = info.get('name', var.upper())
        
        ref_vals = da_ref_aligned.values # Shape: (time, station)
        mod_vals = da_mod_stat_aligned.values # Shape: (time, station)
        
        # ==================== 核心修正区 ====================
        if unit == 'K':
            mod_vals = mod_vals - 273.15
            unit = '°C'
        elif unit == 'kg/kg':
            mod_vals = mod_vals * 1000
            unit = 'g/kg'
        # ====================================================
            
        var_out_dir = OUTPUT_DIR / f"{var}_stations"
        var_out_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"   - Generating individual plots for {num_stations} stations...")
        
        valid_station_count = 0
        orig_pre_count, valid_pre_count = 0, 0
        orig_post_count, valid_post_count = 0, 0
        
        mask_pre = time_index < np.datetime64('1979-01-01')
        mask_post = time_index >= np.datetime64('1979-01-01')
        
        valid_station_indices = [] 
        
        for i, stat_id in enumerate(station_ids):
            ts_ref_1d = ref_vals[:, i]
            ts_mod_1d = mod_vals[:, i]
            
            if np.sum(mask_pre) > 0:
                ts_ref_pre = ts_ref_1d[mask_pre]
                ts_mod_pre = ts_mod_1d[mask_pre]
                has_obs_pre = not np.all(np.isnan(ts_ref_pre))
                in_bound_pre = not np.all(np.isnan(ts_mod_pre))
                
                if has_obs_pre:
                    orig_pre_count += 1
                    if in_bound_pre:
                        valid_pre_count += 1

            if np.sum(mask_post) > 0:
                ts_ref_post = ts_ref_1d[mask_post]
                ts_mod_post = ts_mod_1d[mask_post]
                has_obs_post = not np.all(np.isnan(ts_ref_post))
                in_bound_post = not np.all(np.isnan(ts_mod_post))
                
                if has_obs_post:
                    orig_post_count += 1
                    if in_bound_post:
                        valid_post_count += 1

            if np.all(np.isnan(ts_ref_1d)) or np.all(np.isnan(ts_mod_1d)):
                continue
                
            valid_station_count += 1
            valid_station_indices.append(i)
            
            fig_s, ax_s = plt.subplots(figsize=(18, 6))
            
            ax_s.plot(time_index, ts_ref_1d, color='black', linewidth=3.0, alpha=0.4, label=f'Station Obs ({stat_id})')
            ax_s.plot(time_index, ts_mod_1d, color='red', linestyle='--', linewidth=1.5, label='Model Output')
            
            valid_vals = np.concatenate([ts_ref_1d[~np.isnan(ts_ref_1d)], ts_mod_1d[~np.isnan(ts_mod_1d)]])
            if len(valid_vals) > 0:
                v_min, v_max = np.min(valid_vals), np.max(valid_vals)
                v_range = v_max - v_min
                if var == 'pres':
                    buffer_ratio = 0.2 
                else:
                    buffer_ratio = 0.8 
                ax_s.set_ylim(v_min - v_range * buffer_ratio, v_max + v_range * buffer_ratio) 
                
            ax_s.set_title(f'{full_name} Validation - Station {stat_id}', fontsize=20, fontweight='bold', pad=12)
            ax_s.set_xlabel('Year', fontsize=16, labelpad=10)
            ax_s.set_ylabel(f'{full_name} ({unit})', fontsize=16, labelpad=10)
            
            ax_s.tick_params(axis='both', which='major', labelsize=14)
            ax_s.grid(True, linestyle='--', alpha=0.5)
            ax_s.legend(fontsize=14, loc='upper right', frameon=True)
            
            fig_s.autofmt_xdate()
            plt.tight_layout()
            
            out_s_file = var_out_dir / f"Station_{stat_id}_{var}.png"
            plt.savefig(out_s_file, dpi=200, bbox_inches='tight')
            plt.close(fig_s)
            
        print(f"   ✅ Saved {valid_station_count} individual station plots to {var_out_dir.name}/")
        
        print(f"\n   📊 站点分段精细统计 [{var.upper()}]:")
        print(f"      - [整体] 合并总名录站点数: {num_stations}")
        print(f"      - [整体] 至少在某个时期有效并生成图片的站点: {valid_station_count}")
        print(f"      - [1901-1978] 具有实测数据的原始站数: {orig_pre_count} | 落在有效模型区参与计算的站数: {valid_pre_count}")
        print(f"      - [1979-202X] 具有实测数据的原始站数: {orig_post_count} | 落在有效模型区参与计算的站数: {valid_post_count}\n")

        print("   - Calculating and plotting mean time series...")
        
        ref_mean = np.nanmean(ref_vals[:, valid_station_indices], axis=1) 
        mod_mean = np.nanmean(mod_vals[:, valid_station_indices], axis=1)
        
        fig_m, ax_m = plt.subplots(figsize=(20, 8))
        
        ax_m.plot(time_index, ref_mean, color='black', linewidth=4.0, alpha=0.4, label=f'Station Average (N={valid_station_count})')
        ax_m.plot(time_index, mod_mean, color='red', linestyle='--', linewidth=2.5, label='Model Output Average')
        
        valid_mean_vals = np.concatenate([ref_mean[~np.isnan(ref_mean)], mod_mean[~np.isnan(mod_mean)]])
        if len(valid_mean_vals) > 0:
            v_min, v_max = np.min(valid_mean_vals), np.max(valid_mean_vals)
            v_range = v_max - v_min
            if var == 'pres':
                buffer_ratio = 0.2 
            else:
                buffer_ratio = 0.8 
                
            ax_m.set_ylim(v_min - v_range * buffer_ratio, v_max + v_range * buffer_ratio)
            
        ax_m.set_title(f'{full_name} Mean Time Series (Averaged over {valid_station_count} Valid Stations)', 
                     fontsize=24, fontweight='bold', pad=15)
        ax_m.set_xlabel('Year', fontsize=18, labelpad=10)
        ax_m.set_ylabel(f'{full_name} ({unit})', fontsize=18, labelpad=10)
        
        ax_m.tick_params(axis='both', which='major', labelsize=16)
        ax_m.grid(True, linestyle='--', alpha=0.5)
        ax_m.legend(fontsize=18, loc='upper right', frameon=True, shadow=True)
        
        fig_m.autofmt_xdate()
        plt.tight_layout()
        
        out_m_file = OUTPUT_DIR / f'Mean_TimeSeries_Validation_{var}.png'
        plt.savefig(out_m_file, dpi=300, bbox_inches='tight')
        plt.close(fig_m)
        
    print("\n🎉 全部的单站独立曲线图及整体均值图生成完毕！")