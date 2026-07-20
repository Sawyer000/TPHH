import xarray as xr
import numpy as np
import pandas as pd

def append_shum_to_cru_source():
    cru_source_file = 'cru_ts4.08.1901.2023.tmp.dat_startofmonth.nc'
    cru_vap_file = 'cru_ts4.08.1901.2023.vap.dat_startofmonth.nc'
    era5_sp_file = 'ERA5-land_1979-2026_TP_with_shum.nc'
    output_file = 'cru_ts4.08.1979-2023.tmp_shum_combined.nc'

    ratio_epsilon = 18.0 / 29.0 
    print(">>> 正在加载源文件并准备合并...")

    try:
        ds_source = xr.open_dataset(cru_source_file)
        ds_vap = xr.open_dataset(cru_vap_file)
        ds_era5 = xr.open_dataset(era5_sp_file)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return

    if 'latitude' in ds_era5.coords:
        ds_era5 = ds_era5.rename({'latitude': 'lat', 'longitude': 'lon'})

    start_time = max(ds_source.time[0], ds_era5.time[0])
    end_time = min(ds_source.time[-1], ds_era5.time[-1])
    print(f"对齐时间范围: {start_time.dt.strftime('%Y-%m').values} 到 {end_time.dt.strftime('%Y-%m').values}")
    
    ds_source = ds_source.sel(time=slice(start_time, end_time))
    ds_vap = ds_vap.sel(time=slice(start_time, end_time))
    ds_era5 = ds_era5.sel(time=slice(start_time, end_time))

    print("正在进行比湿计算...")
    sp_interp = ds_era5['sp'].interp_like(ds_source['tmp'], method='linear')
    vap_pa = ds_vap['vap'] * 100.0  # hPa -> Pa
    sp_pa = sp_interp              # 已是 Pa
    
    mr = ratio_epsilon * vap_pa / (sp_pa - vap_pa)
    shum_vals = (mr / (1 + mr)) * 1000.0  # 转换为 g/kg

    ds_source['shum'] = (('time', 'lat', 'lon'), shum_vals.values)
    ds_source['shum'].attrs = {
        'long_name': 'Specific Humidity derived from CRU VAP and ERA5-Land SP',
        'units': 'g/kg',
        'formula': 'MR=(18/29)*VAP/(P-VAP); shum=MR/(1+MR)'
    }

    print(f"正在保存新文件: {output_file}")
    encoding = {var: {'zlib': True, 'complevel': 5} for var in ds_source.data_vars}
    ds_source.to_netcdf(output_file, encoding=encoding)

    print(">>> ✅ 已成功将 shum 添加到源文件并保存。")

if __name__ == "__main__":
    append_shum_to_cru_source()