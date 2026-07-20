import os
import io
import dask
import numpy as np
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import xarray as xr
import rasterio
from rasterio.windows import from_bounds
import pickle
from pathlib import Path
import math
import pandas as pd
import glob
from scipy.ndimage import zoom

np.random.seed(2022)

DATADIR = Path('./')

lat_range = slice(41.2, 25.7455)
lon_range = slice(72.04, 105.6455)

def load_stat(stat_file):
    mean = {}
    std = {}
    with open(stat_file, "rb") as f:
        pkl = pickle.load(f)
        mean = pkl.get('mean')
        std = pkl.get('std')
        print(mean,std)
    return mean, std

def save_fake_data(data, var, path):
    lat_arr = np.linspace(25.7455, 41.2, 464)[::-1]      
    lon_arr = np.linspace(72.04, 105.6455, 1008) 
    da = xr.DataArray(
        data,
        dims=["lat", "lon"],
        coords={
            "lat": lat_arr,
            "lon": lon_arr
        },
        name=var
    )
    da.to_netcdf(path)
    
def save_nc_data(data_dict, path):
    lat_arr = np.linspace(25.7455, 41.2, 464)[::-1]  # 纬度降序
    lon_arr = np.linspace(72.04, 105.6455, 1008)

    data_vars = {}

    for var_name, var_data in data_dict.items():
        da = xr.DataArray(
            var_data,
            dims=["lat", "lon"],
            coords={
                "lat": lat_arr,
                "lon": lon_arr
            },
            name=var_name
        )
        data_vars[var_name] = da

    ds = xr.Dataset(data_vars)
    ds.to_netcdf(path)

cru_ts_var = ['cld', 'dtr', 'frs', 'pet', 'pre', 'tmn', 'tmp', 'tmx', 'vap', 'wet']

all_cru_data = {}

def load_cru_data():
    for var in cru_ts_var:
        print(var)
        file_path = './data/' + var + '/cru_ts4.08.1901.2023.' + var + '.dat.nc'
        ds = xr.open_dataset(file_path)
        data_sel = ds[var].sel(
            time=slice("1979-01-01", "2023-12-31"),
        )
        # 先判断并转换 timedelta64 数据为数值（天数）
        if np.issubdtype(data_sel.dtype, np.timedelta64):
            # 转成天数浮点数
            data_numeric = data_sel / np.timedelta64(1, 'D')
        else:
            data_numeric = data_sel
        # 定义目标网格的纬度和经度范围
        lat_new = np.linspace(25.7455, 41.2, 464)
        lon_new = np.linspace(72.04, 105.6455, 1008)
        # 插值到新的纬度和经度网格
        data_interp = data_numeric.interp(lat=lat_new, lon=lon_new, method='linear').sortby('lat', ascending=False).values
        print(data_interp.shape) # (540, 464, 1008)
        all_cru_data[var] = data_interp
        ds.close()
    return

load_cru_data()

dem_file = DATADIR / '../GEE_MOD09GQ/NASA_DEM_TP.tif'
dem_file_src = rasterio.open(dem_file)

# 读取并提取数字高程数据
def extract_digital_elevation():
    # 获取窗口
    window = from_bounds(lon_range.start, lat_range.stop, lon_range.stop, lat_range.start, dem_file_src.transform)
    # 读取窗口内的数据
    dem_data = dem_file_src.read(1, window=window)
    # 插值
    h_ratio, w_ratio = 464 / dem_data.shape[0], 1008 / dem_data.shape[1]
    interpolated = zoom(dem_data, (h_ratio, w_ratio), order=1)
    # 转换为NumPy数组
    interpolated = np.array(interpolated)
    print(f"完成数字高程数据提取，形状: {interpolated.shape}") # (464, 1008)
    return interpolated

interpolated = extract_digital_elevation()
digital_elevation_mean, digital_elevation_std = load_stat(DATADIR / "stat/digital_elevation_stats.pkl")
dem_data = interpolated
#dem_data = (interpolated - digital_elevation_mean) / digital_elevation_std
assert dem_data.shape == (464, 1008), f"dem_data shape mismatch: got {dem_data.shape}, expected (1, 464, 1008)"
save_fake_data(dem_data, 'dem', './ncdata/dem.nc')

# 读取tpmfd数据
def load_tpmfd_data(file_path, var):
    if os.path.exists(file_path):
        # 打开.nc文件
        ds = xr.open_dataset(file_path)
        # 使用经纬度范围进行筛选
        data_sel = ds[var].sel(
            longitude=slice(lon_range.start, lon_range.stop), 
            latitude=slice(lat_range.start, lat_range.stop)
        )
        data_array = data_sel.values
        print(data_array.shape) #(464, 1008)
        ds.close()
        return data_array
    else:
        print(f"文件不存在: {file_path}")
        return None
    
#cru_mean, cru_std = load_stat(DATADIR / "stat/cru_dem_2_tpmfd/cru_stats.pkl")
#tpmfd_mean, tpmfd_std = load_stat(DATADIR / "stat/cru_dem_2_tpmfd/tpmfd_stats.pkl")

def fetch_dataset(cursor_time):
    global dem_data
     # load weather data
    step = (cursor_time.year - 1979) * 12 + cursor_time.month
    start = cursor_time.strftime('%Y-%m-%d %H:%M:%S')
    print(f'Step {step} |  {start} ')
      
    tpmfd_var = ['temp', 'shum', 'pres', 'prcp']
    tpmfd_data = {}
    for var in tpmfd_var:
        tpmfd_data[var] = load_tpmfd_data('../TPMFD/TPMFD/' + var + '/monthly/tpmfd_' + var + '_m_' + str(cursor_time.year) + str(cursor_time.month).zfill(2) + '.nc', var)
        
    # time-dependent features
    #time_features = []
    #for t in range(time_steps):
    cru_data = {}
    for var in cru_ts_var:
        cru_data[var] = all_cru_data[var][step - 1] 
        #cru_data[var] = (cru_data[var] - cru_mean[var]) / cru_std[var] 
    save_nc_data(cru_data, './ncdata/cru/cru_m_' + str(cursor_time.year) + str(cursor_time.month).zfill(2) + '.nc')
    #for var in tpmfd_var:
        #tpmfd_data[var] = (tpmfd_data[var] - tpmfd_mean[var]) / tpmfd_std[var]
    save_nc_data(tpmfd_data, './ncdata/tpmfd/tpmfd_m_' + str(cursor_time.year) + str(cursor_time.month).zfill(2) + '.nc')
    
    '''
    assert cru_data.shape == (10, 464, 1008), f"cru_data shape mismatch: got {cru_data.shape}, expected (10, 464, 1008)"
    assert tpmfd_data.shape == (2, 464, 1008), f"tpmfd_data shape mismatch: got {tpmfd_data.shape}, expected (2, 464, 1008)"

    dem_data = np.expand_dims(dem_data, axis=0)
    X = np.concatenate((cru_data, dem_data), axis=0)
    '''

def dump_dataset():
    start_year = 1979
    end_year = 2023

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            cursor_time = datetime(year, month, 1, 0, 0)
            fetch_dataset(cursor_time)

if __name__ == "__main__":
    dump_dataset()
    print("All data saved to WebDataset tar files.")
