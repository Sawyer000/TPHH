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
            time=slice("1901-01-01", "2023-12-31"),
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

def fetch_dataset(cursor_time):
    global dem_data
     # load weather data
    step = (cursor_time.year - 1901) * 12 + cursor_time.month
    start = cursor_time.strftime('%Y-%m-%d %H:%M:%S')
    print(f'Step {step} |  {start} ')
        
    # time-dependent features
    #time_features = []
    #for t in range(time_steps):
    cru_data = {}
    for var in cru_ts_var:
        cru_data[var] = all_cru_data[var][step - 1] 
        #cru_data[var] = (cru_data[var] - cru_mean[var]) / cru_std[var] 
    save_nc_data(cru_data, './ncdata/cru_1901-2023/cru_m_' + str(cursor_time.year) + str(cursor_time.month).zfill(2) + '.nc')

def dump_dataset():
    start_year = 1901
    end_year = 2023

    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            cursor_time = datetime(year, month, 1, 0, 0)
            fetch_dataset(cursor_time)

if __name__ == "__main__":
    dump_dataset()
    print("All data saved to WebDataset tar files.")
