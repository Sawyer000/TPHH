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
import webdataset as wds
import glob
from scipy.ndimage import zoom
from sklearn.model_selection import KFold, GroupKFold

np.random.seed(2022)

DATADIR = Path('./')

magic = "cru_dem_2_tpmfd_grid_norm/"
build_dataset_name = "build_dataset/cru_dem_grid_norm_1901-1978/"
writer = wds.ShardWriter(build_dataset_name + "test-%04d.tar", maxcount=100)

# 定义将 NumPy 数组转换为字节的函数
def numpy_to_bytes(array):
    buffer = io.BytesIO()
    np.save(buffer, array)
    buffer.seek(0)
    return buffer.read()

def load_stat(stat_file):
    mean = {}
    std = {}
    with open(stat_file, "rb") as f:
        pkl = pickle.load(f)
        mean = pkl.get('mean')
        std = pkl.get('std')
        print(mean,std)
    return mean, std
    
def read_all_variables_to_numpy(file_path):
    ds = xr.open_dataset(file_path)
    
    data_dict = {}
    
    for var_name in ds.data_vars:
        data_array = ds[var_name].values  
        data_dict[var_name] = data_array
    
    return data_dict

def write_dataset(writer, X, key):
    sample = {}
    sample_x = X
    sample["x.npy"] = numpy_to_bytes(sample_x)
    # __key__ 用于给样本一个唯一标识（可选）
    sample["__key__"] = key
    writer.write(sample)
    
cru_mean, cru_std = load_stat(str(DATADIR) + "/stat/" + magic + "cru_stats.pkl")
digital_elevation_mean, digital_elevation_std = load_stat(str(DATADIR) + "/stat/digital_elevation_stats.pkl")
dem_data = xr.open_dataset('ncdata/dem.nc')['dem'].values
dem_data = (dem_data - digital_elevation_mean) / digital_elevation_std
assert dem_data.shape == (464, 1008), f"dem_data shape mismatch: got {dem_data.shape}, expected (1, 464, 1008)"
dem_data = np.expand_dims(dem_data, axis=0)

def fetch_dataset(cursor_time):
    global dem_data
    step = (cursor_time.year - 1901) * 12 + cursor_time.month
    start = cursor_time.strftime('%Y-%m-%d %H:%M:%S')
    print(f'Step {step} |  {start} ')
    
    cru_ts_var = ['cld', 'dtr', 'frs', 'pet', 'pre', 'tmn', 'tmp', 'tmx', 'vap', 'wet']
    cru_data = read_all_variables_to_numpy('./ncdata/cru_1901-2023/cru_m_' + str(cursor_time.year) + str(cursor_time.month).zfill(2) + '.nc')
        
    # time-dependent features
    #time_features = []
    #for t in range(time_steps):
    cru_arrays = []
    for var in cru_ts_var:
        cru_data[var] = (cru_data[var] - cru_mean[var]) / cru_std[var]
        cru_arrays.append(cru_data[var])
        
    cru_combined_array = np.stack(cru_arrays, axis=0)
    assert cru_combined_array.shape == (10, 464, 1008), f"cru_combined_array shape mismatch: got {cru_combined_array.shape}, expected (10, 464, 1008)"

    X = np.concatenate((cru_combined_array, dem_data), axis=0)
    return X, f"{step:06d}__{cursor_time.year:04d}"

def dump_dataset():
    start_year = 1901
    end_year = 1978
    X_list = []
    Key_list = []
    year_list = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            cursor_time = datetime(year, month, 1, 0, 0)
            X, key = fetch_dataset(cursor_time)
            X_list.append(X)
            Key_list.append(key)
            year_list.append(year)
    # 数据堆叠
    X_array = np.stack(X_list, axis=0)
    Key_array = np.stack(Key_list, axis=0)
    year_array = np.array(year_list)
    
    print('write webdataset')
    for i in range(X_array.shape[0]):
        write_dataset(writer, X_array[i], Key_array[i])
        
if __name__ == "__main__":
    dump_dataset()
    writer.close()
    print("All data saved to WebDataset tar files.")
