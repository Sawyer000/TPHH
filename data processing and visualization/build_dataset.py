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
#build_dataset_name = "cru_dem_2_no_tmn-tmp-tmx_tpmfd_3var_grid_norm/"
build_dataset_name = "cru_dem_2_no_wet_tpmfd_3var_grid_norm/"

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

def write_dataset(writer, X, Y, key):
    sample = {}
    sample_x = X
    sample_y = Y
    sample["x.npy"] = numpy_to_bytes(sample_x)
    sample["y.npy"] = numpy_to_bytes(sample_y)
    # __key__ 用于给样本一个唯一标识（可选）
    sample["__key__"] = key
    writer.write(sample)
    
cru_mean, cru_std = load_stat(str(DATADIR) + "/stat/" + magic + "cru_stats.pkl")
tpmfd_mean, tpmfd_std = load_stat(str(DATADIR) + "/stat/" + magic + "tpmfd_stats.pkl")
digital_elevation_mean, digital_elevation_std = load_stat(str(DATADIR) + "/stat/digital_elevation_stats.pkl")
dem_data = xr.open_dataset('ncdata/dem.nc')['dem'].values
dem_data = (dem_data - digital_elevation_mean) / digital_elevation_std
assert dem_data.shape == (464, 1008), f"dem_data shape mismatch: got {dem_data.shape}, expected (1, 464, 1008)"
dem_data = np.expand_dims(dem_data, axis=0)

def fetch_dataset(cursor_time):
    global dem_data
     # load weather data
    step = (cursor_time.year - 1979) * 12 + cursor_time.month
    start = cursor_time.strftime('%Y-%m-%d %H:%M:%S')
    print(f'Step {step} |  {start} ')
    
    #cru_ts_var = ['cld', 'dtr', 'frs', 'pet', 'pre', 'tmn', 'tmp', 'tmx', 'vap', 'wet']
    cru_ts_var = ['cld', 'dtr', 'frs', 'pet', 'pre', 'tmn', 'tmp', 'tmx', 'vap']
    cru_data = read_all_variables_to_numpy('./ncdata/cru/cru_m_' + str(cursor_time.year) + str(cursor_time.month).zfill(2) + '.nc')
    tpmfd_var = ['temp', 'shum', 'pres']
    tpmfd_data = read_all_variables_to_numpy('./ncdata/tpmfd/tpmfd_m_' + str(cursor_time.year) + str(cursor_time.month).zfill(2) + '.nc')
        
    # time-dependent features
    #time_features = []
    #for t in range(time_steps):
    cru_arrays = []
    tpmfd_arrays = []
    for var in cru_ts_var:
        cru_data[var] = (cru_data[var] - cru_mean[var]) / cru_std[var]
        cru_arrays.append(cru_data[var])
    for var in tpmfd_var:
        tpmfd_data[var] = (tpmfd_data[var] - tpmfd_mean[var]) / tpmfd_std[var]
        tpmfd_arrays.append(tpmfd_data[var])
        
    cru_combined_array = np.stack(cru_arrays, axis=0)
    tpmfd_combined_array = np.stack(tpmfd_arrays, axis=0)
    #assert cru_combined_array.shape == (10, 464, 1008), f"cru_combined_array shape mismatch: got {cru_combined_array.shape}, expected (10, 464, 1008)"
    assert tpmfd_combined_array.shape == (3, 464, 1008), f"tpmfd_combined_array shape mismatch: got {tpmfd_combined_array.shape}, expected (3, 464, 1008)"

    X = np.concatenate((cru_combined_array, dem_data), axis=0)
    return X, tpmfd_combined_array, f"{step:06d}__{cursor_time.year:04d}"

def dump_dataset():
    start_year = 1979
    end_year = 2023
    X_list = []
    Y_list = [] 
    Key_list = []
    year_list = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            cursor_time = datetime(year, month, 1, 0, 0)
            X, Y, key = fetch_dataset(cursor_time)
            X_list.append(X)
            Y_list.append(Y)
            Key_list.append(key)
            year_list.append(year)
    # 数据堆叠
    X_array = np.stack(X_list, axis=0)  # 形状: (540, 11, 464, 1008)
    Y_array = np.stack(Y_list, axis=0)  # 形状: (540, 3, 464, 1008)
    Key_array = np.stack(Key_list, axis=0)  # 形状: (540, 1)
    year_array = np.array(year_list)        # shape: (540,)
    # ======== 打乱年份顺序 ========
    unique_years = np.unique(year_array)  # 45 年
    rng = np.random.default_rng(seed=42)  # 推荐使用 numpy 的生成器
    shuffled_years = rng.permutation(unique_years)
    # 构建打乱后的 group 标签映射
    shuffled_group_map = {year: i for i, year in enumerate(shuffled_years)}
    shuffled_groups = np.array([shuffled_group_map[y] for y in year_array])  # 每条样本对应其“打乱后的组编号”
    # 交叉验证划分
    gkf = GroupKFold(n_splits=9)
    for fold, (train_index, test_index) in enumerate(gkf.split(X_array, Y_array, groups=shuffled_groups)):
        
        train_years = sorted(set(year_array[train_index]))
        test_years = sorted(set(year_array[test_index]))
        print(f"Fold {fold + 1}:")
        #print(f"  Train years: {train_years}")
        print(f"  Test years:  {test_years}")
        #print(f"  Test years:  {test_index}")
        continue
        X_train, X_test = X_array[train_index], X_array[test_index]
        Y_train, Y_test = Y_array[train_index], Y_array[test_index]
        Key_train, Key_test = Key_array[train_index], Key_array[test_index]
        print(f"  训练集形状: X_train: {X_train.shape}, Y_train: {Y_train.shape}")
        print(f"  验证集形状: X_test: {X_test.shape}, Y_test: {Y_test.shape}")
        print('write webdataset')
        kpath = "build_dataset/" + build_dataset_name + str(fold+1) + "/"
        if not os.path.exists(kpath):
            os.mkdir(kpath)
            
        writer_train = wds.ShardWriter(kpath + "train-%04d.tar", maxcount=100)
        writer_test = wds.ShardWriter(kpath + "test-%04d.tar", maxcount=100)
        for i in range(X_train.shape[0]):
            write_dataset(writer_train, X_train[i], Y_train[i], Key_train[i])
        for i in range(X_test.shape[0]):
            write_dataset(writer_test, X_test[i], Y_test[i], Key_test[i])
        writer_train.close()
        writer_test.close()

if __name__ == "__main__":
    dump_dataset()
    print("All data saved to WebDataset tar files.")
