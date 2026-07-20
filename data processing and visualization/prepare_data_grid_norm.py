import argparse
import glob
import xarray as xr
import numpy as np
import rasterio
from pathlib import Path
import pickle

cru_ts_var = ['cld', 'dtr', 'frs', 'pet', 'pre', 'tmn', 'tmp', 'tmx', 'vap', 'wet']
lat_range = slice(41.2, 25.7455)
lon_range = slice(72.04, 105.6455)

def load_cru_data(var):
    file_path = './data/' + var + '/cru_ts4.08.1901.2023.' + var + '.dat.nc'
    ds = xr.open_dataset(file_path)
    return ds
                                     
def calculate_cru_statistics():
    Mean = {}
    Std = {}
        
    for var in cru_ts_var:
        print(var)
        ds = load_cru_data(var)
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
        Mean[var] = np.mean(data_interp, axis=0)
        Std[var] = np.std(data_interp, axis=0)
        print('mean: ', Mean[var].shape, '    std: ', Std[var].shape)
    return Mean, Std

tpmfd_var = ['temp', 'shum', 'pres','prcp']

def load_tpmfd_data(var):
    data = []
    file_dir = '../TPMFD/TPMFD/' + var + '/monthly/'
    file_dir = Path(file_dir)
    for file in glob.glob(str(file_dir / "**/*.nc"), recursive=True):  
        ds = xr.open_dataset(file)
        data.append(ds)  
    return data
    
def calculate_tpmfd_statistics():
    Mean = {}
    Std = {}
        
    for var in tpmfd_var:
        print(var)
        data = load_tpmfd_data(var)
        all_var_values = []
        for dataset in data:
            data_array = dataset[var].sel(
                longitude=slice(lon_range.start, lon_range.stop), 
                latitude=slice(lat_range.start, lat_range.stop)
            ).values
            all_var_values.append(data_array)
            
        combined = np.array(all_var_values)
        print(combined.shape)
        Mean[var] = np.mean(combined, axis=0)
        Std[var] = np.std(combined, axis=0)
        print('mean: ', Mean[var].shape, '    std: ', Std[var].shape)
    return Mean, Std    

def main(operation):
    if operation == 'calculate_cru':
        Mean, Std = calculate_cru_statistics()
        with open('./stat/cru_dem_2_tpmfd_grid_norm/cru_stats.pkl', 'wb') as f:
            pickle.dump({'mean': Mean, 'std': Std}, f)
        print("Saved cru statistics to ./stat/cru_dem_2_tpmfd_grid_norm/cru_stats.pkl")
    elif operation == 'calculate_tpmfd':
        Mean, Std = calculate_tpmfd_statistics()
        with open('./stat/cru_dem_2_tpmfd_grid_norm/tpmfd_stats.pkl', 'wb') as f:
            pickle.dump({'mean': Mean, 'std': Std}, f)
        print("Saved tpmfd statistics to ./stat/cru_dem_2_tpmfd_grid_norm/tpmfd_stats.pkl")
    else:
        print("Invalid operation. Please choose 'calculate_cru', or 'calculate_tpmfd'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Process some data.')
    parser.add_argument('--operation', type=str, required=True, 
                        choices=['calculate_cru', 'calculate_tpmfd'], 
                        help='操作类型:计算cru、计算tpmfd')    

    args = parser.parse_args()
    
    main(args.operation)  # 调用主函数
