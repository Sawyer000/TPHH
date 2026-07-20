# create_ensemble_mean.py

import xarray as xr
import os
from pathlib import Path

# --- 1. 配置部分 ---

# !! 修改为您存放9个fold输出结果的文件夹路径 !!
model_name = 'cru_2_tpmfd_3var_grid_norm_V2.1'
INPUT_DIR = './1901-1978/' + model_name

# 定义9个fold的文件名格式
# a. 假设文件名是 tpmfd_1901-1978_1.nc, tpmfd_1901-1978_2.nc, ...
file_pattern = 'tpmfd_1901-1978_{k}.nc'
input_files = [os.path.join(INPUT_DIR, file_pattern.format(k=k)) for k in range(1, 10)]

# b. 另一种方式：自动查找文件夹下的所有匹配文件
# from glob import glob
# input_files = sorted(glob(os.path.join(INPUT_DIR, 'tpmfd_1901-1978_*.nc')))


# 定义输出的“集成平均”文件名
OUTPUT_FILE = os.path.join(INPUT_DIR, 'reconstructed_1901-1978_ensemble_mean_' + model_name + '.nc')


# --- 2. 计算与保存 ---
def create_ensemble_mean():
    """
    读取多个NetCDF文件，计算沿fold维度的平均值，并保存。
    """
    print("🔹 Starting to create ensemble mean...")
    
    # 检查文件是否存在
    existing_files = [f for f in input_files if os.path.exists(f)]
    if len(existing_files) == 0:
        print("❌ Error: No input files found. Please check your INPUT_DIR and file_pattern.")
        return
        
    print(f"Found {len(existing_files)} files to process.")

    try:
        # 使用 xarray.open_mfdataset 一次性打开所有文件
        # xarray会自动将它们堆叠起来，并创建一个新的维度（默认为'concat_dim'）
        print("Loading multiple files into a single dataset...")
        ds_mf = xr.open_mfdataset(existing_files, combine='nested', concat_dim='fold')
        
        # 沿新的 'fold' 维度计算平均值
        print("Calculating mean across all folds...")
        ensemble_mean_ds = ds_mf.mean(dim='fold')
        
        # (可选) 计算标准差，以衡量不确定性
        # ensemble_std_ds = ds_mf.std(dim='fold')

        # 为输出文件添加描述信息
        ensemble_mean_ds.attrs['description'] = f'Ensemble mean calculated from {len(existing_files)} cross-validation folds.'
        
        # 保存结果
        print(f"Saving ensemble mean to: {OUTPUT_FILE}")
        ensemble_mean_ds.to_netcdf(OUTPUT_FILE)
        
        print("\n✅ Ensemble mean file created successfully!")

    except Exception as e:
        print(f"\n❌ An error occurred: {e}")

if __name__ == '__main__':
    create_ensemble_mean()
