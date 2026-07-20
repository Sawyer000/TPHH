import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import xarray as xr
import os
from tqdm import tqdm
from datetime import datetime

model_name = 'cru_2_tpmfd_3var_grid_norm_V2.1'
OUTPUT_ROOT = '../GEE_MOD09GQ/build_model/tibetnet/' + model_name
FILE_PATTERN = "out_{}.nc"

# 2. 输出文件路径
RESULT_SAVE_PATH = 'ESSD_OOF/ESSD_OOF_1979_2023_' + model_name + '.nc'

# ================= 第一步：复现年份划分逻辑 =================
def get_kfold_years():
    start_year = 1979
    end_year = 2023
    
    # 模拟构建 year_array (540个月)
    year_list = []
    for year in range(start_year, end_year + 1):
        for month in range(1, 13):
            year_list.append(year)
    year_array = np.array(year_list)
    
    # 模拟数据 (X_array 只需要长度对即可，用来做索引)
    X_mock = np.zeros((len(year_array), 1)) 
    
    # ======== 核心：打乱年份逻辑 (完全复刻原代码) ========
    unique_years = np.unique(year_array) # 45 年
    rng = np.random.default_rng(seed=42) # 【关键】随机种子必须一致
    shuffled_years = rng.permutation(unique_years)
    
    shuffled_group_map = {year: i for i, year in enumerate(shuffled_years)}
    shuffled_groups = np.array([shuffled_group_map[y] for y in year_array])
    
    gkf = GroupKFold(n_splits=9)
    
    fold_year_map = {}
    
    # 只需要获取 test_index 对应的年份
    for fold, (train_index, test_index) in enumerate(gkf.split(X_mock, X_mock, groups=shuffled_groups)):
        # 获取当前Fold的测试年份
        test_years = sorted(list(set(year_array[test_index])))
        fold_id = fold + 1
        fold_year_map[fold_id] = test_years
        print(f"Fold {fold_id} Test Years: {test_years}")
        
    return fold_year_map

# ================= 第二步：拼接数据 =================
def stitch_oof_results():
    # 1. 获取映射关系
    print(">>> Re-generating K-Fold Split Map...")
    fold_map = get_kfold_years()
    all_datasets = []
    
    print("\n>>> Starting Stitching...")
    # 遍历 9 个 Fold
    for fold_id in range(1, 10):
        test_years = fold_map[fold_id]
        
        fold_dir = os.path.join(OUTPUT_ROOT, f"{fold_id}", "compare") 
        
        print(f"Processing Fold {fold_id} (Years: {test_years})...")
        
        # 遍历这5年对应的 60 个月 (out_0.nc -> out_59.nc)
        for i in range(60): 
            year_idx = i // 12
            month_idx = i % 12
            
            if year_idx >= len(test_years):
                print(f"Warning: Index {i} exceeds test years count. Skipping.")
                continue
                
            current_year = test_years[year_idx]
            current_month = month_idx + 1
            
            # 构造文件名
            filename = FILE_PATTERN.format(i)
            file_path = os.path.join(fold_dir, filename)
                        
            if not os.path.exists(file_path):
                print(f"Error: File not found: {file_path}")
                # 这里可以抛出异常或者放一个空占位符，视情况而定
                continue
            
            # 读取 NC 文件
            try:
                ds = xr.open_dataset(file_path)
                
                # 【关键】给数据加上正确的时间坐标
                # 你的 out_i.nc 可能没有时间维，或者时间维是错的
                # 我们强制赋予它正确的时间
                dt = datetime(current_year, current_month, 1)
                
                # 假设 ds 里主要的变量叫 'VPD' 或者 'prediction'
                # 我们给它扩展一个 time 维度
                if 'time' not in ds.coords:
                    ds = ds.expand_dims('time')
                    
                ds = ds.assign_coords(time=[dt])
                
                all_datasets.append(ds)
                
            except Exception as e:
                print(f"Failed to read {file_path}: {e}")

    if not all_datasets:
        print("No datasets loaded!")
        return

    print(">>> Concatenating all files...")
    # 按时间维度合并
    # xr.concat 会自动对齐 lat/lon，并沿着 time 拼接
    combined_ds = xr.concat(all_datasets, dim='time')
    
    # 这一步很重要：按时间排序
    # 因为 GroupKFold 是乱序的，拼接出来的结果时间也是乱的 (比如先拼了1985，再拼了1980)
    print(">>> Sorting by time...")
    combined_ds = combined_ds.sortby('time')
    
    # 检查是否完整覆盖 1979-2023
    print(f"Start Time: {combined_ds.time.values[0]}")
    print(f"End Time:   {combined_ds.time.values[-1]}")
    expected_months = (2023 - 1979 + 1) * 12
    actual_months = len(combined_ds.time)
    print(f"Total Months: {actual_months} (Expected: {expected_months})")
    
    if actual_months != expected_months:
        print("WARNING: Missing some months!")
    
    # 保存
    print(f">>> Saving to {RESULT_SAVE_PATH}...")
    combined_ds.to_netcdf(RESULT_SAVE_PATH)
    print("Done!")

if __name__ == "__main__":
    stitch_oof_results()