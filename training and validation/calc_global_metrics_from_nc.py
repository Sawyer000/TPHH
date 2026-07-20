import os
import glob
import numpy as np
import xarray as xr
import pandas as pd

# ---------------- 配置参数 ----------------
folds = range(1, 10)  # 处理 kfold 1 到 9
tpmfd_vars = ['temp', 'shum', 'pres']
mask_path = '../cru_ts_408/tp_mask.npy'
base_dir = './build_model/tibetnet/'
model_name = 'cru_2_tpmfd_3var_grid_norm_V2.1' # 请替换为您代码中实际的 args.model_name
output_dir = os.path.join(base_dir, model_name)

# ---------------- 加载掩膜 ----------------
try:
    tp_mask = np.load(mask_path).astype(bool)
    print(f"✅ Mask loaded successfully. Points within mask: {tp_mask.sum()}")
except FileNotFoundError:
    print(f"⚠️ Mask '{mask_path}' not found! Calculating for the entire area.")
    tp_mask = np.ones((464, 1008), dtype=bool)

# ---------------- 结果存储 ----------------
all_results = [] # 用于存储每个 Fold 的结果

# 新增：用于存储所有 Fold 的全局累加数据
global_S = {var: [] for var in tpmfd_vars}
global_O = {var: [] for var in tpmfd_vars}

for kfold in folds:
    print(f"\n🚀 Processing Fold {kfold}...")
    fold_dir = os.path.join(base_dir, f"{model_name}/{kfold}", "compare/")
    print(fold_dir)
    
    # 获取所有的 y_*.nc 文件，并确认数量
    y_files = sorted(glob.glob(os.path.join(fold_dir, 'y_*.nc')))
    out_files = sorted(glob.glob(os.path.join(fold_dir, 'out_*.nc')))

    if not y_files or len(y_files) != len(out_files):
        print(f"❌ Error in Fold {kfold}: Inconsistent or missing .nc files.")
        continue
        
    # 为当前 fold 的每个变量初始化存储大列表
    all_S_fold = {var: [] for var in tpmfd_vars}
    all_O_fold = {var: [] for var in tpmfd_vars}
    
    # 逐个读取时间步的 .nc 文件
    for y_f, out_f in zip(y_files, out_files):
        ds_y = xr.open_dataset(y_f)
        ds_out = xr.open_dataset(out_f)
        
        for var in tpmfd_vars:
            # 提取二维数据 (464, 1008)
            y_val = ds_y[var].values
            out_val = ds_out[var].values
            
            if var == 'shum':
                y_val = y_val * 1000.0
                out_val = out_val * 1000.0
            
            # 仅提取掩膜 (Mask) 内部的有效像元，变为一维向量
            y_masked = y_val[tp_mask]
            out_masked = out_val[tp_mask]
            
            # 追加到当前 fold 的列表中
            all_O_fold[var].append(y_masked)
            all_S_fold[var].append(out_masked)
            
        ds_y.close()
        ds_out.close()
        
    # 计算当前 Fold 的独立指标，并将数据累加到全局池中
    for var in tpmfd_vars:
        S_flat = np.concatenate(all_S_fold[var])
        O_flat = np.concatenate(all_O_fold[var])
        
        # 将当前 Fold 的一维数组追加到全局列表中
        global_S[var].append(S_flat)
        global_O[var].append(O_flat)
        
        S_mean = np.mean(S_flat)
        O_mean = np.mean(O_flat)
        
        # 1. RMSE
        rmse = np.sqrt(np.mean((S_flat - O_flat)**2))

        # 2. MAE
        mae = np.mean(np.abs(S_flat - O_flat))
        
        # 3. R2 (Decision Coefficient)
        numerator_r2 = np.sum((S_flat - S_mean) * (O_flat - O_mean))
        denominator_r2 = np.sqrt(np.sum((S_flat - S_mean)**2)) * np.sqrt(np.sum((O_flat - O_mean)**2))
        r2 = (numerator_r2 / (denominator_r2 + 1e-6))**2
        
        # 4. IOA (Index of Agreement)
        numerator_ioa = np.sum((S_flat - O_flat)**2)
        denominator_ioa = np.sum((np.abs(S_flat - O_mean) + np.abs(O_flat - O_mean))**2)
        ioa = 1 - (numerator_ioa / (denominator_ioa + 1e-6))
        
        # 记录结果
        all_results.append({
            'Fold': kfold,
            'Variable': var,
            'RMSE': rmse,
            'R2': r2,
            'MAE': mae,
            'IOA': ioa
        })

# ---------------- 计算全 Fold (Global) 评估指标 ----------------
global_results = []
print("\n" + "="*80)
print("🌍 Calculating Global Metrics Across All Folds...")
print("="*80)

for var in tpmfd_vars:
    # 拼接所有 9 个 Fold 的数据形成极其巨大的全局一维数组
    S_global_flat = np.concatenate(global_S[var])
    O_global_flat = np.concatenate(global_O[var])
    
    S_global_mean = np.mean(S_global_flat)
    O_global_mean = np.mean(O_global_flat)
    
    global_rmse = np.sqrt(np.mean((S_global_flat - O_global_flat)**2))
    global_mae = np.mean(np.abs(S_global_flat - O_global_flat))
    
    num_r2 = np.sum((S_global_flat - S_global_mean) * (O_global_flat - O_global_mean))
    den_r2 = np.sqrt(np.sum((S_global_flat - S_global_mean)**2)) * np.sqrt(np.sum((O_global_flat - O_global_mean)**2))
    global_r2 = (num_r2 / (den_r2 + 1e-6))**2
    
    num_ioa = np.sum((S_global_flat - O_global_flat)**2)
    den_ioa = np.sum((np.abs(S_global_flat - S_global_mean) + np.abs(O_global_flat - O_global_mean))**2)
    global_ioa = 1 - (num_ioa / (den_ioa + 1e-6))
    
    global_results.append({
        'Variable': var,
        'Global_RMSE': global_rmse,
        'Global_R2': global_r2,
        'Global_MAE': global_mae,
        'Global_IOA': global_ioa
    })

# ---------------- 统计并打印、保存表格 ----------------
if not all_results:
    print("\n🚨 错误：未处理任何数据。请检查文件路径或文件是否存在。")
else:
    # ==== 处理并保存每个 Fold 的独立表格 ====
    df = pd.DataFrame(all_results)

    # 2. 使用 melt 和 pivot_table 将竖表转换为直观的宽表
    df_melt = df.melt(id_vars=['Fold', 'Variable'], 
                      value_vars=['RMSE', 'R2', 'MAE', 'IOA'], 
                      var_name='Metric', value_name='Value')
    df_pivot = df_melt.pivot_table(index=['Variable', 'Metric'], 
                                   columns='Fold', values='Value').reset_index()
    
    # 3. 重命名列名，使其显示为 Fold 1, Fold 2 ... 
    fold_cols = [f'Fold {i}' for i in df['Fold'].unique()]
    df_pivot.columns = ['Variable', 'Metric'] + fold_cols

    print("\n📊 9-Fold Cross Validation Results (Per Fold):")
    print(df_pivot.to_markdown(index=False, floatfmt=".4f"))
    
    fold_output_path = os.path.join(output_dir, model_name + '_per_fold_4metrics.xlsx')
    df_pivot.to_excel(fold_output_path, index=False)
    print(f"\n✅ 各 Fold 指标表格已保存至: '{fold_output_path}'")

    # ==== 处理并保存全局全 Fold 表格 ====
    df_global = pd.DataFrame(global_results)
    
    print("\n" + "-"*80)
    print("🌟 Global Metrics (All Folds Combined):")
    print(df_global.to_markdown(index=False, floatfmt=".4f"))
    print("-"*80)
    
    global_output_path = os.path.join(output_dir, model_name + '_global_4_metrics.xlsx')
    df_global.to_excel(global_output_path, index=False)
    print(f"\n✅ 全局指标表格已保存至: '{global_output_path}'")