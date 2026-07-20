import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
import numpy as np
import os
from pathlib import Path
import geopandas as gpd
import regionmask

# --- 1. 配置部分 ---
BASE_DIR = '../../GEE_MOD09GQ/build_model/tibetnet/cru_dem_2_tpmfd_3var_grid_norm_V2.1/'
# 将输出重定向到一个新的文件夹，并指定最终的文件名
OUTPUT_FILENAME = 'figure_4_2_NEW_SUMMARY_PLOT.png'
SHP_PATH = '../TPBoundary_HF/TPBoundary_HF.shp'

VARIABLES_TO_PLOT = ['temp', 'shum', 'pres']
VARIABLE_INFO = {
    'temp': {'name': 'Temperature', 'unit': '°C'},
    'shum': {'name': 'Specific Humidity', 'unit': 'g/Kg'},
    'pres': {'name': 'Pressure', 'unit': 'hPa'}
}

# --- 2. 核心功能函数 ---

def get_tp_mask(ds_template, shp_path):
    """
    使用 Xarray 方式生成掩膜 (已验证的稳健版本)。
    """
    print(f"🔹 Preparing Spatial Mask from: {shp_path}")
    try:
        gdf = gpd.read_file(shp_path)
        if gdf.crs != 'EPSG:4326':
            gdf = gdf.to_crs('EPSG:4326')
            
        tp_region = regionmask.Regions(gdf.geometry, name='Tibetan Plateau')
        
        # 自动检测经纬度名称
        lat_name = 'lat' if 'lat' in ds_template.coords else 'latitude'
        lon_name = 'lon' if 'lon' in ds_template.coords else 'longitude'
        
        # 返回 DataArray (包含坐标信息)，Xarray 会自动处理对齐
        mask = tp_region.mask(ds_template[lon_name], ds_template[lat_name])
        return ~np.isnan(mask)
    except Exception as e:
        print(f"❌ Error creating mask: {e}")
        return None

def load_all_data():
    """
    加载所有k-fold和test_idx的真值和预测值，应用掩膜，并整理成DataFrame。
    """
    print("🔹 Loading all validation data... This may take a while.")
    
    data_frames = {var: [] for var in VARIABLES_TO_PLOT}
    
    # 缓存掩膜
    spatial_mask = None 
    mask_initialized = False

    for kfold_idx in range(1, 10):
        print(f"  - Processing K-Fold {kfold_idx}/9")
        for test_idx in range(60):
            # 构造文件路径
            gt_path = os.path.join(BASE_DIR + str(kfold_idx), f'compare/y_{test_idx}.nc')
            pred_path = os.path.join(BASE_DIR + str(kfold_idx), f'compare/out_{test_idx}.nc')

            if not os.path.exists(gt_path) or not os.path.exists(pred_path):
                continue
                
            with xr.open_dataset(gt_path) as gt_ds, xr.open_dataset(pred_path) as pred_ds:
                
                # --- A. 掩膜初始化 (只运行一次) ---
                if not mask_initialized:
                    if os.path.exists(SHP_PATH):
                        spatial_mask = get_tp_mask(gt_ds, SHP_PATH)
                    else:
                        print("⚠️ Shapefile not found, skipping mask.")
                    mask_initialized = True
                
                month = (test_idx % 12) + 1
                
                for var in VARIABLES_TO_PLOT:
                    if var not in gt_ds: continue

                    truth_data = gt_ds[var]
                    pred_data = pred_ds[var]
                    
                    # --- B. 应用掩膜 (Xarray .where) ---
                    if spatial_mask is not None:
                        truth_data = truth_data.where(spatial_mask)
                        pred_data = pred_data.where(spatial_mask)

                    # 展平
                    truth_vals = truth_data.values.flatten()
                    pred_vals = pred_data.values.flatten()
                    
                    # --- C. 移除 NaNs (掩膜裁剪后必须步骤) ---
                    valid_idx = ~np.isnan(truth_vals) & ~np.isnan(pred_vals)
                    truth_vals = truth_vals[valid_idx]
                    pred_vals = pred_vals[valid_idx]
                    
                    # 如果这帧数据全在掩膜外，跳过
                    if len(truth_vals) == 0:
                        continue

                    # --- D. 单位换算 ---
                    if var == 'temp':
                        # Kelvin -> Celsius
                        truth_vals = truth_vals - 273.15
                        pred_vals = pred_vals - 273.15
                    elif var == 'shum':
                        # Kg/Kg -> g/Kg
                        truth_vals = truth_vals * 1000
                        pred_vals = pred_vals * 1000
                    
                    # 创建临时DataFrame
                    temp_df = pd.DataFrame({
                        'truth': truth_vals,
                        'prediction': pred_vals,
                        'month': month
                    })
                    data_frames[var].append(temp_df)
    
    # 合并
    print("🔹 Concatenating data frames...")
    for var in VARIABLES_TO_PLOT:
        if data_frames[var]:
            data_frames[var] = pd.concat(data_frames[var], ignore_index=True)
        else:
            data_frames[var] = pd.DataFrame(columns=['truth', 'prediction', 'month'])
            
    return data_frames

def calculate_metrics(y_true, y_pred):
    """
    根据真值和预测值计算所有四个指标。
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # 1. RMSE
    rmse = np.sqrt(np.mean((y_pred - y_true)**2))
    
    # 2. R²
    if len(y_true) > 1:
        r2 = np.corrcoef(y_true, y_pred)[0, 1]**2
    else:
        r2 = np.nan
    
    # 3. MAE
    mae = np.mean(np.abs(y_pred - y_true))
    
    # 4. IOA
    numerator_ioa = np.sum((y_pred - y_true)**2)
    denominator_ioa = np.sum((np.abs(y_pred - y_true.mean()) + np.abs(y_true - y_true.mean()))**2)
    ioa = 1 - (numerator_ioa / (denominator_ioa + 1e-9))
    
    return {'RMSE': rmse, 'R2': r2, 'MAE': mae, 'IOA': ioa}

# --- 3. 绘图函数 (保持不变) ---

def plot_monthly_cycle(metrics_storage, var_info, output_file):
    print(f"📈 Plotting seasonal cycle summary to {output_file}...")
    
    fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(22, 7), sharex=True)
    months = range(1, 13)
    
    color_r2 = 'tab:blue'
    color_rmse = 'tab:red'

    for i, var in enumerate(VARIABLES_TO_PLOT):
        ax1 = axes[i]
        ax2 = ax1.twinx()

        var_name = var_info[var]['name']
        var_unit = var_info[var]['unit']
        
        # 获取数据
        r2_data = metrics_storage[var]['R2']
        rmse_data = metrics_storage[var]['RMSE']
        
        # --- (a) 绘制 R² ---
        ax1.plot(months, r2_data, color=color_r2, marker='o', linestyle='-', label='$R^2$')
        ax1.set_ylabel('$R^2$ ( dimensionless )', color=color_r2, fontsize=20)
        ax1.tick_params(axis='y', labelcolor=color_r2, labelsize=14)        
        
        valid_r2 = [x for x in r2_data if not np.isnan(x)]
        if valid_r2:
            ax1.set_ylim(min(valid_r2) * 0.98, 1.00) 

        # --- (b) 绘制 RMSE ---
        ax2.plot(months, rmse_data, color=color_rmse, marker='s', linestyle='--', label='RMSE')
        ax2.set_ylabel(f'RMSE ( {var_unit} )', color=color_rmse, fontsize=20)
        ax2.tick_params(axis='y', labelcolor=color_rmse, labelsize=14)
        ax2.set_ylim(bottom=0)

        # --- (c) 美化 ---
        ax1.set_title(f'({chr(97+i)}) {var_name}', loc='left', fontsize=22, weight='bold', x = -0.125, pad = 25)
        ax1.set_xlabel('Month', fontsize=20)
        ax1.set_xticks(months)
        ax1.set_xticklabels(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        ax1.grid(axis='x', linestyle=':', alpha=0.7)
        ax1.tick_params(labelsize=14)

    fig.tight_layout(pad=2.0)
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    plt.close(fig)

# --- 4. 主程序 ---
def main():
    all_data_frames = load_all_data()

    # --- 任务一：计算并存储所有月度指标 ---
    print("\n📊 Calculating all monthly metrics...")
    
    metrics_storage = {
        var: {
            'R2': [], 'RMSE': [], 'MAE': [], 'IOA': []
        } for var in VARIABLES_TO_PLOT
    }
    
    for var in VARIABLES_TO_PLOT:
        print(f"  - Processing: {var}")
        for month_idx in range(1, 13):
            # 筛选月份
            df_month = all_data_frames[var][all_data_frames[var]['month'] == month_idx]
            
            if df_month.empty:
                print(f"    - 警告: 月份 {month_idx} 没有数据。")
                for m in ['R2', 'RMSE', 'MAE', 'IOA']:
                    metrics_storage[var][m].append(np.nan)
                continue

            # 计算指标
            monthly_metrics = calculate_metrics(df_month['truth'], df_month['prediction'])
            
            # 存储
            metrics_storage[var]['R2'].append(monthly_metrics['R2'])
            metrics_storage[var]['RMSE'].append(monthly_metrics['RMSE'])
            metrics_storage[var]['MAE'].append(monthly_metrics['MAE'])
            metrics_storage[var]['IOA'].append(monthly_metrics['IOA'])

    print("📊 All metrics calculated and stored.")

    # --- 任务二：绘制并保存总结图 ---
    output_file_path = OUTPUT_FILENAME
    plot_monthly_cycle(metrics_storage, VARIABLE_INFO, output_file_path)
            
    print(f"\n✅ Seasonal cycle plot saved to: {output_file_path}")

if __name__ == '__main__':
    main()