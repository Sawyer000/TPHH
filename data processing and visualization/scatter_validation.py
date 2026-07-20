import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
import numpy as np
import os
from pathlib import Path
from matplotlib.colors import LogNorm
import geopandas as gpd
import regionmask

# --- 1. 配置部分 ---
BASE_DIR = '../GEE_MOD09GQ/build_model/tibetnet/cru_2_tpmfd_3var_grid_norm_V2.1/'
OUTPUT_DIR = Path('./Validation_Scatter_Plots')
SHP_PATH = './TPBoundary_HF/TPBoundary_HF.shp'

VARIABLES_TO_PLOT = ['temp', 'shum', 'pres']

VARIABLE_INFO = {
    'temp': {'name': 'Temperature', 'unit': '°C'},
    'shum': {'name': 'Specific Humidity', 'unit': 'g/Kg'},
    'pres': {'name': 'Pressure', 'unit': 'hPa'}
}

# --- 2. 核心功能函数 ---

def get_tp_mask(ds_template, shp_path):
    """
    完全沿用 Debug 脚本中验证成功的逻辑
    """
    print(f"🔹 Preparing Spatial Mask from: {shp_path}")
    try:
        gdf = gpd.read_file(shp_path)
        if gdf.crs != 'EPSG:4326':
            gdf = gdf.to_crs('EPSG:4326')
        
        tp_region = regionmask.Regions(gdf.geometry, name='Tibetan Plateau')
        
        # 自动检测
        lat_name = 'lat' if 'lat' in ds_template.coords else 'latitude'
        lon_name = 'lon' if 'lon' in ds_template.coords else 'longitude'
        
        print(f"   - Mask generation using coords: {lon_name}, {lat_name}")
        mask = tp_region.mask(ds_template[lon_name], ds_template[lat_name])
        return ~np.isnan(mask)
    except Exception as e:
        print(f"❌ Error creating mask: {e}")
        return None

def load_all_data():
    """
    严格复刻 Debug 脚本的数据加载循环
    """
    print("🔹 Loading all validation data... This may take a while.")
    
    data_frames = {var: [] for var in VARIABLES_TO_PLOT}
    spatial_mask = None 
    mask_initialized = False

    for kfold_idx in range(1, 10):
        print(f"  - Processing K-Fold {kfold_idx}/9")
        for test_idx in range(60):
            gt_path = os.path.join(BASE_DIR + str(kfold_idx), f'compare/y_{test_idx}.nc')
            pred_path = os.path.join(BASE_DIR + str(kfold_idx), f'compare/out_{test_idx}.nc')

            if not os.path.exists(gt_path) or not os.path.exists(pred_path):
                continue
                
            with xr.open_dataset(gt_path) as gt_ds, xr.open_dataset(pred_path) as pred_ds:
                
                # --- A. 掩膜初始化 (只在第一次运行) ---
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
                    
                    # --- B. 应用掩膜 (Xarray 方式 - Debug脚本证明这是可行的) ---
                    if spatial_mask is not None:
                        truth_data = truth_data.where(spatial_mask)
                        pred_data = pred_data.where(spatial_mask)
                    
                    # 展平
                    truth_vals = truth_data.values.flatten()
                    pred_vals = pred_data.values.flatten()
                    
                    # --- C. 移除 NaNs ---
                    valid_idx = ~np.isnan(truth_vals) & ~np.isnan(pred_vals)
                    truth_vals = truth_vals[valid_idx]
                    pred_vals = pred_vals[valid_idx]
                    
                    # 跳过空数据
                    if len(truth_vals) == 0:
                        continue

                    # --- D. 单位换算 ---
                    if var == 'temp':
                        truth_vals = truth_vals - 273.15
                        pred_vals = pred_vals - 273.15
                    elif var == 'shum':
                        truth_vals = truth_vals * 1000
                        pred_vals = pred_vals * 1000
                    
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
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    rmse = np.sqrt(np.mean((y_pred - y_true)**2))
    if len(y_true) > 1:
        r2 = np.corrcoef(y_true, y_pred)[0, 1]**2
    else:
        r2 = np.nan
    mae = np.mean(np.abs(y_pred - y_true))
    numerator_ioa = np.sum((y_pred - y_true)**2)
    denominator_ioa = np.sum((np.abs(y_pred - y_true.mean()) + np.abs(y_true - y_true.mean()))**2)
    ioa = 1 - (numerator_ioa / (denominator_ioa + 1e-9))
    return {'RMSE': rmse, 'R2': r2, 'MAE': mae, 'IOA': ioa}

def plot_scatter(df, var_name, metrics, title, output_file):
    if df.empty or pd.isna(metrics['RMSE']):
        print(f"Skipping plot for '{title}' due to empty data.")
        return

    print(f"  - Plotting density map: {title}")
    
    info = VARIABLE_INFO.get(var_name, {})
    unit = info.get('unit', '')
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 尝试 LogNorm，如果报错则降级为 Linear
    try:
        h = ax.hist2d(df['truth'], df['prediction'], bins=200, norm=LogNorm(), cmap='magma')
        cbar = fig.colorbar(h[3], ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Point Density (log scale)', fontsize=18, labelpad=15)
        cbar.ax.tick_params(labelsize=18)
    except Exception:
        h = ax.hist2d(df['truth'], df['prediction'], bins=200, cmap='magma')
        cbar = fig.colorbar(h[3], ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('Point Density', fontsize=18, labelpad=15)
        cbar.ax.tick_params(labelsize=18)

    lims = [
        min(df['truth'].min(), df['prediction'].min()),
        max(df['truth'].max(), df['prediction'].max()),
    ]
    ax.plot(lims, lims, 'w--', alpha=0.8, linewidth=1.5, zorder=1, label='1:1 Line')

    ax.set_xlabel(f'TPMFD Reference ({unit})', fontsize=20)
    ax.set_ylabel(f'Reconstructed Value ({unit})', fontsize=20)
    ax.set_title(title, fontsize=22, pad = 15)
    ax.grid(True, linestyle=':', alpha=0.5, color='white')
    ax.set_facecolor('black')
    ax.tick_params(labelsize=16)

    stats_text = (f"R² = {metrics['R2']:.3f}\n"
                  f"RMSE = {metrics['RMSE']:.3f}\n"
                  f"MAE = {metrics['MAE']:.3f}\n"
                  f"IOA = {metrics['IOA']:.3f}")
    ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, fontsize=16, color='white',
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='black', alpha=0.6))
    
    ax.legend()
    plt.savefig(output_file, dpi=200, bbox_inches='tight')
    plt.close(fig)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_data_frames = load_all_data()

    print("\n📈 Generating Overall Validation Plots...")
    for var in VARIABLES_TO_PLOT:
        df_var = all_data_frames[var]
        if df_var.empty:
            print(f"⚠️ No data found for {var}")
            continue
        overall_metrics = calculate_metrics(df_var['truth'], df_var['prediction'])
        var_fullname = VARIABLE_INFO.get(var, {}).get('name', var.upper())
        title = f'Overall Validation for {var_fullname}'
        output_file = OUTPUT_DIR / f'overall_density_scatter_{var}.png'
        plot_scatter(df_var, var, overall_metrics, title, output_file)

    print("\n📈 Generating Monthly Validation Plots...")
    month_names = {i: name for i, name in enumerate(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], 1)}
    
    for var in VARIABLES_TO_PLOT:
        monthly_dir = OUTPUT_DIR / var
        monthly_dir.mkdir(exist_ok=True)
        for month_idx in range(1, 13):
            df_month = all_data_frames[var][all_data_frames[var]['month'] == month_idx]
            if df_month.empty:
                continue
            monthly_metrics = calculate_metrics(df_month['truth'], df_month['prediction'])
            var_fullname = VARIABLE_INFO.get(var, {}).get('name', var.upper())
            month_name = month_names[month_idx]
            title = f'Validation for {var_fullname} - {month_name}'
            output_file = monthly_dir / f'monthly_density_scatter_{var}_{month_idx:02d}_{month_name}.png'
            plot_scatter(df_month, var, monthly_metrics, title, output_file)
            
    print(f"\n✅ All plots saved to: {OUTPUT_DIR}")

if __name__ == '__main__':
    main()