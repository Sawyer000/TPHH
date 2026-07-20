import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

INPUT_BASE = '../GEE_MOD09GQ/TPHH_monthly_output_and_tpmfd_maps_1979_2023.nc'
INPUT_DEM  = '../GEE_MOD09GQ/TPHH_monthly_output_and_tpmfd_maps_1979_2023_dem.nc'
MASK_PATH  = './tp_mask.npy'

tpmfd_vars = ['temp', 'shum', 'pres']

windows = [
    ('1979-2008', '1979-01-01', '2008-12-31'),
    ('1994-2023', '1994-01-01', '2023-12-31')
]

# 用于美化地图的配置
metrics_config = {
    'RMSE': {'cmap': 'YlOrRd',  'title': 'RMSE'},
    'R2':   {'cmap': 'viridis', 'title': 'R²'},
    'MAE':  {'cmap': 'YlOrBr',  'title': 'MAE'},
    'IOA':  {'cmap': 'plasma',  'title': 'Index of Agreement'}
}
# 增加单位配置
metric_units = {
    'temp': {'RMSE': '°C', 'MAE': '°C', 'R2': '', 'IOA': ''},
    'shum': {'RMSE': 'g/kg', 'MAE': 'g/kg', 'R2': '', 'IOA': ''},
    'pres': {'RMSE': 'hPa', 'MAE': 'hPa', 'R2': '', 'IOA': ''}
}
metric_keys = ['RMSE', 'R2', 'MAE', 'IOA'] # 确保列的顺序固定

def plot_2x4_grid(row_configs, title, out_path, global_min, global_max, lats, lons, var):
    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(22, 10), 
                             subplot_kw={'projection': ccrs.PlateCarree()})
    fig.suptitle(title, fontsize=22, fontweight='bold', y=0.95)
    
    meshes = {} 
    
    for row_idx, (row_label, maps) in enumerate(row_configs):
        for col_idx, metric_name in enumerate(metric_keys):
            ax = axes[row_idx, col_idx]
            m_data = maps[metric_name]
            
            ax.set_extent([72, 106, 25, 42], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
            
            vmin = global_min[metric_name]
            vmax = global_max[metric_name]
            
            mesh = ax.pcolormesh(
                lons, lats, m_data, 
                cmap=metrics_config[metric_name]['cmap'], 
                vmin=vmin, vmax=vmax, 
                transform=ccrs.PlateCarree()
            )
            
            if row_idx == 1: meshes[metric_name] = mesh
            
            if row_idx == 0:
                ax.set_title(metrics_config[metric_name]['title'], fontsize=18, fontweight='bold', pad=10)
            
            if col_idx == 0:
                ax.text(-0.15, 0.5, row_label, va='center', ha='center',
                        rotation='vertical', transform=ax.transAxes, 
                        fontsize=16, fontweight='bold')
    
    plt.subplots_adjust(bottom=0.15, hspace=0.1, wspace=0.1)
    
    # 💡 核心修改：标注单位
    for col_idx, metric_name in enumerate(metric_keys):
        unit_str = metric_units[var][metric_name]
        cbar = fig.colorbar(meshes[metric_name], ax=axes[:, col_idx], 
                            orientation='horizontal', shrink=0.8, pad=0.06)
        cbar.extend = 'both'
        cbar.ax.tick_params(labelsize=12)
        if unit_str:
            cbar.set_label(f"Unit: {unit_str}", fontsize=14, fontweight='bold')
        
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


def calc_and_plot_metrics():
    print(f"🔹 正在加载两组对比数据...")
    ds_base = xr.open_dataset(INPUT_BASE)
    ds_dem = xr.open_dataset(INPUT_DEM)
    
    datasets = {
        'No-DEM': ds_base,
        'DEM': ds_dem
    }
    
    tp_mask = np.load(MASK_PATH).astype(bool)
    lats = ds_base.lat.values
    lons = ds_base.lon.values
    
    out_dir = Path("./Metrics_30yr")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    for var in tpmfd_vars:
        print(f"\n" + "="*60)
        print(f"🚀 开始处理 {var.upper()} ...")
        
        # 【第一步：全局数据计算与交叉定标】
        # R2 和 IOA 的理论上限就是 1.0，所以 max 初始设为 1.0 且不随数据更新
        global_max = {'RMSE': -np.inf, 'MAE': -np.inf, 'R2': 1.0, 'IOA': 1.0}
        global_min = {'RMSE': np.inf,  'MAE': np.inf,  'R2': np.inf, 'IOA': np.inf}
        
        # 嵌套字典存储所有地图：all_maps['No-DEM']['1979-2008']['RMSE'] = ...
        all_maps = {'No-DEM': {}, 'DEM': {}}
        
        for model_type, ds in datasets.items():
            print(f"   ► 处理数据源: {model_type}")
            suffix = '_dem' if model_type == 'DEM' else ''
            
            for win_label, start_date, end_date in windows:
                ds_win = ds.sel(time=slice(start_date, end_date))
                y_win = ds_win[f'{var}_y'].values
                out_win = ds_win[f'{var}_out'].values
                
                if var == 'shum':
                    y_win = y_win * 1000.0
                    out_win = out_win * 1000.0
                
                y_mean = np.mean(y_win, axis=0)
                out_mean = np.mean(out_win, axis=0)
                
                rmse = np.sqrt(np.mean((out_win - y_win)**2, axis=0))
                mae = np.mean(np.abs(out_win - y_win), axis=0)
                
                num_r2 = np.sum((out_win - out_mean) * (y_win - y_mean), axis=0)
                den_r2 = np.sqrt(np.sum((out_win - out_mean)**2, axis=0)) * np.sqrt(np.sum((y_win - y_mean)**2, axis=0))
                r2 = (num_r2 / (den_r2 + 1e-6))**2
                
                num_ioa = np.sum((out_win - y_win)**2, axis=0)
                den_ioa = np.sum((np.abs(out_win - out_mean) + np.abs(y_win - y_mean))**2, axis=0)
                ioa = 1 - (num_ioa / (den_ioa + 1e-6))
                
                maps = {'RMSE': rmse, 'R2': r2, 'MAE': mae, 'IOA': ioa}
                
                # 应用掩膜
                for m in maps.values():
                    m[~tp_mask] = np.nan
                
                all_maps[model_type][win_label] = maps
                
                # ==== 保存当前窗口和模型类型的四大空间评价指标为 .nc 文件 ====
                ds_metrics_out = xr.Dataset(
                    {
                        f"{var}_RMSE": (["lat", "lon"], rmse),
                        f"{var}_MAE":  (["lat", "lon"], mae),
                        f"{var}_R2":   (["lat", "lon"], r2),
                        f"{var}_IOA":  (["lat", "lon"], ioa)
                    },
                    coords={"lat": lats, "lon": lons}
                )
                nc_filename = out_dir / f"TPHH_{var}_Metrics_{win_label}{suffix}.nc"
                ds_metrics_out.to_netcdf(nc_filename)
                # =======================================================
                
                # 动态更新全局最值，确保两个模型、两个时间段的所有极端值都被囊括
                global_max['RMSE'] = max(global_max['RMSE'], np.nanpercentile(rmse, 100))
                global_min['RMSE'] = min(global_min['RMSE'], np.nanpercentile(rmse, 0))
                
                global_max['MAE'] = max(global_max['MAE'], np.nanpercentile(mae, 100))
                global_min['MAE'] = min(global_min['MAE'], np.nanpercentile(mae, 0))
                
                global_min['R2'] = min(global_min['R2'], np.nanpercentile(r2, 0))
                global_min['IOA'] = min(global_min['IOA'], np.nanpercentile(ioa, 0))

        print(f"   💡 统一自动定标结果: RMSE [{global_min['RMSE']:.2f}, {global_max['RMSE']:.2f}], MAE [{global_min['MAE']:.2f}, {global_max['MAE']:.2f}]")

        # 【第二步：统一画图，生成四大组图】
        print(f"   🎨 正在生成 4 组 2x4 评估对比图...")

        win1, win2 = windows[0][0], windows[1][0]
        
        # 图 1：原有的无 DEM 对比 (Row 1: 时间段1, Row 2: 时间段2)
        plot_2x4_grid(
            row_configs=[(win1, all_maps['No-DEM'][win1]), (win2, all_maps['No-DEM'][win2])],
            title=f"{var.upper()} Metrics Comparison (No-DEM Input)",
            out_path=out_dir / f"{var}_Metrics_Comparison_2x4.png",
            global_min=global_min, global_max=global_max, lats=lats, lons=lons, var=var
        )
        
        # 图 2：新增的有 DEM 对比 (Row 1: 时间段1, Row 2: 时间段2)
        plot_2x4_grid(
            row_configs=[(win1, all_maps['DEM'][win1]), (win2, all_maps['DEM'][win2])],
            title=f"{var.upper()} Metrics Comparison (With DEM Input)",
            out_path=out_dir / f"{var}_Metrics_Comparison_2x4_dem.png",
            global_min=global_min, global_max=global_max, lats=lats, lons=lons, var=var
        )
        
        # 图 3：基于第一个时间段的模型效果对比 (Row 1: No-DEM, Row 2: DEM)
        plot_2x4_grid(
            row_configs=[('No-DEM', all_maps['No-DEM'][win1]), ('With DEM', all_maps['DEM'][win1])],
            title=f"{var.upper()} Metrics Comparison over {win1}",
            out_path=out_dir / f"{var}_Metrics_Comparison_Models_{win1}.png",
            global_min=global_min, global_max=global_max, lats=lats, lons=lons, var=var
        )
        
        # 图 4：基于第二个时间段的模型效果对比 (Row 1: No-DEM, Row 2: DEM)
        plot_2x4_grid(
            row_configs=[('No-DEM', all_maps['No-DEM'][win2]), ('With DEM', all_maps['DEM'][win2])],
            title=f"{var.upper()} Metrics Comparison over {win2}",
            out_path=out_dir / f"{var}_Metrics_Comparison_Models_{win2}.png",
            global_min=global_min, global_max=global_max, lats=lats, lons=lons, var=var
        )
            
    print("\n🎉 全部评估 NC 文件与四组交叉对比可视化图（同基准统一色标）生成完毕！(保存在 ./Metrics_30yr 目录)")

if __name__ == "__main__":
    calc_and_plot_metrics()