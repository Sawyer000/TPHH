import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pymannkendall as mk
import concurrent.futures
from pathlib import Path
import time
from matplotlib.colors import ListedColormap, BoundaryNorm 

input_file = '../GEE_MOD09GQ/TPHH_1901_2023.nc'
mask_path = './tp_mask.npy'
tpmfd_vars = ['temp', 'shum', 'pres']

windows_120yr = [
    ('1901-1930', '1901-01-01', '1930-12-31'),
    ('1931-1960', '1931-01-01', '1960-12-31'),
    ('1961-1990', '1961-01-01', '1990-12-31'),
    ('1991-2020', '1991-01-01', '2020-12-31'),
    ('1994-2023', '1994-01-01', '2023-12-31')
]

NUM_WORKERS = None 
MONTH_NAMES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

def calc_monthly_trends(ts_2d):
    if np.isnan(ts_2d).any():
        return np.full(12, np.nan), np.full(12, np.nan)

    slopes = np.zeros(12)
    pvals = np.zeros(12)
    for m in range(12):
        res_m = mk.original_test(ts_2d[:, m])
        slopes[m] = res_m.slope * 10.0
        pvals[m] = res_m.p

    return slopes, pvals

def process_data_and_plot():
    print(f"🔹 加载全长数据: {input_file}")
    ds = xr.open_dataset(input_file)
    tp_mask = np.load(mask_path).astype(bool)
    
    lats = ds.lat.values
    lons = ds.lon.values
    valid_idx = np.where(tp_mask)
    num_valid = len(valid_idx[0])
    
    # 将趋势图和P值图分文件夹存放，保持干净整洁
    Path("./Monthly_Panel_Trends_30yr/Trends_Only").mkdir(parents=True, exist_ok=True)
    Path("./Monthly_Panel_Trends_30yr/Pvalues_Only").mkdir(parents=True, exist_ok=True)
    
    for var in tpmfd_vars:
        print(f"\n" + "="*60)
        print(f"🚀 开始分析 {var.upper()} 的逐月趋势...")
        
        results_cache = {}
        global_vmax = 0.0
        
        # 【第一步：计算并寻找全局范围】
        for win_label, start_date, end_date in windows_120yr:
            print(f"\n   ⏳ 计算窗口 {win_label}...")
            start_t = time.time()
            
            ds_win = ds.sel(time=slice(start_date, end_date))
            win_data_3d = ds_win[var].values 
            
            if var == 'shum':
                win_data_3d = win_data_3d * 1000.0
            
            total_months = win_data_3d.shape[0]
            num_years = total_months // 12
            
            win_data_reshaped = win_data_3d.reshape((num_years, 12, *tp_mask.shape))
            win_valid = win_data_reshaped[:, :, valid_idx[0], valid_idx[1]]
            win_valid = np.transpose(win_valid, (2, 0, 1))
            pixels_data = list(win_valid)
            
            slopes_12m = np.full((12, num_valid), np.nan)
            pvals_12m  = np.full((12, num_valid), np.nan)
            
            with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
                results = list(executor.map(calc_monthly_trends, pixels_data, chunksize=500))
                
            for i, (s12, p12) in enumerate(results):
                slopes_12m[:, i] = s12
                pvals_12m[:, i] = p12
                
            print(f"   ✅ 计算完成，耗时: {time.time()-start_t:.1f}s.")
            
            H, W = tp_mask.shape
            slope_map_monthly = np.full((12, H, W), np.nan)
            pval_map_monthly  = np.full((12, H, W), np.nan)
            
            slope_map_monthly[:, valid_idx[0], valid_idx[1]] = slopes_12m
            pval_map_monthly[:, valid_idx[0], valid_idx[1]]  = pvals_12m
            
            # 保存到 NC
            ds_monthly_out = xr.Dataset(
                {
                    f"{var}_slope": (["month", "lat", "lon"], slope_map_monthly),
                    f"{var}_pval":  (["month", "lat", "lon"], pval_map_monthly)
                },
                coords={"month": np.arange(1, 13), "lat": lats, "lon": lons}
            )
            ds_monthly_out.to_netcdf(f"./Monthly_Panel_Trends_30yr/TPHH_{var}_Monthly_Trends_{win_label}.nc")
            
            results_cache[win_label] = {
                'slope': slope_map_monthly,
                'pval': pval_map_monthly
            }
            
            win_vmax = np.nanpercentile(np.abs(slope_map_monthly), 98)
            global_vmax = max(global_vmax, win_vmax)
            
        print(f"\n   💡 自动寻找完成！{var.upper()} 全局 120 年统一 VMAX 锁定为: {global_vmax:.4f}")
        
        # 【第二步：分别画两张独立的图】
        cmap_trend = 'RdBu_r' if var == 'temp' else 'PiYG'
        unit = '℃ / decade' if var == 'temp' else ('g/kg / decade' if var=='shum' else 'hPa / decade')
        
        # ====== 核心修改：6 级渐变 P值 离散色带 ======
        colors_pval = ['#005a32', '#41ab5d', '#addd8e', '#ffffcc', '#e0e0e0', '#ffffff']
        boundaries = [0, 0.01, 0.05, 0.10, 0.30, 0.60, 1.0]
        cmap_pval = ListedColormap(colors_pval)
        norm_pval = BoundaryNorm(boundaries, cmap_pval.N)
        
        for win_label in results_cache.keys():
            print(f"   🎨 正在分别绘制 纯趋势图 与 纯P值图: {win_label}...")
            slope_map_monthly = results_cache[win_label]['slope']
            pval_map_monthly  = results_cache[win_label]['pval']
            
            # ---------------------------------------------------------
            # 绘图 A：纯趋势底色图 (无黑点遮挡)
            # ---------------------------------------------------------
            fig1, axes1 = plt.subplots(3, 4, figsize=(20, 12), subplot_kw={'projection': ccrs.PlateCarree()})
            axes1 = axes1.flatten()
            
            for m in range(12):
                ax = axes1[m]
                ax.set_extent([72, 106, 25, 42], crs=ccrs.PlateCarree())
                ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
                
                # 直接使用基于数据的 global_vmax (不人为封顶)
                mesh1 = ax.pcolormesh(lons, lats, slope_map_monthly[m], 
                                      cmap=cmap_trend, vmin=-global_vmax, vmax=global_vmax, transform=ccrs.PlateCarree())
                ax.set_title(MONTH_NAMES[m], fontsize=14, fontweight='bold')

            fig1.suptitle(f'{var.upper()} Monthly Decadal Trends ({win_label})\nMagnitude Only', 
                          fontsize=20, y=0.95, fontweight='bold')
            plt.subplots_adjust(bottom=0.1, hspace=0.2, wspace=0.1)
            cbar_ax1 = fig1.add_axes([0.25, 0.05, 0.5, 0.02]) 
            cbar1 = fig1.colorbar(mesh1, cax=cbar_ax1, orientation='horizontal')
            cbar1.set_label(f'Linear Trend ({unit})', fontsize=14)
            cbar1.extend = 'both'
            
            out_png1 = f"./Monthly_Panel_Trends_30yr/Trends_Only/{var}_12Months_Trends_Only_{win_label}.png"
            plt.savefig(out_png1, dpi=300, bbox_inches='tight')
            plt.close(fig1)
            
            # ---------------------------------------------------------
            # 绘图 B：纯 P 值显著性图 (6级地貌色带)
            # ---------------------------------------------------------
            fig2, axes2 = plt.subplots(3, 4, figsize=(20, 12), subplot_kw={'projection': ccrs.PlateCarree()})
            axes2 = axes2.flatten()
            
            for m in range(12):
                ax = axes2[m]
                ax.set_extent([72, 106, 25, 42], crs=ccrs.PlateCarree())
                ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
                
                # 绘制 P 值地貌图
                mesh2 = ax.pcolormesh(lons, lats, pval_map_monthly[m], 
                                      cmap=cmap_pval, norm=norm_pval, transform=ccrs.PlateCarree())
                ax.set_title(MONTH_NAMES[m], fontsize=14, fontweight='bold')

            fig2.suptitle(f'{var.upper()} Significance (P-value) Map ({win_label})', 
                          fontsize=20, y=0.95, fontweight='bold')
            plt.subplots_adjust(bottom=0.1, hspace=0.2, wspace=0.1)
            cbar_ax2 = fig2.add_axes([0.25, 0.05, 0.5, 0.02]) 
            
            # 配置 6 级离散色带的精细刻度
            cbar2 = fig2.colorbar(mesh2, cax=cbar_ax2, orientation='horizontal', ticks=boundaries)
            cbar2.ax.set_xticklabels(['0', '.01', '.05', '.10', '.30', '.60', '1.0'])
            cbar2.set_label('Mann-Kendall P-value (Binned)', fontsize=14)
            
            out_png2 = f"./Monthly_Panel_Trends_30yr/Pvalues_Only/{var}_12Months_Pvalues_{win_label}.png"
            plt.savefig(out_png2, dpi=300, bbox_inches='tight')
            plt.close(fig2)
            
    print("\n✅ 纯趋势组图 和 6级纯P值组图 已全部生成！(分别保存在 Trends_Only 和 Pvalues_Only 子目录中)")

if __name__ == "__main__":
    process_data_and_plot()