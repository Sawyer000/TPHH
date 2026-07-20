import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# ---------------- 配置部分 ----------------
NC_DIR = Path('./')
OUT_DIR = NC_DIR / 'Trends_with_Stippling'
OUT_DIR.mkdir(parents=True, exist_ok=True)

tpmfd_vars = ['temp', 'shum', 'pres']

windows_120yr = [
    ('1901-1930', '1901-01-01', '1930-12-31'),
    ('1931-1960', '1931-01-01', '1960-12-31'),
    ('1961-1990', '1961-01-01', '1990-12-31'),
    ('1991-2020', '1991-01-01', '2020-12-31'),
    ('1994-2023', '1994-01-01', '2023-12-31')
]

MONTH_NAMES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

# 💡 打点核心控制参数
PVAL_THRES = 0.01       # 显著性阈值 (p < 0.01 才打点)
STIPPLE_STRIDE = 20     # 网格降采样步长 (1/30度下，20代表约0.67度一个点，完美契合你的参考图密度。如果觉得点太密，可调大至25或30)
MARKER_SIZE = 3         # 黑点的大小

def plot_trends_with_stippling():
    for var in tpmfd_vars:
        print(f"\n" + "="*60)
        print(f"🚀 开始绘制 {var.upper()} 显著性打点叠加图...")
        
        # 【第一步：遍历该变量所有时间段，锁定全局统一的 Colorbar 极值】
        global_vmax = 0.0
        datasets = {}
        
        for win_label, _, _ in windows_120yr:
            nc_path = NC_DIR / f"TPHH_{var}_Monthly_Trends_{win_label}.nc"
            if not nc_path.exists():
                print(f"⚠️ 找不到文件: {nc_path.name}，跳过...")
                continue
                
            ds = xr.open_dataset(nc_path)
            datasets[win_label] = ds
            
            slope_data = ds[f'{var}_slope'].values
            
            win_vmax = np.nanpercentile(np.abs(slope_data), 98)
            global_vmax = max(global_vmax, win_vmax)
            
        print(f"   💡 自动寻找完成！{var.upper()} 全局 120 年统一 VMAX 锁定为: {global_vmax:.4f}")
        
        cmap_trend = 'RdBu_r' if var == 'temp' else 'PiYG'
        unit = '℃ / decade' if var == 'temp' else ('g/kg / decade' if var == 'shum' else 'hPa / decade')
        
        # 【第二步：逐个窗口画 3x4 的拼图】
        for win_label, ds in datasets.items():
            print(f"   🎨 正在绘制打点叠加图: {win_label}...")
            
            lats = ds.lat.values
            lons = ds.lon.values
            slope_data = ds[f'{var}_slope'].values
            pval_data  = ds[f'{var}_pval'].values
            
            # 生成用于打点的经纬度网格
            X, Y = np.meshgrid(lons, lats)
            
            # 执行网格降采样 (Subsampling)
            X_sub = X[::STIPPLE_STRIDE, ::STIPPLE_STRIDE]
            Y_sub = Y[::STIPPLE_STRIDE, ::STIPPLE_STRIDE]
            
            fig, axes = plt.subplots(3, 4, figsize=(20, 12), subplot_kw={'projection': ccrs.PlateCarree()})
            axes = axes.flatten()
            
            mesh_obj = None
            
            for m in range(12):
                ax = axes[m]
                ax.set_extent([72, 106, 25, 42], crs=ccrs.PlateCarree())
                ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
                
                # 1. 绘制底层趋势图 (pcolormesh)
                mesh_obj = ax.pcolormesh(lons, lats, slope_data[m], 
                                         cmap=cmap_trend, vmin=-global_vmax, vmax=global_vmax, 
                                         transform=ccrs.PlateCarree())
                
                # 2. 生成打点掩膜 (Mask)
                # 条件：p值小于阈值 且 趋势值不为空 (非青藏高原外边界)
                sig_mask = (pval_data[m] < PVAL_THRES) & (~np.isnan(slope_data[m]))
                
                # 对掩膜应用降采样步长
                sig_mask_sub = sig_mask[::STIPPLE_STRIDE, ::STIPPLE_STRIDE]
                
                # 提取通过检验且位于步长网格交点上的坐标
                sig_x = X_sub[sig_mask_sub]
                sig_y = Y_sub[sig_mask_sub]
                
                # 3. 绘制黑点 (Scatter)
                if len(sig_x) > 0:
                    ax.scatter(sig_x, sig_y, color='black', s=MARKER_SIZE, marker='o', 
                               linewidths=0, zorder=5, transform=ccrs.PlateCarree(), alpha=0.8)
                
                ax.set_title(MONTH_NAMES[m], fontsize=14, fontweight='bold')

            fig.suptitle(f'{var.upper()} Monthly Decadal Trends ({win_label})\nStippling indicates p < {PVAL_THRES}', 
                         fontsize=20, y=0.95, fontweight='bold')
            
            plt.subplots_adjust(bottom=0.1, hspace=0.2, wspace=0.1)
            cbar_ax = fig.add_axes([0.25, 0.05, 0.5, 0.02]) 
            cbar = fig.colorbar(mesh_obj, cax=cbar_ax, orientation='horizontal')
            cbar.set_label(f'Linear Trend ({unit})', fontsize=14)
            cbar.extend = 'both'
            
            out_png = OUT_DIR / f"{var}_12Months_Trends_Stippled_{win_label}.png"
            plt.savefig(out_png, dpi=300, bbox_inches='tight')
            plt.close(fig)
            
    print(f"\n✅ 所有变量的显著性打点图已生成完成！(保存在 {OUT_DIR.name} 子目录中)")

if __name__ == "__main__":
    plot_trends_with_stippling()