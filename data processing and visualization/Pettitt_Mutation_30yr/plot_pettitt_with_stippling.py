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
OUT_DIR = NC_DIR / 'Pettitt_with_Stippling'
OUT_DIR.mkdir(parents=True, exist_ok=True)

tpmfd_vars = ['temp', 'shum', 'pres']

windows_120yr = [
    ('1901-1930', 1901, 1930),
    ('1931-1960', 1931, 1960),
    ('1961-1990', 1961, 1990),
    ('1991-2020', 1991, 2020),
    ('1994-2023', 1994, 2023)
]

# 💡 绘图控制参数
STIPPLE_PVAL_THRES = 0.01 # 打点阈值：p < 0.01 才打上黑点
STIPPLE_STRIDE = 20     # 网格降采样步长 (控制点阵稀疏度)
MARKER_SIZE = 3         # 黑点大小

def plot_pettitt_with_stippling():
    for var in tpmfd_vars:
        print(f"\n" + "="*60)
        print(f"🚀 开始绘制 {var.upper()} 全景突变年份叠加打点图...")
        
        # 建立 1行5列 的画板
        fig, axes = plt.subplots(1, 5, figsize=(25, 5), subplot_kw={'projection': ccrs.PlateCarree()})
        fig.suptitle(f'{var.upper()} Pettitt Breakpoint Detection\n(Background: All Break Years, Stippling: p < {STIPPLE_PVAL_THRES})', 
                     fontsize=20, y=1.05, fontweight='bold')
        
        cmap_year = 'turbo'
        
        for col_idx, (win_label, s_year, e_year) in enumerate(windows_120yr):
            nc_path = NC_DIR / f"TPHH_{var}_Pettitt_{win_label}.nc"
            if not nc_path.exists():
                print(f"⚠️ 找不到文件: {nc_path.name}，跳过...")
                continue
                
            print(f"   🎨 正在绘制: {win_label}...")
            ds = xr.open_dataset(nc_path)
            
            lats = ds.lat.values
            lons = ds.lon.values
            year_data = ds[f'{var}_mutation_year'].values
            pval_data = ds[f'{var}_pval'].values
            
            ax = axes[col_idx]
            ax.set_extent([72, 106, 25, 42], crs=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
            ax.set_title(win_label, fontsize=16, fontweight='bold', pad=10)
            
            # --- 1. 绘制底层突变年份 (无 P 值过滤，全量显示) ---
            # 直接使用 year_data，不再执行 np.where 掩膜过滤
            mesh = ax.pcolormesh(lons, lats, year_data, 
                                 cmap=cmap_year, vmin=s_year, vmax=e_year, 
                                 transform=ccrs.PlateCarree())
            
            # --- 2. 绘制上层显著性打点 (仅 p < 0.01 的区域) ---
            X, Y = np.meshgrid(lons, lats)
            X_sub = X[::STIPPLE_STRIDE, ::STIPPLE_STRIDE]
            Y_sub = Y[::STIPPLE_STRIDE, ::STIPPLE_STRIDE]
            
            # 打点掩膜：p < 0.01 且 该处有有效年份数据（剔除青藏高原外边界的 NaN）
            sig_mask = (pval_data < STIPPLE_PVAL_THRES) & (~np.isnan(year_data))
            sig_mask_sub = sig_mask[::STIPPLE_STRIDE, ::STIPPLE_STRIDE]
            
            sig_x = X_sub[sig_mask_sub]
            sig_y = Y_sub[sig_mask_sub]
            
            if len(sig_x) > 0:
                ax.scatter(sig_x, sig_y, color='black', s=MARKER_SIZE, marker='o', 
                           linewidths=0, zorder=5, transform=ccrs.PlateCarree(), alpha=0.8)

        # --- 3. 布局调整与公共色标设置 ---
        plt.subplots_adjust(bottom=0.2, wspace=0.05)
        
        # 创建相对时间轴色标 (0 ~ 30 年)
        cbar_ax = fig.add_axes([0.35, 0.05, 0.3, 0.04]) 
        norm_dummy = plt.Normalize(0, 30)
        sm = plt.cm.ScalarMappable(cmap=cmap_year, norm=norm_dummy)
        sm.set_array([])
        
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label('Relative Break Year within the 30-yr Window (0 = Start, 30 = End)', fontsize=14)
        cbar.set_ticks([0, 10, 20, 30])
        cbar.set_ticklabels(['Start', '+10 yrs', '+20 yrs', 'End'])
        
        # 保存图片
        out_png = OUT_DIR / f"{var}_Pettitt_Unfiltered_Stippled_1x5.png"
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.close(fig)
            
    print(f"\n✅ 所有变量的突变打点图已生成完成！(保存在 {OUT_DIR.name} 目录中)")

if __name__ == "__main__":
    plot_pettitt_with_stippling()