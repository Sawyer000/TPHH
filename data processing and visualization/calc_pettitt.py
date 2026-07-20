import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import pyhomogeneity as hg
import concurrent.futures
from pathlib import Path
import time
from matplotlib.colors import ListedColormap, BoundaryNorm 

# ---------------- 配置 ----------------
input_file = '../GEE_MOD09GQ/TPHH_1901_2023.nc'
mask_path = './tp_mask.npy'
tpmfd_vars = ['temp', 'shum', 'pres']

windows_120yr = [
    ('1901-1930', 1901, 1930),
    ('1931-1960', 1931, 1960),
    ('1961-1990', 1961, 1990),
    ('1991-2020', 1991, 2020),
    ('1994-2023', 1994, 2023)
]

NUM_WORKERS = None 

# ====== 核心算法：Pettitt 检验 ======
def calc_pettitt(ts_1d):
    """
    对一维时间序列执行 Pettitt 突变检验
    返回: (突变点基于1的相对索引, P值)
    """
    if np.isnan(ts_1d).any() or len(ts_1d) < 10:
        return np.nan, np.nan
    try:
        res = hg.pettitt_test(ts_1d)
        return res.cp, res.p
    except:
        return np.nan, np.nan

def process_data_and_plot():
    print(f"🔹 加载全长数据: {input_file}")
    ds = xr.open_dataset(input_file)
    tp_mask = np.load(mask_path).astype(bool)
    
    lats = ds.lat.values
    lons = ds.lon.values
    valid_idx = np.where(tp_mask)
    num_valid = len(valid_idx[0])
    
    Path("./Pettitt_Mutation_30yr").mkdir(parents=True, exist_ok=True)
    
    for var in tpmfd_vars:
        print(f"\n" + "="*60)
        print(f"🚀 开始执行 {var.upper()} 的 Pettitt 突变检验...")
        
        results_cache = {}
        
        # 【第一步：计算年均值并跑 Pettitt 检验】
        for win_label, start_year, end_year in windows_120yr:
            print(f"\n   ⏳ 扫描时间窗口 {win_label}...")
            start_t = time.time()
            
            ds_win = ds.sel(time=slice(f"{start_year}-01-01", f"{end_year}-12-31"))
            win_data_3d = ds_win[var].values 
            
            num_years = win_data_3d.shape[0] // 12
            
            # 转为年均值
            win_data_reshaped = win_data_3d.reshape((num_years, 12, *tp_mask.shape))
            win_annual = np.nanmean(win_data_reshaped, axis=1)
            
            win_valid = win_annual[:, valid_idx[0], valid_idx[1]]
            pixels_data = list(win_valid.T) 
            
            cp_idx_1d = np.full(num_valid, np.nan)
            pvals_1d  = np.full(num_valid, np.nan)
            
            with concurrent.futures.ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
                results = list(executor.map(calc_pettitt, pixels_data, chunksize=1000))
                
            for i, (cp, p) in enumerate(results):
                cp_idx_1d[i] = cp
                pvals_1d[i] = p
                
            print(f"   ✅ 计算完成，耗时: {time.time()-start_t:.1f}s.")
            
            H, W = tp_mask.shape
            cp_map = np.full((H, W), np.nan)
            pval_map = np.full((H, W), np.nan)
            
            cp_map[valid_idx[0], valid_idx[1]] = cp_idx_1d
            pval_map[valid_idx[0], valid_idx[1]] = pvals_1d
            
            # 将相对索引 (1~30) 转换为实际年份 (如 1915)
            year_map = start_year + cp_map - 1
            
            ds_annual_out = xr.Dataset(
                {
                    f"{var}_mutation_year": (["lat", "lon"], year_map),
                    f"{var}_pval":          (["lat", "lon"], pval_map)
                },
                coords={"lat": lats, "lon": lons}
            )
            ds_annual_out.to_netcdf(f"./Pettitt_Mutation_30yr/TPHH_{var}_Pettitt_{win_label}.nc")
            
            results_cache[win_label] = {
                'year_map': year_map,
                'pval_map': pval_map,
                'start_year': start_year,
                'end_year': end_year
            }
            
        # 【第二步：绘制 2x5 突变与显著性全景图】
        print(f"   🎨 正在绘制 2x5 突变检测图...")
        fig, axes = plt.subplots(2, 5, figsize=(25, 8), subplot_kw={'projection': ccrs.PlateCarree()})
        fig.suptitle(f'{var.upper()} Pettitt Change-Point Detection (1901-2023)', 
                     fontsize=24, y=0.98, fontweight='bold')
        
        # 突变年份色标：使用 turbo (从冷色到暖色代表时间的推移)
        cmap_year = 'turbo'
        
        # 显著性 P 值 6 级地貌色标
        colors_pval = ['#005a32', '#41ab5d', '#addd8e', '#ffffcc', '#e0e0e0', '#ffffff']
        boundaries = [0, 0.01, 0.05, 0.10, 0.30, 0.60, 1.0]
        cmap_pval = ListedColormap(colors_pval)
        norm_pval = BoundaryNorm(boundaries, cmap_pval.N)
        
        mesh_year = None
        mesh_pval = None
        
        for col_idx, (win_label, s_year, e_year) in enumerate(windows_120yr):
            year_map = results_cache[win_label]['year_map']
            pval_map = results_cache[win_label]['pval_map']
            
            # ====== 第一行：只显示通过显著性检验的突变年份 ======
            ax_year = axes[0, col_idx]
            ax_year.set_extent([72, 106, 25, 42], crs=ccrs.PlateCarree())
            ax_year.add_feature(cfeature.COASTLINE, linewidth=0.5)
            ax_year.set_title(win_label, fontsize=18, fontweight='bold', pad=10)
            
            # 核心过滤：如果 P >= 0.05，则掩盖掉突变年份（设为 NaN 不画）
            significant_year_map = np.where(pval_map < 0.05, year_map, np.nan)
            
            # 每张小图的 vmin 和 vmax 锁定在这个窗口的起始和结束年份
            mesh_year = ax_year.pcolormesh(lons, lats, significant_year_map, 
                                           cmap=cmap_year, vmin=s_year, vmax=e_year, transform=ccrs.PlateCarree())
            
            if col_idx == 0:
                ax_year.text(-0.15, 0.5, 'Break Year\n(p < 0.05)', va='center', ha='center',
                             rotation='vertical', transform=ax_year.transAxes, 
                             fontsize=16, fontweight='bold')
                             
            # ====== 第二行：6级离散 P 值全景图 ======
            ax_pval = axes[1, col_idx]
            ax_pval.set_extent([72, 106, 25, 42], crs=ccrs.PlateCarree())
            ax_pval.add_feature(cfeature.COASTLINE, linewidth=0.5)
            
            mesh_pval = ax_pval.pcolormesh(lons, lats, pval_map, 
                                           cmap=cmap_pval, norm=norm_pval, transform=ccrs.PlateCarree())
            
            if col_idx == 0:
                ax_pval.text(-0.15, 0.5, 'Significance\n(P-value)', va='center', ha='center',
                             rotation='vertical', transform=ax_pval.transAxes, 
                             fontsize=16, fontweight='bold')

        plt.subplots_adjust(bottom=0.15, hspace=0.1, wspace=0.05)
        
        # 突变年份的通用概念色标（为了节省空间并统一年份概念，第一行使用归一化的相对时间色标）
        cbar_ax_year = fig.add_axes([0.15, 0.08, 0.3, 0.02]) 
        # 因为第一行每张图的真实年份范围不一样，我们建立一个 0~30 年的相对概念色标
        norm_dummy = plt.Normalize(0, 30)
        sm = plt.cm.ScalarMappable(cmap=cmap_year, norm=norm_dummy)
        sm.set_array([])
        cbar_year = fig.colorbar(sm, cax=cbar_ax_year, orientation='horizontal')
        cbar_year.set_label('Relative Year within the 30-yr Window (0 = Start, 30 = End)', fontsize=14)
        cbar_year.set_ticks([0, 10, 20, 30])
        cbar_year.set_ticklabels(['Start', '+10 yrs', '+20 yrs', 'End'])
        
        # P值色标
        cbar_ax_pval = fig.add_axes([0.55, 0.08, 0.3, 0.02]) 
        cbar_pval = fig.colorbar(mesh_pval, cax=cbar_ax_pval, orientation='horizontal', ticks=boundaries)
        cbar_pval.ax.set_xticklabels(['0', '.01', '.05', '.10', '.30', '.60', '1.0'])
        cbar_pval.set_label('Pettitt Test P-value (Binned)', fontsize=14)
        
        out_png = f"./Pettitt_Mutation_30yr/{var}_Pettitt_BreakPoints_2x5.png"
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.close()
        
    print("\n✅ 所有 Pettitt 突变检测与出图完成！(保存在 ./Pettitt_Mutation_30yr 目录)")

if __name__ == "__main__":
    process_data_and_plot()