import os, glob
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.colors import LightSource
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import haversine_distances
from sklearn.linear_model import LinearRegression
import rasterio
from scipy.stats import pearsonr

# --- 1. 基础配置 ---
PROXY_DIR = 'Proxies_year1000_2000_Temp2m/'
SHP_FILE_PATH = '../TPBoundary_HF/TPBoundary_HF.shp'
DEM_FILE_PATH = '../../GEE_MOD09GQ/NASA_DEM_TP.tif'
TPHH_HIST = '../1901-1978/cru_2_tpmfd_3var_grid_norm_V2.1/reconstructed_1901-1978_ensemble_mean_cru_2_tpmfd_3var_grid_norm_V2.1.nc'
TPHH_MOD = '../ESSD_OOF/ESSD_OOF_1979_2023_cru_2_tpmfd_3var_grid_norm_V2.1.nc'
EXP_OUT_DIR = './Proxy_Ternary_Experiment/'
os.makedirs(EXP_OUT_DIR, exist_ok=True)

years_reg = np.arange(1902, 2001)

def normalize_series(data):
    std = np.nanstd(data)
    return (data - np.nanmean(data)) / std if std > 0 else np.zeros_like(data)

def format_eq(a, b, c, d, sn):
    # 定义内部逻辑：如果四舍五入到2位后等于0，则视为正数（显示+ 0.00）
    def get_parts(v):
        sign = "-" if round(v, 2) < 0 else "+"
        return sign, abs(v)

    sa, va = get_parts(a)
    sb, vb = get_parts(b)
    sc, vc = get_parts(c)
    sd, vd = get_parts(d)

    # 注意：第一个项 A 如果是正数，通常不需要前面的 + 号，可以做个小判断
    prefix = f"{sa} " if sa == "-" else ""
    
    return (f"P(t) = {prefix}{va:.2f} "
            f"{sb} {vb:.2f}*T {sc} {vc:.2f}*S({sn}) {sd} {vd:.2f}*P(t-1)")

# --- 2. 物理圆形提取函数 ---
def extract_circular_data(da, clat, clon, radius_km=10):
    """
    通过大圆距离掩码实现严格的 10km 圆形平均
    """
    # 建立经纬度网格
    lons, lats = np.meshgrid(da.lon, da.lat)
    
    # 物理距离计算 (考虑纬度缩放修正)
    # 1度纬度约 111.1km; 1度经度约 111.1 * cos(lat) km
    dx = (lons - clon) * 111.1 * np.cos(np.radians(clat))
    dy = (lats - clat) * 111.1
    dist = np.sqrt(dx**2 + dy**2)
    
    # 圆形掩码: 仅取距离中心 <= 10km 的像元
    mask = dist <= radius_km
    
    # 检查是否有有效像元落在圆内
    if not np.any(mask):
        # 如果圆太小没包住格点中心，回退到最近点
        return normalize_series(da.sel(lat=clat, lon=clon, method='nearest').values)
    
    # 空间维度平均 (支持 3D 数组 [time, lat, lon])
    v = da.values[:, mask].mean(axis=1)
    
    # 摄氏度转换
    if np.nanmean(v) > 200: v -= 273.15
    return normalize_series(v)

# --- 修正版空间分布图函数 (彻底移除所有文字标注，仅画圆形 Buffer 和样本点) ---
def create_comprehensive_map(df_full, shp_path, dem_path, out_file):
    print(f"🔹 正在生成精简版分布图 (仅画圆圈和点)...")
    fig = plt.figure(figsize=(16, 12)) # 大尺寸画幅保证比例协调
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    
    # 1. 找回经纬度刻度 (大号字体，清晰醒目)
    gl = ax.gridlines(draw_labels=True, linewidth=0.6, color='gray', alpha=0.4, linestyle='--')
    gl.top_labels = False   # 关闭顶部
    gl.right_labels = False # 关闭右侧
    gl.xlabel_style = {'size': 16, 'fontweight': 'bold'} # 放大标签字体
    gl.ylabel_style = {'size': 16, 'fontweight': 'bold'}

    # 绘制晕渲地形底图
    try:
        with rasterio.open(dem_path) as dem:
            ls = LightSource(azdeg=315, altdeg=45)
            extent = [dem.bounds.left, dem.bounds.right, dem.bounds.bottom, dem.bounds.top]
            ax.imshow(ls.shade(dem.read(1), cmap=plt.cm.terrain, blend_mode='soft'),
                      origin='upper', extent=extent, transform=ccrs.PlateCarree(), zorder=1)
    except: ax.stock_img()
    
    # 绘制行政边界
    if os.path.exists(shp_path):
        gpd.read_file(shp_path).boundary.plot(ax=ax, color='black', linewidth=1.5, transform=ccrs.PlateCarree(), zorder=3)
    
    for gid, gp in df_full.groupby('group'):
        clon, clat = gp['lon'].mean(), gp['lat'].mean()
        # 严格的橙色虚线圆形 Buffer (加粗线宽，清晰无遮挡)
        ax.add_patch(Circle((clon, clat), 0.09, transform=ccrs.PlateCarree(), 
                            facecolor='none', edgecolor='orange', linestyle='-', linewidth=1.0, alpha=1.0, zorder=5))

    for _, row in df_full.iterrows():
        ax.scatter(row['lon'], row['lat'], s=5, facecolors='red', edgecolors='red', linewidth=0.1, zorder=6, transform=ccrs.PlateCarree())
    
    legend_elements = [
        # 说明圆圈：实线，橙色，无填充
        Line2D([0], [0], color='orange', linestyle='None', linewidth=1.0, alpha=1.0,
               marker='o', markersize=15, markerfacecolor='none', markeredgecolor='orange',
               label='Proxy Group Clustering Area'),
        # 说明红点：散点，红色，实心，s=50 (在图例中放大显示)
        Line2D([0], [0], color='none', marker='o', markersize=8, 
               markerfacecolor='red', markeredgecolor='red', linewidth=0,
               label='Proxy Sample Location')
    ]

    ax.legend(handles=legend_elements, loc='lower left', bbox_to_anchor=(0.02, 0.02),
              fontsize=12, frameon=True, framealpha=0.8,  title_fontsize=14)
        
    # 优化标题与间距
    ax.set_title('Spatial Proxy Sample Groups', fontsize=28, pad=15, fontweight='bold')
    
    # 强化网格线
    plt.grid(True, alpha=0.5, linestyle='--')
    
    # 自动调整布局防止标题被切掉
    plt.tight_layout()
    
    # 保存图片 (dpi=300 保证高质量矢量图效果)
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 优化版分布图已保存至: {out_file}")

# --- 4. 数据对齐与聚类 ---
print("🔹 步骤 1: 加载 100 行数据并执行对齐...")
files = glob.glob(os.path.join(PROXY_DIR, '*.txt'))
records = []
for f in files:
    parts = os.path.basename(f).replace('.txt', '').split('_')
    raw = np.loadtxt(f)
    records.append({'lat': float(parts[0]), 'lon': float(parts[1]), 'id': parts[-1], 'p_curr': raw[1:], 'p_lag': raw[:-1]})

df = pd.DataFrame(records)
dist_matrix = haversine_distances(np.radians(df[['lat', 'lon']].values))
df['group'] = AgglomerativeClustering(n_clusters=None, distance_threshold=10/6371.0, metric='precomputed', linkage='average').fit(dist_matrix).labels_

create_comprehensive_map(df, SHP_FILE_PATH, DEM_FILE_PATH, os.path.join(EXP_OUT_DIR, 'Final_Map.png'))

# --- 5. TPHH 准备 ---
print("🔹 步骤 2: 提取 TPHH 季节场...")
tphh_full = xr.concat([xr.open_dataset(TPHH_HIST).sel(time=slice('1901','1978')), 
                       xr.open_dataset(TPHH_MOD).sel(time=slice('1979','2000'))], dim='time')
def get_gs(ds, months, var):
    return ds.sel(time=ds.time.dt.month.isin(months))[var].groupby('time.year').mean(dim='time').sel(year=slice(1902, 2000))

T_JJA = get_gs(tphh_full, [6,7,8], 'temp')
S_AMJ = get_gs(tphh_full, [4,5,6], 'shum')
S_MJJ = get_gs(tphh_full, [5,6,7], 'shum')
S_JJA = get_gs(tphh_full, [6,7,8], 'shum')

# --- 6. 三元回归与绘图 ---
print("🔹 步骤 3: 严格圆形提取与标准化回归...")
for gid, group in df.groupby('group'):
    clat, clon = group['lat'].mean(), group['lon'].mean()
    
    P_Y = normalize_series(np.nanmean(np.stack(group['p_curr'].values), axis=0))
    P_L = normalize_series(np.nanmean(np.stack(group['p_lag'].values), axis=0))

    # 执行 10km 圆形提取
    vT = extract_circular_data(T_JJA, clat, clon, radius_km=10)
    vS_list = [extract_circular_data(S_AMJ, clat, clon, radius_km=10), 
               extract_circular_data(S_MJJ, clat, clon, radius_km=10),
               extract_circular_data(S_JJA, clat, clon, radius_km=10)]
    s_names = ['AMJ', 'MJJ', 'JJA']

    for ex_idx in range(3):
        S_D, sn = vS_list[ex_idx], s_names[ex_idx]
        mask = ~np.isnan(P_Y) & ~np.isnan(vT) & ~np.isnan(S_D) & ~np.isnan(P_L)
        valid_yrs = mask.sum()
        if valid_yrs < 15: continue
        
        X = np.column_stack([vT[mask], S_D[mask], P_L[mask]])
        reg = LinearRegression().fit(X, P_Y[mask])
        A, [B, C, D] = reg.intercept_, reg.coef_
        P_FIT = np.full(99, np.nan); P_FIT[mask] = reg.predict(X)
        
        ps = pd.Series(P_Y).rolling(11, center=True, min_periods=5).mean()
        fs = pd.Series(P_FIT).rolling(11, center=True, min_periods=5).mean()
        vi = ps.notna() & fs.notna()
        
        if vi.sum() > 10:
            cr, p_val = pearsonr(ps[vi], fs[vi])
            p_str = "< 0.001" if p_val < 0.001 else f"= {p_val:.3f}"
        else:
            cr, p_str = 0, "= NaN"

        # 绘图逻辑
        plt.figure(figsize=(18, 10))
        plt.ylim(-3.5, 3.5); plt.tick_params(axis='both', which='major', labelsize=24)
        plt.plot(years_reg, P_Y, color='gray', alpha=0.4, label='Proxy (Annual Normalized)')
        plt.plot(years_reg, P_FIT, color='tomato', alpha=0.4, label='Ternary Fitted')
        plt.plot(years_reg, ps, color='black', linewidth=4, label='Proxy (11-yr Smooth)')
        plt.plot(years_reg, fs, color='red', linewidth=4, linestyle='--', label='Fitted (11-yr Smooth)')
        
        eq_str = format_eq(A, B, C, D, sn)
        

        plt.title(f"Group {int(gid)} ({clat:.2f}N, {clon:.2f}E)\n{eq_str} | Corr: {cr:.3f}, p {p_str}", 
                  fontsize=26, pad=20, fontweight='bold')
        
        plt.xlabel("Year", fontsize=28, labelpad=15); plt.ylabel("Normalized Value", fontsize=28, labelpad=15)
        plt.legend(loc='upper left', ncol=2, fontsize=16, frameon=True, shadow=True, markerscale=1.5)
        plt.grid(True, alpha=0.5, linestyle='--'); plt.tight_layout()
        plt.savefig(os.path.join(EXP_OUT_DIR, f'Group_{int(gid)}_Exp{ex_idx+1}_{sn}.png'), dpi=200); plt.close()

print(f"✅ 处理完成。已启用物理圆形提取逻辑。")