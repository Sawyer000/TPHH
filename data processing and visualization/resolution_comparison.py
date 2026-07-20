import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import xarray as xr

# --- 配置部分 ---
lat_range = slice(41.2, 25.7455)
lon_range = slice(72.04, 105.6455)
CRU_FILE = './data/tmp/cru_ts4.08.1901.2023.tmp.dat.nc'
TPMFD_FILE = '../TPMFD/TPMFD/temp/monthly/tpmfd_temp_m_202308.nc'
VARIABLE_NAME = 'tmp'  # 以温度为例
CMAP = 'coolwarm'
OUTPUT_FILE = 'Resolution_Comparison.png'

# --- 绘图 ---
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 16
print("Generating Figure 5: Resolution Comparison...")
fig, axes = plt.subplots(1, 2, figsize=(16, 7), subplot_kw={'projection': ccrs.PlateCarree()})

# 加载数据
ds_cru = xr.open_dataset(CRU_FILE).sel(
            time=slice("2023-08-01", "2023-08-31"),
            lon=slice(lon_range.start, lon_range.stop), 
            lat=slice(lat_range.stop, lat_range.start)
        )
ds_tpmfd = xr.open_dataset(TPMFD_FILE).sel(
            longitude=slice(lon_range.start, lon_range.stop), 
            latitude=slice(lat_range.start, lat_range.stop)
        )
data_cru = ds_cru[VARIABLE_NAME].squeeze('time', drop=True)
# 假设TPMFD的温度变量名为'temp'
data_tpmfd = ds_tpmfd['temp'] - 273.15

# 关键：计算统一的颜色范围
vmin = min(data_cru.min().item(), data_tpmfd.min().item())
vmax = max(data_cru.max().item(), data_tpmfd.max().item())

# --- 子图1: CRU数据 ---
ax1 = axes[0]
data_cru.plot.pcolormesh(ax=ax1, transform=ccrs.PlateCarree(), cmap=CMAP, vmin=vmin, vmax=vmax,
                        add_colorbar=False)
ax1.coastlines()
gl1 = ax1.gridlines(draw_labels=True, linestyle='--')
gl1.top_labels = False
gl1.right_labels = False
gl1.xlabel_style = {'size': 14} 
gl1.ylabel_style = {'size': 14}
ax1.set_title('CRU Data (0.5° x 0.5° Resolution)', fontsize=18)

# --- 子图2: TPMFD数据 ---
ax2 = axes[1]
tpmfd_plot = data_tpmfd.plot.pcolormesh(ax=ax2, transform=ccrs.PlateCarree(), cmap=CMAP, vmin=vmin, vmax=vmax,
                          add_colorbar=False)
ax2.coastlines()
gl2 = ax2.gridlines(draw_labels=True, linestyle='--')
gl2.top_labels = False
gl2.right_labels = False
gl1.xlabel_style = {'size': 14} 
gl1.ylabel_style = {'size': 14}
ax2.set_title('TPMFD Data (1/30° x 1/30° Resolution)', fontsize=18)

# --- 关键修改：手动调整布局并创建独立的颜色条 ---

# 1. 调整子图布局，为右侧的颜色条留出空间
# subplots_adjust参数: left, bottom, right, top 是子图区域占整个画布的比例
# wspace 是子图之间的宽度间距
plt.subplots_adjust(left=0.05, right=0.9, bottom=0.1, top=0.9, wspace=0.1)

# 2. 在图的右侧创建一个新的、专门用于颜色条的坐标轴
# [left, bottom, width, height] 都是相对于整个画布(0-1)的比例
cbar_ax = fig.add_axes([0.92, 0.27, 0.02, 0.46]) # <-- [距离左边, 距离底边, 宽度, 高度]

# 3. 在这个新的坐标轴上创建颜色条
cbar = fig.colorbar(tpmfd_plot, cax=cbar_ax, label='Temperature (°C)')

# --- 保存图像 ---
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches='tight')
plt.show()

print(f"Figure 5 saved to {OUTPUT_FILE}")