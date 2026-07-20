# fig_01_study_area.py

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import rasterio
from matplotlib.colors import LightSource
import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec

# --- 配置部分 ---
DEM_FILE_PATH = '../GEE_MOD09GQ/NASA_DEM_TP.tif'
SHP_FILE_PATH = 'TPBoundary_HF/TPBoundary_HF.shp'
OUTPUT_FILE = 'Fig01_Study_Area.pdf'

# 主图显示范围 (青藏高原)
TP_EXTENT = [72.04, 105.6455, 25.7455, 41.2]  # [lon_min, lon_max, lat_min, lat_max]

# --- 绘图 ---
print("Generating Figure 1: Study Area...")
aspect_ratio = (TP_EXTENT[1] - TP_EXTENT[0]) / (TP_EXTENT[3] - TP_EXTENT[2])
fig = plt.figure(figsize=(16, 8)) 
gs = gridspec.GridSpec(1, 2, width_ratios=[1.35, 1])

'''
# --- 子图1: 青藏高原地形主图 ---
ax1 = fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree())
ax1.set_extent(TP_EXTENT, crs=ccrs.PlateCarree())
ax1.set_title('Topography of the Tibetan Plateau', fontsize=14)

# 添加地形晕渲背景
try:
    with rasterio.open(DEM_FILE_PATH) as dem_dataset:
        elevation = dem_dataset.read(1)
        dem_extent = [dem_dataset.bounds.left, dem_dataset.bounds.right, 
                      dem_dataset.bounds.bottom, dem_dataset.bounds.top]
        ls = LightSource(azdeg=315, altdeg=45)
        rgb = ls.shade(elevation, cmap=plt.cm.terrain, blend_mode='soft')
        ax1.imshow(rgb, origin='upper', extent=dem_extent, transform=ccrs.PlateCarree())
        print("DEM hillshade added.")
except Exception as e:
    ax1.stock_img() # 如果DEM失败，则使用自带背景
    print(f"Could not process DEM file '{DEM_FILE_PATH}'. Using stock image instead. Error: {e}")

# 添加地理要素
#ax1.add_feature(cfeature.BORDERS, linestyle=':')
ax1.add_feature(cfeature.RIVERS.with_scale('10m'), linewidth=0.8, edgecolor='#74a9cf')
gl1 = ax1.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
gl1.top_labels = False
gl1.right_labels = False

# 叠加边界
try:
    tp_boundary = gpd.read_file(SHP_FILE_PATH)
    print("Shapefile loaded. Original CRS:", tp_boundary.crs)

    # 将 shapefile 重投影到 PlateCarree (EPSG:4326) 坐标系
    tp_boundary_proj = tp_boundary.to_crs(epsg=4326)
    print("Shapefile reprojected to EPSG:4326.")

    # 使用重投影后的数据进行绘制
    tp_boundary_proj.plot(ax=ax1, edgecolor='black', facecolor='none', linewidth=1.2, transform=ccrs.PlateCarree())

    print("Tibetan Plateau boundary added.")
except Exception as e:
    print(f"Could not plot shapefile '{SHP_FILE_PATH}'. Skipping boundary. Error: {e}")
'''
ax1 = fig.add_subplot(gs[0])
img = mpimg.imread('./SURF_CLI_CHN_MON_HOMO/stations_multivars_in_TP_map.png')
ax1.imshow(img)
ax1.axis('off')
ax1.set_adjustable('datalim')
ax1.set_anchor('N')

ax2 = fig.add_subplot(1, 2, 2, projection=ccrs.Orthographic(central_longitude=90, central_latitude=35))
ax2.set_title('Geographical Location', fontsize=18)

# 使用 stock_img() 添加内置的、无需下载的背景图
ax2.stock_img()

ax2.add_feature(cfeature.COASTLINE)
#ax2.add_feature(cfeature.BORDERS, linestyle=':')

# 突出显示青藏高原区域
min_lon, max_lon, min_lat, max_lat = TP_EXTENT
# 定义一个多边形来表示研究区域
box_poly = mpatches.Polygon(xy=[[min_lon, min_lat], [max_lon, min_lat], [max_lon, max_lat], [min_lon, max_lat]],
                            facecolor='red',
                            alpha=0.4,
                            transform=ccrs.PlateCarree())
ax2.add_patch(box_poly)
ax2.gridlines(linestyle='--')


# --- 保存图像 ---
plt.subplots_adjust(wspace=0.05, left=0.05, right=0.95, top=0.9, bottom=0.1)
#plt.tight_layout(pad=3.0)
plt.savefig(OUTPUT_FILE, bbox_inches='tight')
plt.show()

print(f"Figure 1 saved to {OUTPUT_FILE}")