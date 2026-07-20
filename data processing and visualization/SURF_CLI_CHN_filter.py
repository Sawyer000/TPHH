import os
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import xarray as xr
import numpy as np
import warnings
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import rasterio
from matplotlib.colors import LightSource

def dms_to_decimal(dms_str):
    dms_str = str(dms_str).strip()
    if not dms_str or dms_str in ['nan', 'None']: 
        return np.nan
    direction = dms_str[-1].upper()
    val_str = dms_str[:-1]
    if len(val_str) < 3: return np.nan
    degrees = float(val_str[:-2])
    minutes = float(val_str[-2:])
    decimal = degrees + minutes / 60.0
    if direction in ['S', 'W']: decimal = -decimal
    return decimal

def calculate_shum(df):
    valid_mask = df['TEMP'].notna() & df['PRS'].notna() & df['RHU'].notna()
    df['SHUM'] = np.nan
    
    if valid_mask.sum() > 0:
        valid_df = df[valid_mask]
        
        t_celsius = valid_df['TEMP'].values
        p_hpa = valid_df['PRS'].values
        rh_percent = valid_df['RHU'].values
        
        t_kelvin = t_celsius + 273.15
        
        es = 6.11 * np.exp(19.8311 - 5416.88 / t_kelvin)
        
        ea = (rh_percent / 100.0) * es
        
        epsilon = 0.62
        MR = (epsilon * ea) / (p_hpa - ea)
        shum = MR / (1.0 + MR)
        
        shum = shum * 1000.0
        
        df.loc[valid_mask, 'SHUM'] = shum
            
    return df

def create_enhanced_map(gdf_pre79, gdf_post79_only, shp_file_path, dem_file_path, output_map_file):
    print(f"\n步骤 5: 创建最终保留站点的分布图 '{output_map_file}'...")
    
    plt.rcParams['font.size'] = 14
    
    fig = plt.figure(figsize=(14, 12)) 
    projection = ccrs.PlateCarree()
    ax = fig.add_subplot(1, 1, 1, projection=projection)
    
    try:
        with rasterio.open(dem_file_path) as dem_dataset:
            elevation = dem_dataset.read(1)
            dem_extent = [dem_dataset.bounds.left, dem_dataset.bounds.right,
                          dem_dataset.bounds.bottom, dem_dataset.bounds.top]
            ax.set_extent(dem_extent, crs=projection)
            
            ls = LightSource(azdeg=315, altdeg=45)
            rgb = ls.shade(elevation, cmap=plt.cm.terrain, blend_mode='soft')
            ax.imshow(rgb, origin='upper', extent=dem_extent, transform=projection)
    except Exception as e:
        print(f"  - 警告: 无法处理DEM文件。将跳过底图绘制。")

    ax.add_feature(cfeature.RIVERS.with_scale('10m'), linewidth=1.0, edgecolor='#74a9cf')
    
    gl = ax.gridlines(draw_labels=True, linewidth=0.8, color='gray', alpha=0.4, linestyle='--')
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {'size': 16} 
    gl.ylabel_style = {'size': 16} 

    try:
        tp_boundary = gpd.read_file(shp_file_path)
        tp_boundary.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=2.0,
                         transform=projection, label='TP Boundary')
    except Exception as e:
        print(f"  - 无法绘制Shapefile。")

    if not gdf_pre79.empty:
        gdf_pre79.plot(ax=ax, marker='o', color='red', markersize=80, edgecolor='black',
                       transform=projection, label=f'Stations (including pre-1979 records) (N={len(gdf_pre79)})')
                       
    if not gdf_post79_only.empty:
        gdf_post79_only.plot(ax=ax, marker='^', color='blue', markersize=100, edgecolor='black',
                             transform=projection, label=f'Stations (Post-1979 records only) (N={len(gdf_post79_only)})')

    ax.set_title('Spatial Distribution of Meteorological Stations in the Tibetan Plateau', 
                 fontsize=20, pad=20)
    
    ax.legend(loc='lower left', fontsize=16, frameon=True, shadow=True)

    plt.savefig(output_map_file, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  - 优化后的地图已保存。")

def plot_station_timeseries(station_data, station_id, output_dir):
    if station_data.empty: return
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    vars_to_plot = [
        ('TEMP', 'Temperature (Celsius)', '#d62728'),
        ('PRS', 'Pressure (hPa)', '#1f77b4'),
        ('RHU', 'Relative Humidity (%)', '#2ca02c'),
        ('SHUM', 'Specific Humidity (g/kg)', '#9467bd')
    ]
    
    for ax, (var, ylabel, color) in zip(axes, vars_to_plot):
        if var in station_data.columns and station_data[var].notna().any():
            ax.plot(station_data['time'], station_data[var], marker='.', linestyle='-', 
                    markersize=3, color=color, linewidth=1, label=f'Monthly {var}')
        ax.set_ylabel(ylabel, fontsize=12)
        ax.grid(True, linestyle='--', linewidth=0.5)
        ax.legend(loc='upper right')
        
    ax.tick_params(axis='both', which='major', labelsize=12)
    axes[-1].set_xlabel("Date", fontsize=12)
    # 避开中文字体报错，标题只用英文和纯数字站号
    fig.suptitle(f"Multi-variable Time Series for Station ID: {station_id}", fontsize=26)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    
    output_filename = f"{station_id}_multivars_timeseries.png"
    plt.savefig(os.path.join(output_dir, output_filename), dpi=300)
    plt.close(fig)

def get_period_metadata(df, base_meta, variables):
    meta = base_meta.copy()
    for var in variables:
        valid_mask = df[var].notna()
        valid_count = valid_mask.sum()
        meta[f'{var}_有效数据月数'] = valid_count
        if valid_count > 0:
            meta[f'{var}_起始时间(月)'] = df.loc[valid_mask, 'time'].min().strftime('%Y%m')
            meta[f'{var}_终止时间(月)'] = df.loc[valid_mask, 'time'].max().strftime('%Y%m')
        else:
            meta[f'{var}_起始时间(月)'] = np.nan
            meta[f'{var}_终止时间(月)'] = np.nan
    return meta

def main():
    # --- 1. 路径与参数配置 ---
    meta_excel_path = 'SURF_CLI_CHN_MON_HOMO/SURF_CLI_CHN_TEM_MON_HOMO/documents/SURF_CLI_CHN_TEM_MON_HOMO_STATION.xls'
    shapefile_path = 'TPBoundary_HF/TPBoundary_HF.shp'
    dem_file_path = '../GEE_MOD09GQ/NASA_DEM_TP.tif' 
    
    dir_tem = 'SURF_CLI_CHN_MON_HOMO/SURF_CLI_CHN_TEM_MON_HOMO/datasets/Tave/'
    dir_prs = 'SURF_CLI_CHN_MON_HOMO/SURF_CLI_CHN_PRS_MON_HOMO/metadata/'
    dir_rhu = 'SURF_CLI_CHN_MON_HOMO/SURF_CLI_CHN_RHU_MON_HOMO/datasets/'
    
    out_nc_hist = 'SURF_CLI_CHN_MON_HOMO/TP_stations_monthly_allvars_pre1978.nc'
    out_nc_mod = 'SURF_CLI_CHN_MON_HOMO/TP_stations_monthly_allvars_post1979.nc'
    out_meta_hist = 'SURF_CLI_CHN_MON_HOMO/TP_stations_meta_pre1978.xlsx'
    out_meta_mod = 'SURF_CLI_CHN_MON_HOMO/TP_stations_meta_post1979.xlsx'
    output_map_file = 'SURF_CLI_CHN_MON_HOMO/stations_multivars_in_TP_map.png'
    timeseries_output_dir = 'SURF_CLI_CHN_MON_HOMO/station_multivars_timeseries_plots'
    
    base_meta_cols = ['区站号', '档案号', '站名', '省份', '站点类型', '纬度(度分)', '经度(度分)', '观测场拔海高度(0.1米)', '气压感应器拔海高度(0.1米)']
    target_vars = ['TEMP', 'PRS', 'RHU', 'SHUM']

    print("步骤 1: 读取站点信息并解析经纬度...")
    df_meta = pd.read_excel(meta_excel_path)
    df_meta.rename(columns={'纬度（度分）': '纬度(度分)', '经度（度分）': '经度(度分)'}, inplace=True)
    df_meta['区站号'] = df_meta['区站号'].apply(lambda x: str(int(float(x))) if pd.notnull(x) else x)
    df_meta['lat_dec'] = df_meta['纬度(度分)'].apply(dms_to_decimal)
    df_meta['lon_dec'] = df_meta['经度(度分)'].apply(dms_to_decimal)
    df_meta.dropna(subset=['lat_dec', 'lon_dec'], inplace=True)

    print("步骤 2: 空间过滤，提取青藏高原范围内的站点...")
    tp_boundary = gpd.read_file(shapefile_path).to_crs(epsg=4326)
    geometry = [Point(xy) for xy in zip(df_meta['lon_dec'], df_meta['lat_dec'])]
    gdf_stations = gpd.GeoDataFrame(df_meta, geometry=geometry, crs="EPSG:4326")
    points_inside_tp = gpd.sjoin(gdf_stations, tp_boundary, how='inner', predicate='within')
    print(f"  - 共锁定 {len(points_inside_tp)} 个位于青藏高原的站点。")

    print("步骤 3: 读取多要素数据、切分时段、提取细化元数据并绘图...")
    os.makedirs(timeseries_output_dir, exist_ok=True)
    hist_data_list, mod_data_list = [], []
    hist_meta_records, mod_meta_records = [], []
    valid_stations_with_data = set()

    for idx, row in points_inside_tp.iterrows():
        station_id = str(row['区站号'])
        file_tem = os.path.join(dir_tem, f"SURF_CLI_CHN_TEM_MON_HOMO_Tave_{station_id}.txt")
        file_prs = os.path.join(dir_prs, f"SURF_CLI_CHN_PRS_MON_HOMO_V1_{station_id}.txt")
        file_rhu = os.path.join(dir_rhu, f"SURF_CLI_CHN_RHU_MON_HOMO_{station_id}.txt")
        
        # A. 温度
        df_tem = pd.DataFrame(columns=['Year', 'Month', 'TEMP'])
        if os.path.exists(file_tem):
            df_tem = pd.read_csv(file_tem, sep=r'\s+', names=['Year', 'Month', 'TEMP'])
            df_tem['TEMP'] = df_tem['TEMP'].replace([-999.0, 999999, 99999], np.nan)
            df_tem['TEMP'] = df_tem['TEMP'].where((df_tem['TEMP'] >= -60) & (df_tem['TEMP'] <= 60), np.nan)
            
        # B. 气压
        df_prs = pd.DataFrame(columns=['Year', 'Month', 'PRS'])
        if os.path.exists(file_prs):
            df_prs = pd.read_csv(file_prs, sep=r'\s+', skiprows=1)
            df_prs.rename(columns={'Mon': 'Month'}, inplace=True)
            df_prs['PRS'] = df_prs['PRS'].replace([-999.0, 999999, 99999], np.nan)
            df_prs['PRS'] = df_prs['PRS'].where((df_prs['PRS'] >= 300) & (df_prs['PRS'] <= 1100), np.nan)
                
        # C. 相对湿度
        df_rhu = pd.DataFrame(columns=['Year', 'Month', 'RHU'])
        if os.path.exists(file_rhu):
            df_rhu = pd.read_csv(file_rhu, sep=r'\s+', names=['Year', 'Month', 'RHU'])
            df_rhu['RHU'] = df_rhu['RHU'].replace([-999.0, 999999, 99999], np.nan)
            df_rhu['RHU'] = df_rhu['RHU'].where((df_rhu['RHU'] >= 0) & (df_rhu['RHU'] <= 100), np.nan)

        if df_tem.empty and df_prs.empty and df_rhu.empty: continue

        # D. 拼接三表并计算时间
        df_merge = pd.merge(df_tem, df_prs, on=['Year', 'Month'], how='outer')
        df_merge = pd.merge(df_merge, df_rhu, on=['Year', 'Month'], how='outer')
        df_merge.dropna(subset=['Year', 'Month'], inplace=True)
        df_merge['Year'] = df_merge['Year'].astype(int)
        df_merge['Month'] = df_merge['Month'].astype(int)
        df_merge['time'] = pd.to_datetime(df_merge[['Year', 'Month']].assign(DAY=1))
        df_merge['station'] = station_id
        
        # E. 计算比湿
        df_merge = calculate_shum(df_merge)
        df_clean = df_merge[['time', 'station', 'TEMP', 'PRS', 'RHU', 'SHUM']].copy()

        # === 全局综合折线图绘图 ===
        if df_clean[target_vars].notna().any().any():
            valid_stations_with_data.add(station_id)
            plot_station_timeseries(df_clean, station_id, timeseries_output_dir)

        # F. 拆分时段与独立统计
        base_meta_dict = row[base_meta_cols].to_dict()

        # 处理历史 (<= 1978)
        df_hist = df_clean[df_clean['time'].dt.year <= 1978].copy()
        if df_hist[target_vars].notna().any().any():
            hist_data_list.append(df_hist)
            hist_meta_records.append(get_period_metadata(df_hist, base_meta_dict, target_vars))
            
        # 处理现代 (>= 1979)
        df_mod = df_clean[df_clean['time'].dt.year >= 1979].copy()
        if df_mod[target_vars].notna().any().any():
            mod_data_list.append(df_mod)
            mod_meta_records.append(get_period_metadata(df_mod, base_meta_dict, target_vars))

    print("\n步骤 4: 整合并生成 NetCDF 和 Excel 文件...")
    def save_to_nc(data_list, meta_records, nc_out_path):
        if not data_list: return
        df_all = pd.concat(data_list, ignore_index=True)
        df_all.rename(columns={'TEMP': 'temp', 'PRS': 'pres', 'RHU': 'rhu', 'SHUM': 'shum'}, inplace=True) 
        ds = xr.Dataset.from_dataframe(df_all.set_index(['time', 'station']))
        
        ds['temp'].attrs = {'units': 'Celsius', 'long_name': 'Monthly Mean Temperature'}
        ds['pres'].attrs = {'units': 'hPa', 'long_name': 'Monthly Mean Surface Pressure'}
        ds['rhu'].attrs = {'units': 'Percent', 'long_name': 'Monthly Mean Relative Humidity'}
        ds['shum'].attrs = {'units': 'g/kg', 'long_name': 'Monthly Mean Specific Humidity'}
        
        df_coords = pd.DataFrame(meta_records).set_index('区站号')
        station_order = ds.station.values
        ds = ds.assign_coords({
            'latitude': ('station', [dms_to_decimal(df_coords.loc[s, '纬度(度分)']) for s in station_order]),
            'longitude': ('station', [dms_to_decimal(df_coords.loc[s, '经度(度分)']) for s in station_order])
        })
        ds.to_netcdf(nc_out_path)
        print(f"  - 成功保存 NC 文件: {nc_out_path}")

    save_to_nc(hist_data_list, hist_meta_records, out_nc_hist)
    if hist_meta_records:
        pd.DataFrame(hist_meta_records).to_excel(out_meta_hist, index=False)
        print(f"  - 成功保存元数据表: {out_meta_hist}")

    save_to_nc(mod_data_list, mod_meta_records, out_nc_mod)
    if mod_meta_records:
        pd.DataFrame(mod_meta_records).to_excel(out_meta_mod, index=False)
        print(f"  - 成功保存元数据表: {out_meta_mod}")

    if valid_stations_with_data:
        # 1. 提取存在 1978年以前数据 的站点ID集合
        hist_station_ids = set([rec['区站号'] for rec in hist_meta_records])
        # 2. 提取存在 1979年及以后数据 的站点ID集合
        mod_station_ids = set([rec['区站号'] for rec in mod_meta_records])
        
        # “只有” 79年及以后数据的站点 = (现代站点) 减去 (历史站点)
        post79_only_ids = mod_station_ids - hist_station_ids
        
        # 根据拆分好的集合对地图数据源 GeoDataFrame 进过滤
        gdf_pre79 = points_inside_tp[points_inside_tp['区站号'].isin(hist_station_ids)]
        gdf_post79_only = points_inside_tp[points_inside_tp['区站号'].isin(post79_only_ids)]
        
        # 调用更新后的画图函数
        create_enhanced_map(gdf_pre79, gdf_post79_only, shapefile_path, dem_file_path, output_map_file)

    print("\n所有处理已完成！")

if __name__ == '__main__':
    main()