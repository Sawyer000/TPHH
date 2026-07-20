# fig_11_comparison_other_products.py

from pathlib import Path
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd

from taylor_diagram_utils import (
    calculate_taylor_stats, open_dataset_robustly, slice_dataset, get_time_intersection, get_resolution_metric,
    convert_units, filter_grid_by_shp, standardize_coords, harmonize_lon_grid, ensure_unique_coords
)
from taylor_diagram import TaylorDiagram

OUTPUT_DIR = Path('./talyor_diagram_comparison_other_products/')
SHP_FILE_PATH = 'TPBoundary_HF/TPBoundary_HF.shp'
LAT_BOUNDS = (25.7455, 41.2)
LON_BOUNDS = (72.04, 105.6455)
TARGET_UNITS = {'temp': '°C', 'pres': 'hPa', 'shum': 'g/kg'}

# Defines each analysis to run: the variable and its reference dataset
ANALYSES = [
    {'variable': 'temp', 'reference': '20CRv3'},
    {'variable': 'temp', 'reference': 'ERA5-land'},
    {'variable': 'temp', 'reference': 'CRU'},
    {'variable': 'shum', 'reference': '20CRv3'},
    {'variable': 'shum', 'reference': 'ERA5-land'},
    {'variable': 'pres', 'reference': '20CRv3'},
    {'variable': 'pres', 'reference': 'ERA5-land'},
]

ALL_DATASETS = {
    'TPHH': {'path': './1901-1978/cru_2_tpmfd_3var_grid_norm_V2.1/reconstructed_1901-1978_ensemble_mean_cru_2_tpmfd_3var_grid_norm_V2.1.nc', 'var_map': {'temp': 'temp', 'shum': 'shum', 'pres': 'pres'}},
    'CRU': {'path': './cru_ts4.08.1901.2023.tmp.dat_startofmonth.nc', 'var_map': {'temp': 'tmp'}},
    'CRU-Derived': {'path': './cru_ts4.08.1950-1978.tmp_shum_combined.nc', 'var_map': {'shum': 'shum'}},
    'ERA5-land': {'path': './ERA5-land_1950-1978_with_shum_TP.nc', 'var_map': {'temp': 't2m', 'shum': 'shum', 'pres': 'sp'}},
    '20CRv3': {'path': '20CRv3/air_pres_shum.mon.mean.nc', 'var_map': {'temp': 'air', 'shum': 'shum', 'pres': 'pres'}},
    'JRA-3Q': {'path': 'JRA-3Q/JRA3Q_1.25deg_monthly_1948-1978_merged.nc', 'var_map': {'pres': 'pres-sfc-an-ll125-mn', 'temp': 'tmp2m-hgt-an-ll125-mn', 'shum': 'spfh2m-hgt-an-ll125-mn'}},
    'NCEP/NCAR R1': {'path': 'NCEP-NCAR_R1/air_pres_shum.mon.mean.nc', 'var_map': {'temp': 'air', 'shum': 'shum', 'pres': 'pres'}},
    'UDEL Temperature': {'path': 'UDEL_Temperature/air.mon.mean.v501.nc', 'var_map': {'temp': 'air'}},
    #'TerraClimate': {'path': './TerraClimate_Derived_shum.nc', 'var_map': {'shum': 'shum'}},
    'Peng, S. (2019).': {'path': 'TP0.1°TEMP1901-2020/tmp_1901-1978_clipped_standard.nc', 'var_map': {'temp': 'tmp'}},
    'Yang, Y. (2023).': {'path': 'Yang,Y.,et.al./t2m_1901_2020.nc', 'var_map': {'temp': 't2m'}},
    'CESM2': {'path': 'CMIP6/CESM2_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps', 'shum': 'huss'}},
    'UKESM1-0-LL': {'path': 'CMIP6/UKESM1-0-LL_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps', 'shum': 'huss'}},
    'MPI-ESMl-2-HR': {'path': 'CMIP6/MPI-ESM1-2-HR_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps'}},
    'IPSL-CM6A-LR': {'path': 'CMIP6/IPSL-CM6A-LR_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps', 'shum': 'huss'}},
    'BCC-CSM2-MR': {'path': 'CMIP6/BCC-CSM2-MR_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps', 'shum': 'huss'}},
    'CanESM5': {'path': 'CMIP6/CanESM5_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps', 'shum': 'huss'}}
}

DATASET_STYLES = {
    'TPHH':               {'marker': 'o', 'color': '#e41a1c', 'markersize': 12, 'zorder': 10, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'CRU':                {'marker': 'd', 'color': '#bcbd22', 'markersize': 12, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'CRU-Derived':        {'marker': 'd', 'color': '#bcbd22', 'markersize': 12, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'ERA5-land':          {'marker': '^', 'color': '#4daf4a', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    '20CRv3':             {'marker': 's', 'color': '#377eb8', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'JRA-3Q':             {'marker': 'D', 'color': '#ff7f00', 'markersize': 10, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'NCEP/NCAR R1':       {'marker': 'v', 'color': '#f781bf', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'UDEL Temperature':   {'marker': 'P', 'color': '#a65628', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    #'TerraClimate':       {'marker': '4', 'color': '#984ea3', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'Peng, S. (2019).':   {'marker': 'X', 'color': '#999999', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'Yang, Y. (2023).':   {'marker': '8', 'color': '#17becf', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'CESM2':              {'marker': '>', 'color': '#1f77b4', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'UKESM1-0-LL':        {'marker': '<', 'color': '#ff7f0e', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'MPI-ESMl-2-HR':      {'marker': 'p', 'color': '#2ca02c', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'IPSL-CM6A-LR':       {'marker': 'H', 'color': '#d62728', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'BCC-CSM2-MR':        {'marker': 'h', 'color': '#9467bd', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5},
    'CanESM5':            {'marker': '+', 'color': '#8c564b', 'markersize': 12, 'markeredgewidth': 1.5, 'markeredgecolor': 'black'},
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load shapefile once
    try:
        shp_boundary = gpd.read_file(SHP_FILE_PATH).to_crs(epsg=4326)
    except Exception as e:
        print(f"❌ 严重错误: 无法加载shapefile '{SHP_FILE_PATH}'。脚本无法继续。错误: {e}")
        return

    # Loop through each defined analysis
    for analysis in ANALYSES:
        my_var, ref_name = analysis['variable'], analysis['reference']
        ref_info = ALL_DATASETS[ref_name]
        
        print(f"\n{'='*40}\n 分析任务: 变量='{my_var.upper()}', 参考='{ref_name}'\n{'='*40}")

        if my_var not in ref_info['var_map']:
            print(f"参考产品 {ref_name} 不含变量 {my_var}，跳过分析。")
            continue
        taylor_stats_results = {}
        try:
            with open_dataset_robustly(Path(ref_info['path'])) as ds_ref_full:
                ds_ref_decoded = xr.decode_cf(ds_ref_full)
                ds_ref_std = standardize_coords(ds_ref_decoded)
                ds_ref_harmonized = harmonize_lon_grid(ds_ref_std)
                da_ref_unified = convert_units(ds_ref_harmonized[ref_info['var_map'][my_var]], ref_name, my_var)
        except Exception as e:
            print(f"❌ 严重错误: 无法加载或处理参考文件 '{ref_info['path']}'。跳过此分析任务。错误: {e}")
            continue
        for comp_name, comp_info in ALL_DATASETS.items():
            if comp_name == ref_name: continue
            if my_var not in comp_info['var_map']:
                print(f"产品 {comp_name} 不含变量 {my_var}，跳过。")
                continue
            print(f"\n--- 正在对比: '{comp_name}' vs '{ref_name}' ---")
            try:
                with open_dataset_robustly(Path(comp_info['path'])) as ds_comp_full:
                    
                    ds_comp_decoded = xr.decode_cf(ds_comp_full)
                    if not isinstance(ds_comp_decoded.indexes['time'], pd.DatetimeIndex):
                        print(f"  - [💡 修正] 检测到非标日历 ({type(ds_comp_decoded.time.values[0])})，正在转换...")
                        new_times = [pd.Timestamp(year=t.year, month=t.month, day=1) for t in ds_comp_decoded.time.values]
                        ds_comp_decoded['time'] = new_times

                    if not isinstance(ds_ref_harmonized.indexes['time'], pd.DatetimeIndex):
                        new_ref_times = [pd.Timestamp(year=t.year, month=t.month, day=1) for t in ds_ref_harmonized.time.values]
                        ds_ref_harmonized['time'] = new_ref_times
                    ds_comp_std = standardize_coords(ds_comp_decoded)
                    ds_comp_harmonized = harmonize_lon_grid(ds_comp_std)
                    da_comp_raw = ds_comp_harmonized[comp_info['var_map'][my_var]]
                    da_comp_unified = convert_units(da_comp_raw, comp_name, my_var)
                    
                    common_time_slice = get_time_intersection(ds_ref_harmonized, ds_comp_harmonized, start_cap_year=1901, end_cap_year=1978)
                    print(f"  - Slice Object: {common_time_slice}") 
                    if not common_time_slice: continue
                    
                    ds_ref_time = da_ref_unified.sel(time=common_time_slice)
                    ds_comp_time = da_comp_unified.sel(time=common_time_slice)

                    ds_ref_time = ensure_unique_coords(ds_ref_time)
                    ds_comp_time = ensure_unique_coords(ds_comp_time)
                    metric_ref = get_resolution_metric(ds_ref_time)
                    metric_comp = get_resolution_metric(ds_comp_time)

                    if metric_ref <= metric_comp:
                        ds_high_res, ds_low_res = ds_ref_time, ds_comp_time
                        print(f"  - 网格匹配: {ref_name}(高分) -> {comp_name}(低分)")
                    else:
                        ds_high_res, ds_low_res = ds_comp_time, ds_ref_time
                        print(f"  - 网格匹配: {comp_name}(高分) -> {ref_name}(低分)")
                    	    
                    ds_high_res = ensure_unique_coords(ds_high_res)
                    ds_low_res = ensure_unique_coords(ds_low_res)
                    target_grid_rect = slice_dataset(ds_low_res, LAT_BOUNDS, LON_BOUNDS)
                    target_grid_filtered = filter_grid_by_shp(target_grid_rect, shp_boundary)

                    if 'lat' not in target_grid_filtered.dims or target_grid_filtered.lat.size == 0:
                        print("  - ⚠️ 警告: 过滤后无剩余格点，跳过对比。")
                        continue
                        
                    #if comp_name in ['CESM2', 'IPSL-CM6A-LR', 'BCC-CSM2-MR', 'CanESM5']:
                        #interp_data = ds_high_res.interp(lat=target_grid_filtered.lat, lon=target_grid_filtered.lon, method='linear')
                    #else:
                        #interp_data = ds_high_res.interp_like(target_grid_filtered, method='linear')
                    interp_data = ds_high_res.interp_like(target_grid_filtered, method='linear')
                    
                    if metric_ref <= metric_comp:
                        ref_data_final, comp_data_final = interp_data, target_grid_filtered
                    else:
                        comp_data_final, ref_data_final = interp_data, target_grid_filtered

                    std_dev, corr, _ = calculate_taylor_stats(comp_data_final.values, ref_data_final.values) 
                    if not np.isnan(std_dev) and not np.isnan(corr):
                        taylor_stats_results[comp_name] = (std_dev, corr)
                        print(f"  - 计算结果: STD={std_dev:.4f}, CORR={corr:.4f}")
                    else:
                        print(f"  - ⚠️ 警告: 统计计算无效 (STD={std_dev}, CORR={corr})，结果将不用于绘图。")
            except Exception as e:
                print(f"  - ❌ 处理 {comp_name} 时出错: {e}")
        
        if not taylor_stats_results:
            print(f"\n没有足够的数据为变量 {my_var} 绘制泰勒图。")
            continue


        time_slice = slice('1901-01-01', '1978-12-31')
        ds_ref_regional_rect = slice_dataset(da_ref_unified.sel(time=time_slice), LAT_BOUNDS, LON_BOUNDS)
        ds_ref_regional_filtered = filter_grid_by_shp(ds_ref_regional_rect, shp_boundary)
        ref_std = np.nanstd(ds_ref_regional_filtered.values)
        print(f"\n绘图参考标准差 ({ref_name}): {ref_std:.4f}")

        all_stds = [s[0] for s in taylor_stats_results.values()] + [ref_std]
        s_max_plot = max(all_stds) * 1.5 if all_stds else 1.5

        # Plotting
        fig = plt.figure(figsize=(12, 12))
        styles_for_plot = DATASET_STYLES.copy()
        styles_for_plot[ref_name] = {'marker': '*', 'color': 'black', 'markersize': 15}
        dia = TaylorDiagram(ref_std, fig=fig, rect=111, label=ref_name, s_max=s_max_plot, s_min=0, flag = 'fig11')
        ax = dia.ax
        
        for text in list(ax.texts):
            if "Standard Deviation" in text.get_text():
                text.remove()

        ax.set_ylabel(f"Standard Deviation({TARGET_UNITS.get(my_var, '')})", fontsize=22, labelpad=60)
        ax.set_xlabel(f"Standard Deviation({TARGET_UNITS.get(my_var, '')})", fontsize=22, labelpad=30)

        for name, (std, r) in taylor_stats_results.items():
            style = styles_for_plot.get(name)
            if style: dia.add_sample(std, r, ls='', label=name, **style)

        dia.add_contours(colors='0.5', linestyles='--')
        dia.ref_point.set_zorder(20)
        for pt in dia.sample_points:
            pt.set_zorder(20)
            
        # 2. 强行把带有白色背景框的 RMSE 弧线数字压低 (zorder=4)
        for txt in ax.texts:
            # 如果文字带有背景框（bbox_patch），说明它是等值线上的数字
            if txt.get_bbox_patch() is not None:
                txt.set_zorder(4)
        # ========================================================
        dia.ax.legend(loc='center left', bbox_to_anchor=(1.08, 0.5), fontsize=16, title='Products', title_fontsize=18, markerscale=1.1)
        plt.tight_layout()
        
        output_file = OUTPUT_DIR / f'Fig_Taylor_Ref_{ref_name}_for_{my_var}.png'
        plt.savefig(output_file, dpi = 300, bbox_inches='tight')
        print(f"✅ 泰勒图已保存至: {output_file}")
        plt.show()

if __name__ == '__main__':
    main()