import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cftime
from pathlib import Path

from taylor_diagram_utils import (
    calculate_taylor_stats, open_dataset_robustly, slice_dataset, get_time_intersection, get_resolution_metric,
    convert_units, filter_grid_by_shp, standardize_coords, harmonize_lon_grid, ensure_unique_coords, align_time_to_month_start
)
from taylor_diagram import TaylorDiagram

OUTPUT_DIR = Path('./taylor_diagram_TP_CMA_station_reference/')
REFERENCE_FILE = 'SURF_CLI_CHN_MON_HOMO/TP_stations_monthly_allvars_pre1978.nc'

ANALYSES = [
    {'ref_var': 'temp', 'comp_var': 'temp', 'long_name': 'Temperature', 'units': '°C'},
    {'ref_var': 'pres', 'comp_var': 'pres', 'long_name': 'Pressure', 'units': 'hPa'},
    {'ref_var': 'shum', 'comp_var': 'shum', 'long_name': 'Specific Humidity', 'units': 'g/kg'}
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
    'Peng, S. (2019).': {'path': 'TP0.1°TEMP1901-2020/tmp_1901-1978_clipped_standard.nc', 'var_map': {'temp': 'tmp'}},
    'Yang, Y. (2023).': {'path': 'Yang,Y.,et.al./t2m_1901_2020.nc', 'var_map': {'temp': 't2m'}},
    'CESM2': {'path': 'CMIP6/CESM2_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps', 'shum': 'huss'}},
    'UKESM1-0-LL': {'path': 'CMIP6/UKESM1-0-LL_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps', 'shum': 'huss'}},
    'MPI-ESMl-2-HR': {'path': 'CMIP6/MPI-ESM1-2-HR_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps', 'shum': 'huss'}},
    'IPSL-CM6A-LR': {'path': 'CMIP6/IPSL-CM6A-LR_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps', 'shum': 'huss'}},
    'BCC-CSM2-MR': {'path': 'CMIP6/BCC-CSM2-MR_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps', 'shum': 'huss'}},
    'CanESM5': {'path': 'CMIP6/CanESM5_historical_merged_vars.nc', 'var_map': {'temp': 'tas', 'pres': 'ps', 'shum': 'huss'}}
}

alpha = 0.8

DATASET_STYLES = {
    'TPHH':               {'marker': 'o', 'color': '#e41a1c', 'markersize': 12, 'zorder': 10, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'CRU':                {'marker': 'd', 'color': '#bcbd22', 'markersize': 12, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'CRU-Derived':        {'marker': 'd', 'color': '#bcbd22', 'markersize': 12, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'ERA5-land':          {'marker': '^', 'color': '#4daf4a', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    '20CRv3':             {'marker': 's', 'color': '#377eb8', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'JRA-3Q':             {'marker': 'D', 'color': '#ff7f00', 'markersize': 10, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'NCEP/NCAR R1':       {'marker': 'v', 'color': '#f781bf', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'UDEL Temperature':   {'marker': 'P', 'color': '#a65628', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'Peng, S. (2019).':   {'marker': 'X', 'color': '#999999', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'Yang, Y. (2023).':   {'marker': '8', 'color': '#17becf', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'CESM2':              {'marker': '>', 'color': '#1f77b4', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'UKESM1-0-LL':        {'marker': '<', 'color': '#ff7f0e', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'MPI-ESMl-2-HR':      {'marker': 'p', 'color': '#2ca02c', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'IPSL-CM6A-LR':       {'marker': 'H', 'color': '#d62728', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'BCC-CSM2-MR':        {'marker': 'h', 'color': '#9467bd', 'markersize': 11, 'markeredgecolor': 'black', 'markeredgewidth': 0.5, 'alpha': alpha},
    'CanESM5':            {'marker': '+', 'color': '#8c564b', 'markersize': 12, 'markeredgewidth': 2.5, 'markeredgecolor': 'black', 'alpha': alpha},
}

def main():
    """主函数，为多个变量生成泰勒图"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"--- 正在加载 CMA 参考站点数据 ---")
    try:
        # 只需要读取一个文件了
        ds_ref = xr.open_dataset(REFERENCE_FILE)
        ds_ref = align_time_to_month_start(ds_ref)
        
        # 保险起见，再次切分 1901-1978 时段
        ds_ref = ds_ref.sel(time=slice('1901-01-01', '1978-12-31'))
        
        num_stations = len(ds_ref.station)
        print(f"  - 已成功加载 {num_stations} 个 CMA 站点的参考数据。")
    except FileNotFoundError as e:
        print(f"❌ 严重错误: 参考站点文件未找到。请确保 '{REFERENCE_FILE}' 存在。错误: {e}")
        return
    except Exception as e:
        print(f"❌ 严重错误: 无法加载参考文件。错误: {e}")
        return

    for analysis in ANALYSES:
        ref_var = analysis['ref_var']
        comp_var = analysis['comp_var']
        long_name = analysis['long_name']
        units_str = analysis['units']
        
        print(f"\n{'='*60}\n--- 正在处理变量: {long_name} ({ref_var}) ---\n{'='*60}")
        
        # 检查变量是否在新数据集中
        if ref_var not in ds_ref:
            print(f"  - 警告: 变量 '{ref_var}' 不在合并后的参考数据中，跳过此分析。")
            continue
            
        da_ref = ds_ref[ref_var]
        
        # ========================================================
        # 💡 新增容错处理：确保即使在 pre1978 数据中，站点也严格处于地理白名单内
        # ========================================================
        valid_stations = da_ref.where(
            (da_ref.latitude >= 25.7455) & (da_ref.latitude <= 41.2) &
            (da_ref.longitude >= 72.04) & (da_ref.longitude <= 105.6455),
            drop=True
        ).station
        
        da_ref = da_ref.sel(station=valid_stations)
        
        actual_num_stations = len(da_ref.station)
        print(f"  - 经过 TPHH 地理边界容错过滤，基准站点已锁定为: {actual_num_stations} 个")
        # ========================================================
        
        taylor_stats_results = {}
	
        for comp_name, comp_info in ALL_DATASETS.items():
            if comp_var not in comp_info['var_map']:
                print(f"\n--- 跳过 '{comp_name}': 数据集中不含变量 '{comp_var}'。")
                continue

            print(f"\n--- 正在对比: '{comp_name}' ---")
            try:
                with open_dataset_robustly(Path(comp_info['path'])) as ds_comp_raw:
                    ds_comp = standardize_coords(ds_comp_raw)
                    ds_comp = harmonize_lon_grid(ds_comp)
                    da_comp = convert_units(ds_comp[comp_info['var_map'][comp_var]], comp_name, comp_var)
                    if not isinstance(da_comp.time.to_index(), pd.DatetimeIndex):
                        try: da_comp['time'] = da_comp.indexes['time'].to_datetimeindex()
                        except: da_comp['time'] = [pd.Timestamp(year=t.year, month=t.month, day=1) for t in da_comp.time.values]
                    
                    # 确保所有数据的时间戳都是每月第一天
                    da_comp = align_time_to_month_start(da_comp)
                    da_comp = da_comp.sel(time=slice('1901-01-01', '1978-12-31'))
                    da_comp = ensure_unique_coords(da_comp)

                    # 将网格数据插值到 CMA 站点坐标上
                    comp_data_at_stations = da_comp.interp(lat=da_ref.latitude, lon=da_ref.longitude, method='linear')

                    # 提取有效数据对比
                    df_cleaned = xr.Dataset({'ref': da_ref, 'comp': comp_data_at_stations}).to_dataframe().dropna()
                    
                    if not df_cleaned.empty:
                        std_dev, corr, _ = calculate_taylor_stats(df_cleaned['comp'].values, df_cleaned['ref'].values)
                        if not np.isnan(std_dev) and not np.isnan(corr):
                            taylor_stats_results[comp_name] = (std_dev, corr)
                            print(f"  - 计算统计结果: STD={std_dev:.4f}, CORR={corr:.4f}")
                        else:
                            print(f"  - ⚠️ 警告: 无法为 '{comp_name}' 计算有效的统计数据。")
                    else:
                        print(f"  - ⚠️ 警告: 未找到 '{comp_name}' 的重叠数据。")
            except FileNotFoundError:
                print(f"  - ❌ 错误: 文件未找到 '{comp_info['path']}'。跳过。")
            except Exception as e:
                print(f"  - ❌ 错误: 处理 '{comp_name}' 失败。错误: {e}")

        if not taylor_stats_results:
            print(f"\n变量 '{long_name}' 没有有效的对比数据，无法生成泰勒图。")
            continue

        print(f"\n--- 正在为变量 '{long_name}' 生成泰勒图 ---")
        ref_std_val = np.nanstd(da_ref.values)
        print(f"\n绘图参考标准差 ({long_name}): {ref_std_val:.4f}")
        
        all_stds = [s[0] for s in taylor_stats_results.values() if not np.isnan(s[0])] + [ref_std_val]
        s_max_plot = max(all_stds) * 1.5 if all_stds else 1.5
        
        fig = plt.figure(figsize=(14, 11))
        dia = TaylorDiagram(ref_std_val, fig=fig, rect=111, label='Reference', s_max=s_max_plot)
        ax = dia.ax

        for text in list(ax.texts):
            if "Standard Deviation" in text.get_text():
                text.remove()

        ax.set_ylabel("Standard Deviation", fontsize=28, labelpad=70)
        ax.set_xlabel("Standard Deviation", fontsize=28, labelpad=30)

        # 绘制样本点
        for name, (std, r) in taylor_stats_results.items():
            style = DATASET_STYLES.get(name, {'marker': 'o', 'color': 'gray'})
            dia.add_sample(std, r, ls='', label=name, **style)
        
        # 图例位置微调
        dia.add_contours(colors='0.5', linestyles='--')
        dia.ax.legend(loc='center left', bbox_to_anchor=(1.05, 0.5), fontsize=22,
                      title='Products', title_fontsize=24, markerscale=1.1)
        
        plt.subplots_adjust(left=0.1, right=0.75, top=0.88, bottom=0.1)
        
        # 💡 动态标题：自动显示实际过滤后的站点数量 (actual_num_stations)
        fig.suptitle(f'Taylor Diagram for {long_name}({units_str})\nReference: {actual_num_stations} CMA TP Stations (before 1979)', fontsize=30, x=0.53, y = 1.04)
        
        output_file = OUTPUT_DIR / f'Fig_Taylor_Station_Reference_{ref_var}_pre1978.png'
        plt.savefig(output_file, bbox_inches='tight', dpi = 300)
        print(f"✅ 修正后的泰勒图已保存: {output_file}")
        plt.show()

if __name__ == '__main__':
    main()