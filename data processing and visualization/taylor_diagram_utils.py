# taylor_diagram_utils.py

import os
import xarray as xr
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import cftime

def calculate_taylor_stats(prediction, reference):
    pred_flat = np.asarray(prediction).flatten(); ref_flat = np.asarray(reference).flatten()
    if pred_flat.shape != ref_flat.shape: return np.nan, np.nan, np.nan
    mask = np.isfinite(pred_flat) & np.isfinite(ref_flat)
    
    valid_points_count = np.sum(mask)
    print(f"  - 发现 {valid_points_count} 个有效重叠数据点用于计算。")
    
    if valid_points_count < 2: 
        return np.nan, np.nan, np.nan
        
    pred_masked, ref_masked = pred_flat[mask], ref_flat[mask]
    std_dev = np.std(pred_masked)
    if np.std(ref_masked) < 1e-9 or np.std(pred_masked) < 1e-9: correlation = np.nan
    else: correlation = np.corrcoef(pred_masked, ref_masked)[0, 1]

    crmse = np.sqrt(np.mean(((pred_masked - pred_masked.mean()) - (ref_masked - ref_masked.mean()))**2))
    return std_dev, correlation, crmse

def slice_dataset(ds, lat_bounds, lon_bounds):
    """
    自动检测坐标顺序并正确裁剪数据集。
    lat_bounds 和 lon_bounds 应该是 (min, max) 的元组。
    """
    # 检查纬度坐标是升序还是降序
    if ds['lat'][0] > ds['lat'][-1]: # 降序 (e.g., 90 -> -90)
        lat_slice = slice(lat_bounds[1], lat_bounds[0])
    else: # 升序 (e.g., -90 -> 90)
        lat_slice = slice(lat_bounds[0], lat_bounds[1])

    # 经度通常是升序，但同样做检查
    if ds['lon'][0] > ds['lon'][-1]: # 降序
        lon_slice = slice(lon_bounds[1], lon_bounds[0])
    else: # 升序
        lon_slice = slice(lon_bounds[0], lon_bounds[1])

    return ds.sel({'lat': lat_slice, 'lon': lon_slice})


def get_time_intersection(ds1, ds2, start_cap_year=1901, end_cap_year=1978):
    """安全地计算两个数据集的时间交集。"""
    def to_timestamp(time_scalar):
        scalar_val = time_scalar.item()
        if hasattr(scalar_val, 'year'):
            return pd.Timestamp(year=scalar_val.year, month=scalar_val.month, day=scalar_val.day)
        return pd.to_datetime(scalar_val)
    try:
        start1 = to_timestamp(ds1['time'].min())
        end1 = to_timestamp(ds1['time'].max())
        start2 = to_timestamp(ds2['time'].min())
        end2 = to_timestamp(ds2['time'].max())
    except Exception as e:
        print(f"  - ⚠️ 警告: 无法解析时间坐标。错误: {e}")
        return None
    start_time = max(start1, start2)
    end_time = min(end1, end2)
    start_cap_date = pd.to_datetime(f'{start_cap_year}-12-31')
    end_cap_date = pd.to_datetime(f'{end_cap_year}-12-31')
    if end_time > end_cap_date: end_time = end_cap_date
    if start_time < start_cap_date: start_time = start_cap_date
    if start_time > end_time: return None
    print(f"  - 使用公共时间范围: {start_time.strftime('%Y-%m')} to {end_time.strftime('%Y-%m')}")
    return slice(start_time.strftime('%Y-%m-%d'), end_time.strftime('%Y-%m-%d'))

def ensure_unique_coords(ds):
    """检查并移除xarray.Dataset中坐标的重复值。"""
    for dim in ds.dims:
        if isinstance(ds.indexes[dim], pd.MultiIndex):
            continue
        if ds.indexes[dim].has_duplicates:
            print(f"  - 警告: 在维度 '{dim}' 上发现重复坐标，正在去重。")
            ds = ds.sel({dim: ~ds.indexes[dim].duplicated()})
    return ds

import os
import xarray as xr
import pandas as pd
import numpy as np

def open_dataset_robustly(path):
    path_str = str(path) 
    try:
        return xr.open_dataset(path_str)
    except Exception as e:
        file_name = os.path.basename(path_str)
        error_msg = str(e).lower()
        
        if "unable to decode time units" in error_msg or "calendar" in error_msg:
            print(f"  - 警告: 标准解码失败，执行手动解析: {file_name}")
            
            # 关闭解码读取原始数值
            ds = xr.open_dataset(path_str, decode_times=False)
            
            if 'time' in ds.coords:
                units = ds.time.attrs.get('units', '')
                if 'months since' in units:
                    try:
                        # 解析基准日期
                        base_date_str = units.split('since')[-1].strip().split(" ")[0]
                        base_date = pd.to_datetime(base_date_str)
                        
                        # 按物理偏移量计算 (DateOffset 自动处理大小月)
                        # 注意：如果此处报错 year out of range，说明文件本身数值是错的，应当抛出错误让用户去修文件
                        new_times = [base_date + pd.DateOffset(months=int(t)) for t in ds.time.values]
                        ds['time'] = pd.to_datetime(new_times)
                        
                        # 清理冲突属性
                        for attr in ['units', 'calendar']:
                            if attr in ds.time.attrs: del ds.time.attrs[attr]
                        
                        return ds
                    except Exception as manual_err:
                        # 手动解析也失败，抛出原始异常以便定位文件问题
                        raise e 
                else:
                    raise e
            else:
                raise e
        else:
            raise e

def get_resolution_metric(ds):
    if 'lat' not in ds.coords or 'lon' not in ds.coords: raise ValueError("数据集中必须包含 'lat' 和 'lon' 坐标。")
    lat_coords = ds['lat']; lon_coords = ds['lon']
    if lat_coords.size > 1: lat_spacing = np.abs(np.mean(np.diff(lat_coords.values)))
    else: lat_spacing = 1.0 
    if lon_coords.size > 1: lon_spacing = np.abs(np.mean(np.diff(lon_coords.values)))
    else: lon_spacing = 1.0
    grid_cell_area = lat_spacing * lon_spacing
    print(f"  - 检测到分辨率约为: {lat_spacing:.2f}° x {lon_spacing:.2f}° (面积指标: {grid_cell_area:.4f})")
    return grid_cell_area


def convert_units(data_array, product_name, var_name):
    da = data_array.copy(deep=True)
    original_units = da.attrs.get('units', 'unknown')
    converted = False
    if product_name == 'TPHH' and var_name == 'shum':
        da.values *= 1000; da.attrs['units'] = 'g/kg'; converted = True
    elif product_name == '20CRv3':
        if var_name == 'shum': da.values *= 1000; da.attrs['units'] = 'g/kg'; converted = True
        if var_name == 'pres': da.values /= 100; da.attrs['units'] = 'hPa'; converted = True
    elif product_name == 'NCEP/NCAR R1' and var_name == 'pres':
        da.values /= 100; da.attrs['units'] = 'hPa'; converted = True
    elif product_name == 'UDEL Temperature' and var_name == 'temp':
        da.values += 273.15; da.attrs['units'] = 'K'; converted = True
    elif product_name == 'ERA5-land' and var_name == 'pres':
        da.values /= 100; da.attrs['units'] = 'hPa'; converted = True
    elif product_name == 'JRA-3Q':
        if var_name == 'shum': da.values *= 1000; da.attrs['units'] = 'g/kg'; converted = True
        if var_name == 'pres': da.values /= 100; da.attrs['units'] = 'hPa'; converted = True
    elif product_name == 'Peng, S. (2019).' and var_name == 'temp':
        da.values += 273.15; da.attrs['units'] = 'K'; converted = True
    elif product_name == 'Yang, Y. (2023).' and var_name == 'temp':
        da.values += 273.15; da.attrs['units'] = 'K'; converted = True
    elif product_name == 'Cru' and var_name == 'temp':
        da.values += 273.15; da.attrs['units'] = 'K'; converted = True
    elif product_name in ['UKESM1-0-LL', 'CESM2', 'IPSL-CM6A-LR', 'BCC-CSM2-MR', 'CanESM5', 'MPI-ESMl-2-HR']:
        if var_name == 'shum': da.values *= 1000; da.attrs['units'] = 'g/kg'; converted = True
        if var_name == 'pres': da.values /= 100; da.attrs['units'] = 'hPa'; converted = True
    if converted:
        print(f"  - 单位转换 ({product_name}, {var_name}): from '{original_units}' to '{da.attrs['units']}'")
    return da


def inspect_all_datasets(datasets_dict):
    print("--- 🔹 DATASET INSPECTION 🔹 ---")
    for name, info in datasets_dict.items():
        print(f"\nInspecting: {name}")
        try:
            with xr.open_dataset(info['path']) as ds:
                for my_var, var_in_file in info['var_map'].items():
                    if var_in_file in ds.variables:
                        data_array = ds[var_in_file]
                        print(f"  - Variable '{var_in_file}' (for '{my_var}')")
                        print(f"    - Shape: {data_array.shape}")
                        
                        # 尝试获取并打印单位和长名称
                        units = data_array.attrs.get('units', 'Not specified')
                        long_name = data_array.attrs.get('long_name', 'Not specified')
                        print(f"    - Long Name: {long_name}")
                        print(f"    - Units: {units}")
                    else:
                        print(f"  - Variable '{var_in_file}' (for '{my_var}') not found in file.")
                # 打印坐标信息 (只执行一次)
                try:
                    lat_res = abs(ds['lat'][1].item() - ds['lat'][0].item())
                    lon_res = abs(ds['lon'][1].item() - ds['lon'][0].item())
                    print(f"  - Approx. Resolution: {lat_res:.3f}° x {lon_res:.3f}°")
                    lat_min, lat_max = ds['lat'].min().item(), ds['lat'].max().item()
                    lon_min, lon_max = ds['lon'].min().item(), ds['lon'].max().item()
                    print(f"  - Latitude Range:  [{lat_min:.2f}, {lat_max:.2f}]")
                    print(f"  - Longitude Range: [{lon_min:.2f}, {lon_max:.2f}]")
                except ValueError as e:
                     print(f"  - Could not determine coordinates: {e}")

        except FileNotFoundError:
            print(f"  - ❌ ERROR: File not found at '{info['path']}'")
        except Exception as e:
            print(f"  - ❌ ERROR: Could not process file '{info['path']}'. Reason: {e}")
    print("\n--- 🔹 INSPECTION COMPLETE 🔹 ---")
    
    
def filter_grid_by_shp(ds, shp_boundary):
    """Filters an xarray.Dataset, keeping only grid points inside the shapefile."""
    # Create a meshgrid of lat/lon points
    lons, lats = np.meshgrid(ds['lon'], ds['lat'])
    points_df = pd.DataFrame({'lon': lons.flatten(), 'lat': lats.flatten()})
    
    # Convert to a GeoDataFrame
    gdf_points = gpd.GeoDataFrame(
        points_df, geometry=gpd.points_from_xy(points_df.lon, points_df.lat), crs=shp_boundary.crs
    )
    
    # Perform spatial join to find points inside the boundary
    points_inside = gpd.sjoin(gdf_points, shp_boundary, how="inner", predicate="within")
    
    if points_inside.empty:
        print("  - ⚠️ Warning: No grid points found inside the shapefile boundary.")
        return ds.where(False, drop=True) # Return an empty dataset

    # Create a 2D boolean mask with the same shape as the original grid
    mask = np.full(lats.shape, False)
    # The index from the spatial join corresponds to the flattened array index
    for idx in points_inside.index.values:
        row, col = np.unravel_index(idx, lats.shape)
        mask[row, col] = True
        
    # Apply the mask to the original dataset
    # We need to create an xarray DataArray for the mask with matching dims
    mask_da = xr.DataArray(mask, dims=['lat', 'lon'], coords={'lat': ds['lat'], 'lon': ds['lon']})
    
    print(f"  - 网格已按shapefile过滤: 保留 {np.sum(mask)} 个点。")
    return ds.where(mask_da, drop=True)


def standardize_coords(ds):
    rename_dict = {}
    if 'latitude' in ds.coords: rename_dict['latitude'] = 'lat'
    if 'longitude' in ds.coords: rename_dict['longitude'] = 'lon'
    if rename_dict:
        print(f"  - 标准化坐标名称: {rename_dict}")
        return ds.rename(rename_dict)
    return ds


def harmonize_lon_grid(ds):
    """将经度从 0-360 范围转换为 -180-180 范围。"""
    if 'lon' in ds.coords and ds['lon'].max() > 180:
        print(f"  - 协调经度范围: 0-360 -> -180-180")
        ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180))
        ds = ds.sortby('lon')
    return ds

def align_time_to_month_start(ds):
    """
    将xarray对象的时间坐标强制转换为每月第一天。
    这是解决“月中”与“月初”时间戳不匹配问题的关键。
    """
    try:
        # 使用pandas的周期功能可以高效地完成转换
        new_times = ds.indexes['time'].to_period('M').to_timestamp()
        ds['time'] = new_times
    except Exception:
        # 如果上述方法失败，提供一个备用方案
        original_times = ds['time'].to_index()
        new_times = pd.to_datetime(original_times.year.astype(str) + '-' + original_times.month.astype(str) + '-01')
        ds['time'] = new_times
    return ds