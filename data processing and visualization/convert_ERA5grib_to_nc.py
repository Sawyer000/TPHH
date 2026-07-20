import xarray as xr
import metpy.calc as mpcalc
from metpy.units import units
import warnings
import sys

# --- 配置部分 ---
#GRIB_FILE_PATH = 'ERA5-1940-2025.grib'
GRIB_FILE_PATH = 'ERA5-land_1979-2026_TP.grib'
#OUTPUT_NC_FILE_PATH = 'ERA5-1940-2025_with_shum.nc'
OUTPUT_NC_FILE_PATH = 'ERA5-land_1979-2026_TP_with_shum.nc'

# ERA5 变量短名称
VAR_TEMP_2M = 't2m'       # 2米温度
VAR_DEWPOINT_2M = 'd2m'   # 2米露点温度
VAR_SURFACE_PRES = 'sp'   # 地面气压

def convert_grib_with_humidity_calculation():
    """
    读取一个ERA5 GRIB文件，计算比湿度 (单位g/kg)，并保存为NetCDF格式。
    """
    print(f"--- 开始 GRIB 到 NetCDF 转换 ---")
    
    # 1. 打开 GRIB 文件
    try:
        print(f"步骤 1: 正在读取 GRIB 文件: '{GRIB_FILE_PATH}'...")
        ds = xr.open_dataset(GRIB_FILE_PATH, engine='cfgrib', chunks={})
        print("         GRIB 文件读取成功。")
        
        required_vars = [VAR_TEMP_2M, VAR_DEWPOINT_2M, VAR_SURFACE_PRES]
        if not all(var in ds for var in required_vars):
            print(f"错误: GRIB 文件缺少一个或多个必需的变量。")
            print(f"需要的变量: {required_vars}")
            print(f"文件中找到的变量: {list(ds.data_vars)}")
            sys.exit(1)
            
    except Exception as e:
        print(f"错误: 读取 GRIB 文件失败。请确保文件存在且有效。")
        print(f"详细信息: {e}")
        return

    # 2. 计算比湿度
    print("\n步骤 2: 正在计算比湿度...")
    try:
        pressure = ds[VAR_SURFACE_PRES]
        dewpoint = ds[VAR_DEWPOINT_2M]
        
        pressure_with_units = pressure * units.pascal
        dewpoint_with_units = dewpoint * units.kelvin

        specific_humidity_kg_kg = mpcalc.specific_humidity_from_dewpoint(pressure_with_units, dewpoint_with_units)
        
        specific_humidity_g_kg = specific_humidity_kg_kg * 1000
        
        print("         比湿度计算成功 (单位: g/kg)。")

    except Exception as e:
        print(f"错误: 在计算比湿度时发生错误。")
        print(f"详细信息: {e}")
        return

    # 3. 将新变量添加到数据集中
    print("\n步骤 3: 正在将新变量添加到数据集中...")
    
    # 1. 新变量名改为 'shum'
    # 2. 使用 .values 从计算结果中提取纯数值数组，以解决数据类型冲突
    ds['shum'] = xr.DataArray(
        data=specific_humidity_g_kg.values,
        coords=pressure.coords,
        dims=pressure.dims,
        attrs={
            'long_name': 'Specific Humidity at 2m',
            'units': 'g/kg',
            'calculation': 'Calculated from 2m dewpoint and surface pressure using MetPy'
        }
    )
    print("         'shum' (比湿度) 变量已添加。")

    # 4. 保存为 NetCDF 文件
    print(f"\n步骤 4: 正在保存为 NetCDF 文件: '{OUTPUT_NC_FILE_PATH}'...")
    try:
        encoding = {var: {'zlib': True, 'complevel': 5} for var in ds.data_vars}
        ds.to_netcdf(OUTPUT_NC_FILE_PATH, encoding=encoding)
        print("         文件保存成功。")

    except Exception as e:
        print(f"错误: 保存 NetCDF 文件失败。")
        print(f"详细信息: {e}")
        return
        
    print("\n--- 转换完成！ ---")


if __name__ == '__main__':
    warnings.filterwarnings("ignore", category=UserWarning, message="Reading .* non-regular grid")
    warnings.filterwarnings("ignore", category=FutureWarning)
    convert_grib_with_humidity_calculation()