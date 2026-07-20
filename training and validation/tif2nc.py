import rioxarray as rxr
import argparse
import os

def convert_tif_to_nc(input_file, output_file):
    # 打开TIF文件
    ds = rxr.open_rasterio(input_file)
    print(ds)  # 获取变量、维度和属性信息
    ds.name = 'sr'
    ds = ds.rename({'x': 'lon', 'y': 'lat'})
    ds['lat'].attrs['units'] = 'degree_north'
    ds['lon'].attrs['units'] = 'degree_east'
    print(ds)  # 检查变量属性
    ds.to_netcdf(output_file)
    print(f"Converted {input_file} to {output_file}")

if __name__ == "__main__":
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(description='Convert TIF to NetCDF.')
    parser.add_argument('input_file', type=str, help='Path to the input TIF file')
    parser.add_argument('output_file', type=str, help='Path to the output NetCDF file')

    args = parser.parse_args()

    # 调用转换函数
    convert_tif_to_nc(args.input_file, args.output_file)