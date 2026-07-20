import rioxarray as rxr
import os
import argparse

def convert_tif_to_nc(input_path, reproject=False):
    # 检查输入路径是文件还是文件夹
    if os.path.isdir(input_path):
        # 如果是文件夹，列出所有TIF文件
        fn = [f for f in os.listdir(input_path) if f.endswith('.tif')]
        for filename in fn:
            input_file = os.path.join(input_path, filename)
            print(f"Processing {input_file}...")

            # 打开TIF文件
            f0 = rxr.open_rasterio(input_file)

            # 进行重投影
            if reproject:
                f0_2d = f0.rio.reproject('EPSG:4326')[0,:,:] # 3 dims -> 2 dims, *band -> band, 去掉冗余维度

            f0_2d.name = 'LC'
            f0_2d = f0_2d.rename({'x': 'lon', 'y': 'lat'})  # 重命名维度
            f0_2d['lat'].attrs['units'] = 'degree_north'  # 给维度加上单位信息
            f0_2d['lon'].attrs['units'] = 'degree_east'   # 给维度加上单位信息

            # 保存为NetCDF文件
            output_file = os.path.join(input_path, filename[:-4] + '.nc')
            f0_2d.to_netcdf(output_file)
            print(f"Saved {output_file}")

    elif os.path.isfile(input_path) and input_path.endswith('.tif'):
        # 如果是单个文件
        print(f"Processing {input_path}...")

        # 打开TIF文件
        f0 = rxr.open_rasterio(input_path)

        # 进行重投影
        if reproject:
            f0_2d = f0.rio.reproject('EPSG:4326')[0,:,:] # 3 dims -> 2 dims, *band -> band, 去掉冗余维度

        f0_2d.name = 'LC'
        f0_2d = f0_2d.rename({'x': 'lon', 'y': 'lat'})  # 重命名维度
        f0_2d['lat'].attrs['units'] = 'degree_north'  # 给维度加上单位信息
        f0_2d['lon'].attrs['units'] = 'degree_east'   # 给维度加上单位信息

        # 保存为NetCDF文件
        output_file = input_path[:-4] + '.nc'
        f0_2d.to_netcdf(output_file)
        print(f"Saved {output_file}")

    else:
        print("Error: The input path must be a TIF file or a directory containing TIF files.")

if __name__ == "__main__":
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(description='Convert TIF files to NetCDF.')
    parser.add_argument('input_path', type=str, help='Path to the input TIF file or folder containing TIF files')
    parser.add_argument('--reproject', action='store_true', help='Reproject to EPSG:4326')

    args = parser.parse_args()

    # 调用转换函数
    convert_tif_to_nc(args.input_path, args.reproject)