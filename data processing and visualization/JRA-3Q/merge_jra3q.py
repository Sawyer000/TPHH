import xarray as xr
import glob
import os
import sys

DATA_DIR = '.' 
OUTPUT_FILE = 'JRA3Q_1.25deg_monthly_1948-1978_merged.nc'

# 目标时间范围
START_TIME = '1948-01'  
END_TIME   = '1978-12'

VAR_PATTERNS = {
    'temp': '*tmp2m*',   # 气温
    'shum': '*spfh2m*',  # 比湿
    'pres': '*pres*'     # 气压
}

def validate_files(file_list):
    """预检文件，剔除损坏的文件，防止 SegFault"""
    valid_files = []
    print(f"   🔍 正在预检 {len(file_list)} 个文件完整性...")
    for f in file_list:
        # 1. 检查文件大小
        if os.path.getsize(f) < 1024: # 小于1KB肯定是坏的
            print(f"   ❌ 发现损坏文件 (太小): {f} -> 已跳过")
            continue
        valid_files.append(f)
    return valid_files

def merge_files():
    print(f"🚀 开始合并任务 (安全模式)...")
    print(f"📅 目标时间范围: {START_TIME} 至 {END_TIME}")

    datasets = []
    
    for var_name, pattern in VAR_PATTERNS.items():
        search_path = os.path.join(DATA_DIR, pattern)
        raw_files = sorted(glob.glob(search_path))
        
        if not raw_files:
            print(f"⚠️ 警告: 没有找到变量 {var_name} 的文件")
            continue
            
        files = validate_files(raw_files)
        
        print(f"📦 [{var_name}] 正在读取 {len(files)} 个文件...")
        
        try:
            ds = xr.open_mfdataset(
                files, 
                combine='by_coords', 
                parallel=False,
                chunks={'time': 1}
            )
            datasets.append(ds)
        except Exception as e:
            print(f"❌ 读取 {var_name} 失败: {e}")
            return

    if not datasets:
        print("❌ 没有读取到数据。")
        return

    print("🔗 正在合并变量...")
    try:
        ds_final = xr.merge(datasets)
    except Exception as e:
        print(f"❌ 变量合并失败: {e}")
        return

    if START_TIME and END_TIME:
        print(f"✂️ 正在裁切数据 ({START_TIME} -> {END_TIME})...")
        try:
            ds_final = ds_final.sel(time=slice(START_TIME, END_TIME))
        except Exception as e:
            print(f"❌ 时间裁切失败: {e}")
            return

    print(f"\n💾 正在保存到: {OUTPUT_FILE} ...")
    print("   (这步可能需要一点时间，请耐心等待)")
    
    comp = dict(zlib=True, complevel=5)
    encoding = {var: comp for var in ds_final.data_vars}
    
    ds_final.to_netcdf(OUTPUT_FILE, encoding=encoding)
    print("✅ 全部完成！")

if __name__ == '__main__':
    merge_files()