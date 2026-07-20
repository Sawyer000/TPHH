import xarray as xr
import glob
import os
import time

def nc_valid(file_path):
    ds = None  # 初始化为None，用于确保关闭文件
    try: # 安全打开文件（不会导致程序崩溃）
        ds = xr.open_dataset(file_path, decode_cf=False)
        #if not len(ds.time) > 100: # 检查基本维度和变量
        #    return 2, "time过少"
        if not len(ds.lat) == 145:
            return 3, "lat不一致"
        if not len(ds.lon) == 288:
            return 4, "lon不一致"
        
        return 0, "文件有效"
    
    except Exception as e: # 捕获所有异常并返回错误信息
        return 1, f"读取错误: {str(e)}"
    
    finally:# 确保文件被正确关闭（即使发生异常）
        if ds is not None:
            try:
                ds.close()
            except:
                pass

dir_list = glob.glob('./*.nc')
ds_list  = [os.path.basename(ds_N) for ds_N in dir_list]

c0,c1,c2,c3,c4 = 0,0,0,0,0
for i in range(len(dir_list)):
    tt = nc_valid(dir_list[i])
    if tt[0] == 0:
        c0+=1
    if tt[0] == 1:
        c1+=1
        print(tt[1])
        os.remove(dir_list[i])
        time.sleep(0.2)
    if tt[0] == 2:
        c2+=1
        print(tt[1])
    if tt[0] == 3:
        c3+=1
        print(tt[1])
    if tt[0] == 4:
        c4+=1
        print(tt[1])

print(str(c0)+' ; '+str(c1)+' ; '+str(c2)+' ; '+str(c3)+' ; '+str(c4))