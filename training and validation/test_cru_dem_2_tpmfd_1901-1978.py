import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import webdataset as wds
from torch.utils.data import DataLoader
from functools import partial
from model.tibetnetV2 import AFNONet, UNetWrapper
from utils.tools import getModelSize, load_model, save_model
import pickle
import gc 
import xarray as xr
import pandas as pd

magic = 'cru_dem_grid_norm_1901-1978/'
model_name = 'cru_2_tpmfd_3var_grid_norm_V2.1/'
#model_name = 'cru_dem_2_tpmfd_3var_grid_norm/'
if not os.path.exists('../cru_ts_408/1901-1978/' + model_name):
    os.makedirs('../cru_ts_408/1901-1978/' + model_name)
BLOCK_TYPE= 'FFT'
grid_norm = True
all_vars = ['cld', 'dtr', 'frs', 'pet', 'pre', 'tmn', 'tmp', 'tmx', 'vap', 'wet']
cru_vars = ['cld', 'dtr', 'frs', 'pet', 'pre', 'tmn', 'tmp', 'tmx', 'vap', 'wet']
cru_to_select = []
for cv in cru_vars:
    cru_to_select.append(all_vars.index(cv))
#cru_to_select.append(10)
tpmfd_vars = ['temp', 'shum', 'pres']

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(42)
np.random.seed(42)
cudnn.benchmark = True
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def save_nc_data(data_dict, path):
    lat_arr = np.linspace(25.7455, 41.2, 464)[::-1]  # 纬度降序
    lon_arr = np.linspace(72.04, 105.6455, 1008)

    data_vars = {}

    for var_name, var_data in data_dict.items():
        da = xr.DataArray(
            var_data,
            dims=["lat", "lon"],
            coords={
                "lat": lat_arr,
                "lon": lon_arr
            },
            name=var_name
        )
        data_vars[var_name] = da

    ds = xr.Dataset(data_vars)
    ds.to_netcdf(path)

def load_stat(stat_file):
    mean = {}
    std = {}
    with open(stat_file, "rb") as f:
        pkl = pickle.load(f)
        mean = pkl.get('mean')
        std = pkl.get('std')
        if not grid_norm:
            print(mean)
            print(std)
    return mean, std

def inference(data_loader, model, criterion, test_idx):
    tpmfd_mean, tpmfd_std = load_stat('../cru_ts_408/stat/cru_dem_2_tpmfd_grid_norm/tpmfd_stats.pkl')
    results = {var: [] for var in tpmfd_vars}
    #
    # switch to evaluation mode
    model.eval()
    with torch.no_grad():
        for idx, x in enumerate(data_loader):
            
            x = x[0].half().cuda()
            # x,y var extraction
            x = x[:, cru_to_select, :, :]

            with torch.amp.autocast('cuda'):
                out = model(x).cpu()
                out_dict = {}
                for i in range(len(tpmfd_vars)):
                    out_var = out.squeeze()[i] * tpmfd_std[tpmfd_vars[i]] + tpmfd_mean[tpmfd_vars[i]]
                    #out_dict[tpmfd_vars[i]] = out_var.float()
                    results[tpmfd_vars[i]].append(out_var.float().numpy()) 
                    del out_var

                year = 1901 + (idx // 12)
                month = 1 + (idx % 12)
                ym = f"{year:04d}{month:02d}"
                #save_nc_data(out_dict, path='../cru_ts_408/1901-1978/tpmfd_1901-1978_' + ym + '_' + str(test_idx) + '.nc')
                del out_dict
                   
            del x, out
            torch.cuda.empty_cache()
            gc.collect()
    
    
    for var in tpmfd_vars:
        results[var] = np.stack(results[var], axis=0)  # (time, H, W)
    time_coord = pd.date_range('1901-01-01', periods=len(results[var]), freq='MS')
            
    lat_arr = np.linspace(25.7455, 41.2, 464)[::-1]
    lon_arr = np.linspace(72.04, 105.6455, 1008)
    data_vars = {
        var: xr.DataArray(
            results[var],
            dims=["time", "lat", "lon"],
            coords={"time": time_coord, "lat": lat_arr, "lon": lon_arr},
            name=var
        )
        for var in tpmfd_vars
    }
    xr.Dataset(data_vars).to_netcdf('../cru_ts_408/1901-1978/' + model_name + '/tpmfd_1901-1978_' + str(test_idx) + '.nc')
    print("✅ 已生成 " + '../cru_ts_408/1901-1978/' + model_name + '/tpmfd_1901-1978_' + str(test_idx) + '.nc')   
    
    return

def test():
    # input size
    h, w = 464, 1008
    #x_c, y_c = len(cru_vars) + 1, len(tpmfd_vars)
    x_c, y_c = len(cru_vars), len(tpmfd_vars)

    model = AFNONet(img_size=[h, w], in_chans=x_c, out_chans=y_c, embed_dim=768, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), block_type=BLOCK_TYPE)
    #model = UNetWrapper(input_channels=x_c, output_channels=y_c)
    model = model.cuda()
    param_sum, buffer_sum, all_size = getModelSize(model)
    print(f"Number of Parameters: {param_sum}, Number of Buffers: {buffer_sum}, Size of Model: {all_size:.4f} MB")
    criterion = torch.nn.MSELoss()
    
    wds_path = '../cru_ts_408/build_dataset/' + magic + '/test-{0000..0012}.tar'
    test_dataset = (
        wds.WebDataset(wds_path, shardshuffle=False)
        .decode()                    # 将文件解码为 numpy 数组
        .to_tuple("x.npy")
        .map_tuple(
            lambda x: torch.tensor(x, dtype=torch.float32),
        )
    )
    test_dataloader = DataLoader(test_dataset, batch_size=1, num_workers=0, pin_memory=True, drop_last=False)
    
    # load
    for i in range(1,10):   
        _, _, _ = load_model(model, path=Path('./build_model/tibetnet/' + model_name + str(i) + '/' + 'backbone.pt'), only_model=True)
        inference(test_dataloader, model, criterion, i)

if __name__ == '__main__':
    test()
