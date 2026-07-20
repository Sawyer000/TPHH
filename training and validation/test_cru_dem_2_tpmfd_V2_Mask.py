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
from utils.params import get_fourcastnet_args
from utils.tools import getModelSize, load_model, save_model
import pickle
import gc 
import xarray as xr
import geopandas as gpd
import regionmask

args = get_fourcastnet_args()
kfold_idx = args.kfold_idx
magic = args.magic
model_name = args.model_name
BLOCK_TYPE= args.BLOCK_TYPE
grid_norm = args.grid_norm
all_vars = ['cld', 'dtr', 'frs', 'pet', 'pre', 'tmn', 'tmp', 'tmx', 'vap', 'wet']
cru_vars = args.cru_vars
cru_to_select = []
for cv in cru_vars:
    cru_to_select.append(all_vars.index(cv))
#cru_to_select.append(10)
tpmfd_vars = args.tpmfd_vars
print(f"CRU Vars: {cru_vars}, Indices: {cru_to_select}, TPMFD Vars: {tpmfd_vars}")

SAVE_PATH = Path('./build_model/tibetnet/' + model_name + str(kfold_idx) + '/')
SAVE_PATH.mkdir(parents=True, exist_ok=True)

RECORD = open('./build_model/tibetnet/' + model_name + 'record_mask.txt', 'a+')
RECORD.writelines('kfold_idx ' + str(kfold_idx) + ' test result (Masked Evaluation): \n')

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(42)
np.random.seed(42)
cudnn.benchmark = True
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

SHP_FILE_PATH = '../cru_ts_408/TPBoundary_HF/TPBoundary_HF.shp'

def get_tp_mask(h, w):
    """生成青藏高原掩膜 (布尔类型: True表示在高原内)"""
    print(f"🔹 Generating TP Mask from {SHP_FILE_PATH}...")
    lat_arr = np.linspace(25.7455, 41.2, h)[::-1]
    lon_arr = np.linspace(72.04, 105.6455, w)
    
    try:
        gdf = gpd.read_file(SHP_FILE_PATH)
        if gdf.crs != 'EPSG:4326':
            gdf = gdf.to_crs('EPSG:4326')
        tp_region = regionmask.Regions(gdf.geometry, name='Tibetan Plateau')
        
        lon_grid, lat_grid = np.meshgrid(lon_arr, lat_arr)
        mask = tp_region.mask(lon_grid, lat_grid)
        mask_bool = ~np.isnan(mask) # 转为布尔
        
        return torch.from_numpy(mask_bool.values).cuda()
    except Exception as e:
        print(f"❌ Error creating mask: {e}")
        return None

def save_nc_data(data_dict, path):
    lat_arr = np.linspace(25.7455, 41.2, 464)[::-1]
    lon_arr = np.linspace(72.04, 105.6455, 1008)

    data_vars = {}
    for var_name, var_data in data_dict.items():
        da = xr.DataArray(
            var_data,
            dims=["lat", "lon"],
            coords={"lat": lat_arr, "lon": lon_arr},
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

# -----------------------------------------------------------
# 3. 核心评估函数 (已修改为 Masked Evaluation)
# -----------------------------------------------------------
def evaluate(data_loader, model, criterion):
    loss_sum = torch.tensor(0., device="cuda")
    valid_batch_count = 0 # 相当于原代码的 count
    
    if not os.path.exists('./build_model/tibetnet/' + model_name + str(kfold_idx) + '/compare/'):
        os.mkdir('./build_model/tibetnet/' + model_name + str(kfold_idx) + '/compare/')
    
    tpmfd_mean, tpmfd_std = load_stat('../cru_ts_408/stat/cru_dem_2_tpmfd_grid_norm/tpmfd_stats.pkl')
    
    # 初始化统计量累加器
    # error = Relative Error (MAPE), deviation = Absolute Error (MAE)
    error_sum = [torch.tensor(0., device="cuda") for _ in tpmfd_vars]
    deviation_sum = [torch.tensor(0., device="cuda") for _ in tpmfd_vars]
    
    # 地图累加器
    error_map_accum = [torch.zeros((464, 1008), device="cuda") for _ in tpmfd_vars]
    deviation_map_accum = [torch.zeros((464, 1008), device="cuda") for _ in tpmfd_vars]
    
    # 🟢 1. 获取掩膜
    tp_mask = get_tp_mask(464, 1008)
    if tp_mask is None:
        print("⚠️ Warning: Mask generation failed, using full rectangle!")
        tp_mask = torch.ones((464, 1008), dtype=torch.bool, device="cuda")
    
    # 计算掩膜内的像素总数 (用于求平均)
    mask_pixel_count = tp_mask.sum().item()
    print(f"Mask loaded. Valid pixels per image: {int(mask_pixel_count)} / {464*1008}")

    test_idx = 0
    model.eval()
    
    with torch.no_grad():
        for (x, y) in data_loader:
            x = x.half().cuda()
            y = y.half().cuda()
            x = x[:, cru_to_select, :, :]

            with torch.amp.autocast('cuda'):
                out = model(x)
                
                # 计算 Masked Loss 用于判断是否为 NaN
                mask_bc = tp_mask.unsqueeze(0).unsqueeze(0)
                diff_sq = (out - y) ** 2
                # 只在 Mask 内求均值
                tmp_loss = (diff_sq * mask_bc).sum() / (mask_pixel_count * out.shape[0] * out.shape[1])
                
                # --- 恢复原代码的 NaN 检查逻辑 ---
                if torch.isnan(tmp_loss).int().sum() == 0:
                    valid_batch_count += 1
                    loss_sum += tmp_loss
                    
                    # --- 反归一化 ---
                    y_denorm = torch.zeros_like(y)
                    out_denorm = torch.zeros_like(out)

                    for i in range(len(tpmfd_vars)):
                        # 🟢 修改点：将 numpy/scalar 转为 GPU Tensor
                        mean_val = torch.tensor(tpmfd_mean[tpmfd_vars[i]], device=y.device, dtype=y.dtype)
                        std_val = torch.tensor(tpmfd_std[tpmfd_vars[i]], device=y.device, dtype=y.dtype)

                        # 现在大家都在 GPU 上，可以安全运算了
                        y_denorm[:, i, :, :] = y[:, i, :, :] * std_val + mean_val
                        out_denorm[:, i, :, :] = out[:, i, :, :] * std_val + mean_val

                    y_dict = {}
                    out_dict = {}

                    # --- 计算 Masked Metrics ---
                    for i in range(len(tpmfd_vars)):
                        pred = out_denorm[:, i, :, :]
                        target = y_denorm[:, i, :, :]
                        
                        abs_diff = torch.abs(pred - target)
                        rel_diff = abs_diff / (torch.abs(target) + 1e-6)
                        
                        # Masking
                        abs_diff_masked = abs_diff * tp_mask
                        rel_diff_masked = rel_diff * tp_mask
                        
                        # 累加 (Scalar)
                        deviation_sum[i] += abs_diff_masked.sum()
                        error_sum[i] += rel_diff_masked.sum()
                        
                        # 累加 (Map)
                        deviation_map_accum[i] += abs_diff_masked.sum(dim=0)
                        error_map_accum[i] += rel_diff_masked.sum(dim=0)
                        
                        # 准备保存数据 (转回CPU)
                        y_dict[tpmfd_vars[i]] = target[0].cpu().numpy().astype(np.float32)
                        out_dict[tpmfd_vars[i]] = pred[0].cpu().numpy().astype(np.float32)

                    save_nc_data(y_dict, path='./build_model/tibetnet/' + model_name + str(kfold_idx) + '/compare/y_' + str(test_idx) + '.nc')
                    save_nc_data(out_dict, path='./build_model/tibetnet/' + model_name + str(kfold_idx) + '/compare/out_' + str(test_idx) + '.nc')
                    
                    test_idx += 1
                else:
                    print('loss is nan, skipping batch')

            # 显存清理
            del x, y, out, tmp_loss
            torch.cuda.empty_cache()
            gc.collect()

    # --- 汇总与输出 ---
    # 总有效像素数 = 有效Batch数 * 单图Mask像素数
    total_valid_pixels = valid_batch_count * mask_pixel_count
    
    print(f"\nEvaluation Complete. Valid Batches: {valid_batch_count}")
    tp_mask_cpu = tp_mask.cpu().numpy()

    for i in range(len(tpmfd_vars)):
        # 全局平均指标
        mae = deviation_sum[i] / total_valid_pixels
        mape = error_sum[i] / total_valid_pixels
        mape_percent = mape.item() * 100
        mae_val = mae.item()
        
        print(f"{tpmfd_vars[i]}_error (MAPE) : {mape_percent:.4f}%")
        print(f"{tpmfd_vars[i]}_deviation (MAE) : {mae_val:.4f}")
        
        RECORD.writelines(f"{tpmfd_vars[i]}_error : {mape_percent}\n")
        RECORD.writelines(f"{tpmfd_vars[i]}_deviation : {mae_val}\n")
        
        # 平均 Map
        # 这里的除数是 valid_batch_count，对应原代码的 count
        error_avg_map = (error_map_accum[i] / valid_batch_count).cpu().numpy() * 100
        deviation_avg_map = (deviation_map_accum[i] / valid_batch_count).cpu().numpy()
        
        # 将 Mask 外设为 NaN
        error_avg_map[~tp_mask_cpu] = np.nan
        deviation_avg_map[~tp_mask_cpu] = np.nan
        
        save_nc_data(
            {
                f"{tpmfd_vars[i]}_error": error_avg_map,
                f"{tpmfd_vars[i]}_deviation": deviation_avg_map
            },
            path='./build_model/tibetnet/' + model_name + str(kfold_idx) + '/'+ tpmfd_vars[i] + '_error_deviation_map.nc'
        )
        
    final_loss = loss_sum.item() / valid_batch_count if valid_batch_count > 0 else 0
    return final_loss

def test():
    h, w = 464, 1008
    #x_c, y_c = len(cru_vars) + 1, len(tpmfd_vars)
    x_c, y_c = len(cru_vars), len(tpmfd_vars)

    print(f"🔹 Model: {model_name}, In: {x_c}, Out: {y_c}")
    model = AFNONet(img_size=[h, w], in_chans=x_c, out_chans=y_c, embed_dim=768, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), block_type=BLOCK_TYPE)
    #model = UNetWrapper(input_channels=x_c, output_channels=y_c)
    model = model.cuda()
    
    param_sum, buffer_sum, all_size = getModelSize(model)
    print(f"Params: {param_sum}, Buffers: {buffer_sum}, Size: {all_size:.4f} MB")
    
    criterion = torch.nn.MSELoss()
    
    wds_path = '../cru_ts_408/build_dataset/' + magic + str(kfold_idx) + '/test-{0000..0001}.tar'
    print(f"🔹 Loading Data: {wds_path}")
    
    test_dataset = (
        wds.WebDataset(wds_path, shardshuffle=False)
        .decode()
        .to_tuple("x.npy", "y.npy")
        .map_tuple(
            lambda x: torch.tensor(x, dtype=torch.float32),
            lambda y: torch.tensor(y, dtype=torch.float32),
        )
    )
    test_dataloader = DataLoader(test_dataset, batch_size=1, num_workers=0, pin_memory=True, drop_last=False)
    
    print("🔹 Loading Checkpoint...")
    _, _, _ = load_model(model, path=SAVE_PATH / 'backbone.pt', only_model=True)
    
    print("🔹 Starting Evaluation...")
    test_loss = evaluate(test_dataloader, model, criterion)
    print(f'Test Loss (Masked MSE): {test_loss:.6f}')

if __name__ == '__main__':
    test()
    RECORD.writelines('\n')
    RECORD.close()
    print("✅ Testing Finished.")