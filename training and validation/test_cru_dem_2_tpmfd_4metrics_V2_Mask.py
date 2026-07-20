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
cru_to_select.append(10)
tpmfd_vars = args.tpmfd_vars
print(f"CRU Vars: {cru_vars}, Indices: {cru_to_select}, TPMFD Vars: {tpmfd_vars}")

SAVE_PATH = Path('./build_model/tibetnet/' + model_name + str(kfold_idx) + '/')
SAVE_PATH.mkdir(parents=True, exist_ok=True)

RECORD = open('./build_model/tibetnet/' + model_name + 'record_4metrics.txt', 'a+')
RECORD.writelines('kfold_idx ' + str(kfold_idx) + ' test result (Masked Evaluation): \n')

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(42)
np.random.seed(42)
cudnn.benchmark = True
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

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

def evaluate(data_loader, model, criterion):
    loss = torch.tensor(0., device="cuda")
    count = torch.tensor(1e-5, device="cuda")
    all_truths = {var: [] for var in tpmfd_vars}
    all_outputs = {var: [] for var in tpmfd_vars}
    
    mask_path = '../cru_ts_408/tp_mask.npy'
    try:
        tp_mask = torch.from_numpy(np.load(mask_path)).bool()
        print(f"Mask '{mask_path}' loaded successfully. Points within mask: {tp_mask.sum()}")
    except FileNotFoundError:
        tp_mask = torch.ones(464, 1008, dtype=torch.bool)
        print("Warning: Mask file not found! Calculating for the entire area.")

    tpmfd_mean, tpmfd_std = load_stat('../cru_ts_408/stat/cru_dem_2_tpmfd_grid_norm/tpmfd_stats.pkl')

    # --- 1. 数据采集 ---
    model.eval()
    with torch.no_grad():
        for (x, y) in data_loader:
            x = x.half().cuda()
            y_norm = y.half().cuda()
            x = x[:, cru_to_select, :, :]
            with torch.amp.autocast('cuda'):
                out_norm = model(x)
                tmp_loss = criterion(out_norm, y_norm)
                if not torch.isnan(tmp_loss):
                    count += 1
                    loss += tmp_loss
                    y_cpu_norm = y_norm.cpu()
                    out_cpu_norm = out_norm.cpu()
                    
                    for i, var in enumerate(tpmfd_vars):
                        # 反归一化
                        y_var = y_cpu_norm.squeeze(0)[i] * tpmfd_std[var] + tpmfd_mean[var]
                        out_var = out_cpu_norm.squeeze(0)[i] * tpmfd_std[var] + tpmfd_mean[var]
                        
                        # 单位转换
                        if var == 'temp':
                            y_var = y_var - 273.15
                            out_var = out_var - 273.15
                        elif var == 'shum':
                            y_var = y_var * 1000
                            out_var = out_var * 1000
                            
                        all_truths[var].append(y_var.float())
                        all_outputs[var].append(out_var.float())

            del x, y_norm, out_norm, tmp_loss
            torch.cuda.empty_cache()
            gc.collect()

    # --- 2. 整体指标计算 (不分月份) ---
    print("\n--- Calculating Final Global Metrics (Masked to TP Area) ---")
    RECORD.writelines("\n--- Global Results (Across all test samples) ---\n")
    
    for var in tpmfd_vars:
        # 将所有时间步的数据堆叠: (Time, H, W)
        S_all = torch.stack(all_outputs[var]) 
        O_all = torch.stack(all_truths[var])
        
        # 应用掩膜：S_all[:, tp_mask] 会选出所有时间步内属于高原的点
        # 结果形状为 (Time, num_masked_points)
        # flatten() 后将所有样本的所有点展平为一维张量
        S_flat = S_all[:, tp_mask].flatten()
        O_flat = O_all[:, tp_mask].flatten()

        S_mean = S_flat.mean()
        O_mean = O_flat.mean()
        
        # 指标计算
        rmse = torch.sqrt(torch.mean((S_flat - O_flat)**2))
        mae = torch.mean(torch.abs(S_flat - O_flat))
        
        numerator_r2 = ((S_flat - S_mean) * (O_flat - O_mean)).sum()
        denominator_r2 = torch.sqrt(((S_flat - S_mean)**2).sum()) * torch.sqrt(((O_flat - O_mean)**2).sum())
        r2 = (numerator_r2 / (denominator_r2 + 1e-6))**2
        
        numerator_ioa = ((S_flat - O_flat)**2).sum()
        denominator_ioa = ((torch.abs(S_flat - O_mean) + torch.abs(O_flat - O_mean))**2).sum()
        ioa = 1 - (numerator_ioa / (denominator_ioa + 1e-6))
        
        # 输出结果
        res_line = (
            f"Variable: {var: >4} | "
            f"RMSE: {rmse.item():.4f} | "
            f"R2: {r2.item():.4f} | "
            f"MAE: {mae.item():.4f} | "
            f"IOA: {ioa.item():.4f}"
        )
        print(res_line)
        RECORD.writelines(res_line + '\n')

    loss_val = loss.item() / count.item()
    return loss_val

def test():
    # input size
    h, w = 464, 1008
    x_c, y_c = len(cru_vars) + 1, len(tpmfd_vars)
    #x_c, y_c = len(cru_vars), len(tpmfd_vars)

    print(f"🔹 Model: {model_name}, In: {x_c}, Out: {y_c}")
    model = AFNONet(img_size=[h, w], in_chans=x_c, out_chans=y_c, embed_dim=768, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), block_type=BLOCK_TYPE)
    #model = UNetWrapper(input_channels=x_c, output_channels=y_c)
    model = model.cuda()
    param_sum, buffer_sum, all_size = getModelSize(model)
    print(f"Number of Parameters: {param_sum}, Number of Buffers: {buffer_sum}, Size of Model: {all_size:.4f} MB")
    criterion = torch.nn.MSELoss()
    
    wds_path = '../cru_ts_408/build_dataset/' + magic + str(kfold_idx) + '/test-{0000..0001}.tar'
    print(f"🔹 Loading Data: {wds_path}")

    test_dataset = (
        wds.WebDataset(wds_path, shardshuffle=False)
        .decode()                    # 将文件解码为 numpy 数组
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
    print('test_loss loss (confirm load backbone model correctly): ', test_loss)

if __name__ == '__main__':
    test()
    RECORD.writelines('\n')
    RECORD.close()