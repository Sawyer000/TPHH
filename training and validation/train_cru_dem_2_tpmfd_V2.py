import os
import re
import glob
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.backends.cudnn as cudnn
import webdataset as wds
from torch.utils.data import DataLoader
from torch.nn.parallel import DataParallel as DP
import timm.optim
from timm.scheduler import create_scheduler
from functools import partial
from model.tibetnetV2 import AFNONet, UNetWrapper
from utils.params import get_fourcastnet_args
from utils.tools import getModelSize, load_model, save_model

def find_max_shard_number(directory, prefix="train-", suffix=".tar"):
    max_number = -1
    file_pattern = os.path.join(directory, f"{prefix}*{suffix}")
    regex = re.compile(re.escape(prefix) + r"(\d+)" + re.escape(suffix))

    for filepath in glob.glob(file_pattern):
        filename = os.path.basename(filepath)
        match = regex.match(filename)
        
        if match:
            current_number = int(match.group(1))
            if current_number > max_number:
                max_number = current_number
    #print('find_max_shard_number: ', max_number)          
    return max_number

args = get_fourcastnet_args()
kfold_idx = args.kfold_idx
magic = args.magic
model_name = args.model_name
BLOCK_TYPE = args.BLOCK_TYPE
all_vars = ['cld', 'dtr', 'frs', 'pet', 'pre', 'tmn', 'tmp', 'tmx', 'vap', 'wet']
cru_vars = args.cru_vars
cru_to_select = []
for cv in cru_vars:
    cru_to_select.append(all_vars.index(cv))
#如果要使用DEM，取消下面注释
#cru_to_select.append(10)
tpmfd_vars = args.tpmfd_vars
print(cru_vars, cru_to_select, tpmfd_vars)
max_train_tar_idx = find_max_shard_number('../cru_ts_408/build_dataset/' + magic + str(kfold_idx) + '/')

SAVE_PATH = Path('./build_model/tibetnet/' + model_name + str(kfold_idx) + '/')
SAVE_PATH.mkdir(parents=True, exist_ok=True)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(42)
np.random.seed(42)
cudnn.benchmark = True
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"

def weighted_mse_loss(y_pred, y_target, raw_rain, base_weight=1.0, scale=1.5):
    weights = base_weight + scale * raw_rain
    loss = weights * (y_pred - y_target) ** 2
    return loss.mean()

@torch.no_grad()
def evaluate(data_loader, model, criterion):
    loss = torch.tensor(0., device="cuda")
    count = torch.tensor(1e-5, device="cuda")
    
    # switch to evaluation mode
    model.eval()
    for (x, y) in data_loader:
        x = x.half().cuda()
        y = y.half().cuda()
        # x,y var extraction
        x = x[:, cru_to_select, :, :]
        
        with torch.amp.autocast('cuda'):        
            out = model(x)
            tmp_loss = criterion(out, y)
            if torch.isnan(tmp_loss).int().sum() == 0:
                count += 1
                loss += tmp_loss
            else:
                print('loss is nan, quant: ', torch.isnan(tmp_loss).int().sum())

    loss_val = 0
    loss_val = loss.item() / count.item()
    return loss_val

def pretrain_one_epoch(epoch, start_step, model, criterion, data_loader, optimizer, loss_scaler, lr_scheduler, min_loss):
    #print(f"Epoch {epoch} | Training started")
    print_interval=100
    loss_val = torch.tensor(0., device="cuda")
    count = torch.tensor(1e-5, device="cuda")
    model.train()

    for step, (x, y) in enumerate(data_loader):
        if step < start_step:
            continue

        x = x.half().cuda()
        y = y.half().cuda()
        # x,y var extraction
        x = x[:, cru_to_select, :, :]
        
        with torch.amp.autocast('cuda'):
            #unet
            #out, _ = model(x)
            #out = out.squeeze(1)
            #
            out = model(x)
            loss = criterion(out, y)
            if torch.isnan(loss).int().sum() == 0:
                count += 1
                loss_val += loss
            else:
                print('loss is nan, quant: ', torch.isnan(loss).int().sum())

        loss_scaler.scale(loss).backward()
        loss_scaler.step(optimizer)
        loss_scaler.update()
        optimizer.zero_grad()
        
        #if step % print_interval == 0:
        #    print(f"Epoch {epoch} | step {step} | Loss: {loss.item():.6f}")
    
    return loss_val.item() / count.item()

def train(args):
    # input size
    h, w = 464, 1008
    #如果要使用DEM，x_c = len(cru_vars) + 1
    #x_c, y_c = len(cru_vars) + 1, len(tpmfd_vars)
    x_c, y_c = len(cru_vars), len(tpmfd_vars)

    #model = AFNONet(img_size=[h, w], in_chans=x_c, out_chans=y_c, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), block_type=BLOCK_TYPE)
    model = AFNONet(img_size=[h, w], in_chans=x_c, out_chans=y_c, embed_dim=768, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), block_type=BLOCK_TYPE)
    #model = UNetWrapper(input_channels=x_c, output_channels=y_c)
    model = model.cuda()
    model = DP(model)
    param_sum, buffer_sum, all_size = getModelSize(model)
    #print(f"Number of Parameters: {param_sum}, Number of Buffers: {buffer_sum}, Size of Model: {all_size:.4f} MB")

    param_groups = timm.optim.optim_factory.add_weight_decay(model, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    loss_scaler = torch.amp.GradScaler('cuda', enabled=True)
    if not hasattr(args, 'epochs'):
        args.epochs = args.pretrain_epochs
    lr_scheduler, _ = create_scheduler(args, optimizer)
    criterion = torch.nn.MSELoss()
    
    train_dataset = (
        wds.WebDataset('../cru_ts_408/build_dataset/' + magic + str(kfold_idx) + '/train-{0000..000' + str(max_train_tar_idx) + '}.tar', shardshuffle=True)
        .shuffle(1000)
        .decode()                    # 将文件解码为 numpy 数组
        .to_tuple("x.npy", "y.npy")
        .map_tuple(
            lambda x: torch.tensor(x, dtype=torch.float32),
            lambda y: torch.tensor(y, dtype=torch.float32),
        )
    )
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=4, pin_memory=True, drop_last=False)
    val_dataset = (
        wds.WebDataset('../cru_ts_408/build_dataset/' + magic + str(kfold_idx) + '/test-{0000..0000}.tar', shardshuffle=False)
        .decode()                    # 将文件解码为 numpy 数组
        .to_tuple("x.npy", "y.npy")
        .map_tuple(
            lambda x: torch.tensor(x, dtype=torch.float32),
            lambda y: torch.tensor(y, dtype=torch.float32),
        )
    )
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, num_workers=0, pin_memory=True, drop_last=False)
    
    # load
    start_epoch, start_step, min_loss = load_model(model.module, optimizer, lr_scheduler, loss_scaler, SAVE_PATH / 'pretrain_latest.pt')
    torch.compile()
    #print(f"Start pretrain for {args.pretrain_epochs} epochs")
    for epoch in range(start_epoch, args.pretrain_epochs):
        #val_loss = evaluate(val_dataloader, model, criterion)
        train_loss = pretrain_one_epoch(epoch, start_step, model, criterion, train_dataloader, optimizer, loss_scaler, lr_scheduler, min_loss)
        start_step = 0
        lr_scheduler.step(epoch)
        # 学习率调度器在每个 epoch 后 step 一下
        if lr_scheduler is not None:
            updated_lr = optimizer.param_groups[0]['lr']
            #print(f"Epoch {epoch} completed | Updated LR: {updated_lr:.6e}")
            
        val_loss = evaluate(val_dataloader, model, criterion)
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch} | Train loss: {train_loss:.6f}, Val loss: {val_loss:.6f}")
        if val_loss < min_loss:
            min_loss = val_loss
            save_model(model.module, path=SAVE_PATH / 'backbone.pt', only_model=True)
        save_model(model.module, epoch + 1, 0, optimizer, lr_scheduler, loss_scaler, min_loss, SAVE_PATH / 'pretrain_latest.pt')
        
    # add fine-tune
    # load
    start_epoch, start_step, min_loss = load_model(model.module, optimizer, lr_scheduler, loss_scaler, SAVE_PATH / 'finetune_latest.pt')
    print(f"Start finetune for {args.finetune_epochs} epochs")

    for epoch in range(start_epoch, args.finetune_epochs):

        train_loss = pretrain_one_epoch(epoch, start_step, model, criterion, train_dataloader, optimizer, loss_scaler, lr_scheduler, min_loss)
        start_step = 0
        lr_scheduler.step(epoch)

        val_loss = evaluate(val_dataloader, model, criterion)
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch} | Train loss: {train_loss:.6f}, Val loss: {val_loss:.6f}")
        if val_loss < min_loss:
            min_loss = val_loss
            save_model(model.module, path=SAVE_PATH / 'backbone.pt', only_model=True)
        save_model(model.module, epoch + 1, 0, optimizer, lr_scheduler, loss_scaler, min_loss, SAVE_PATH / 'finetune_latest.pt')
        

if __name__ == '__main__':
    train(args)