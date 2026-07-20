#!/bin/bash

START_IDX=1
END_IDX=9

MAGIC="cru_dem_2_tpmfd_3var_grid_norm/"
MODEL_NAME="cru_2_tpmfd_3var_grid_norm_V2.1/"
BLOCK_TYPE="FFT"
CRU_VARS="cld dtr frs pet pre tmn tmp tmx vap wet"
TPMFD_VARS="temp shum pres"

echo "开始批量执行训练脚本..."

# 使用 for 循环遍历从 START_IDX 到 END_IDX 的整数
for i in $(seq $START_IDX $END_IDX)
do
   echo "----------------------------------------------------"
   echo ">>> 正在执行: kfold-idx = $i"
   echo "----------------------------------------------------"

   # 执行 Python 脚本，并将当前循环的数字 $i 作为参数传入
   python train_cru_dem_2_tpmfd_V2.py \
       --batch-size 32 \
       --kfold-idx $i \
       --magic "$MAGIC" \
       --model-name "$MODEL_NAME" \
       --BLOCK-TYPE "$BLOCK_TYPE" \
       --cru-vars $CRU_VARS \
       --tpmfd-vars $TPMFD_VARS \
       --finetune-epochs 0 \
       #--lr 1e-3 \
       #--pretrain-epochs 200 \

   # 可以在此处添加一些错误检查
   if [ $? -ne 0 ]; then
     echo "错误：kfold-idx = $i 的训练执行失败！"
     # 如果希望在遇到错误时停止整个脚本，可以取消下面一行的注释
     # exit 1
   else
     echo ">>> 完成: kfold-idx = $i"
   fi
done

echo "----------------------------------------------------"
echo "所有训练任务已执行完毕。"
