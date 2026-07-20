#!/bin/bash

models=(
    "BCC-CSM2-MR"
    "CanESM5"
    "CESM2"
    "IPSL-CM6A-LR"
    "MPI-ESM1-2-HR"
    "UKESM1-0-LL"
)

vars=("tas" "ps" "huss")
mkdir -p ./tmp_cmip6

for model in "${models[@]}"; do
    echo "🔄 正在处理模式: $model ..."
    
    temp_files=()
    for var in "${vars[@]}"; do
        output_var_temp="./tmp_cmip6/${model}_${var}_full.nc"
        
        # 查找匹配文件
        files_to_cat=$(ls ${var}_Amon_${model}_*.nc 2>/dev/null)
        
        if [ -n "$files_to_cat" ]; then
            echo "   -> 正在拼接并统一时间范围 (1900-2014) 变量: $var ..."
            # 【核心改进】：使用 seldate 确保无论原始文件多长，中间产物只保留 1900-2014
            cdo -O seldate,1900-01-01,2014-12-31 -cat $files_to_cat "$output_var_temp"
            temp_files+=("$output_var_temp")
        fi
    done

    if [ ${#temp_files[@]} -eq 3 ]; then
        final_output="${model}_historical_merged_vars.nc"
        echo "   -> 正在执行最终合并: $final_output ..."
        cdo -O merge "${temp_files[@]}" "$final_output"
        echo "✅ $model 处理完成。"
    else
        echo "❌ $model 变量不全，跳过合并。"
    fi
done

rm -rf ./tmp_cmip6
echo "🎉 任务全部完成！所有数据已对齐至 1900-2014。"