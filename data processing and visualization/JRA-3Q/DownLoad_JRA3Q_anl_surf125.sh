#!/bin/bash

# 设置 wget 选项
opts="-N -c"
cert_opt="--no-check-certificate"

# ================= 配置区域 =================
# Dataset ID: d640002 (月平均)
# Grid: anl_surf125 (1.25度)
# ===========================================
base_url_template="https://osdf-director.osg-htc.org/ncar/gdex/d640002/anl_surf125/%Y%m"

# 变量映射 (GRIB_CODE:VARIABLE_NAME_BASE)
# 注意：这里只需要基础名，脚本里会自动加上 -mn 后缀
variables=(
    "0_0_0:tmp2m-hgt-an-ll125"   # 2m Temperature
    "0_1_0:spfh2m-hgt-an-ll125"  # 2m Specific Humidity
    "0_3_0:pres-sfc-an-ll125"    # Surface Pressure
)

# 循环年份 (1948-2023)
for year in {1948..2023}
do
    # 循环月份
    for month in {01..12}
    do
        month_year="${year}${month}"
        
        # 1. 构建 URL
        base_url="https://osdf-director.osg-htc.org/ncar/gdex/d640002/anl_surf125/${month_year}"
        
        # 2. 计算该月最后一天 (用于构建正确的文件名时间后缀)
        # JRA-3Q 文件名格式要求: StartDay00_EndDay18
        if [ "$month" == "02" ]; then
            if ((year % 4 == 0 && (year % 100 != 0 || year % 400 == 0))); then
                end_day="29" # 闰年 (如您的截图 19480229)
            else
                end_day="28"
            fi
        elif [[ "$month" == "04" || "$month" == "06" || "$month" == "09" || "$month" == "11" ]]; then
            end_day="30"
        else
            end_day="31"
        fi

        # 循环下载变量
        for var_entry in "${variables[@]}"
        do
            grib_code="${var_entry%%:*}"
            var_base="${var_entry##*:}"

            # ================= 核心修正 (基于您的截图) =================
            # 截图文件: jra3q-ms-mn.anl_surf125.0_0_0.tmp2m-hgt-an-ll125-mn.1948020100_1948022918.nc
            # 
            # 1. 前缀: jra3q-ms-mn. (Monthly Statistics - Mean)
            # 2. 变量后缀: 加上 -mn
            # 3. 时间: YYYYMM0100_YYYYMM{EndDay}18
            # ==========================================================
            
            start_time="${year}${month}0100"
            end_time="${year}${month}${end_day}18"
            
            # 拼接文件名
            file_name="jra3q-ms-mn.anl_surf125.${grib_code}.${var_base}-mn.${start_time}_${end_time}.nc"

            # 检查本地是否已存在
            if [ -f "$file_name" ] && [ -s "$file_name" ]; then
                echo "[SKIP] $file_name already exists."
            else
                echo "[DOWNLOADING] $file_name..."
                
                # 执行下载
                wget $cert_opt $opts "$base_url/$file_name"
                
                # 简单验证
                if [ $? -ne 0 ]; then
                    echo "❌ Error downloading $file_name"
                fi
            fi
        done
    done
done