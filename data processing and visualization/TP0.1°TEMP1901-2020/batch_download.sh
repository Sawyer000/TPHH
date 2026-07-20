#!/bin/bash

HOST="ftp2.tpdc.ac.cn:6201"
REMOTE_DIR="/China_Tmp_1901_2024_from_CRUv4.09"
USER="download_58224871"
PASS="22174276" 

START_YEAR=1901
END_YEAR=2024

for (( year=$START_YEAR; year<=$END_YEAR; year++ ))
do
    FILE_NAME="tmp_${year}.rar"
    URL="ftp://${HOST}${REMOTE_DIR}/${FILE_NAME}"
    
    echo "-------------------------------------------------------"
    echo "正在准备下载: $FILE_NAME"
    echo "-------------------------------------------------------"

    # aria2c 参数说明:
    # -x 16: 每个服务器最大连接数 (提高速度)
    # -s 16: 单文件线程数
    # -c   : 断点续传
    # --ftp-user / --ftp-passwd: FTP 验证
    
    aria2c -x 16 -s 16 -c \
        --ftp-user="$USER" \
        --ftp-passwd="$PASS" \
        "$URL"

    # 检查上一个下载是否成功
    if [ $? -ne 0 ]; then
        echo "❌ 文件 $FILE_NAME 下载失败，脚本停止。请检查网络或密码。"
        exit 1
    fi
done

echo "✅ 所有文件下载完成！"
