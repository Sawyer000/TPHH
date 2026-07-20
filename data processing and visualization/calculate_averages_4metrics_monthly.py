#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import sys
import re

def process_file_data(file_content):
    # 初始化存储结果的字典
    results = {
        "temp_RMSE": [], "temp_R2": [], "temp_MAB": [], "temp_IOA": [],
        "shum_RMSE": [], "shum_R2": [], "shum_MAB": [], "shum_IOA": [],
        "pres_RMSE": [], "pres_R2": [], "pres_MAB": [], "pres_IOA": []
    }

    current_var = None  # 用于记录当前正在读取哪个变量 (temp/shum/pres)

    for line in file_content.splitlines():
        line = line.strip()
        if not line:
            continue

        # 1. 检测变量头，例如: "--- Variable: temp ---"
        var_match = re.search(r"--- Variable:\s+(\w+)\s+---", line)
        if var_match:
            current_var = var_match.group(1)  # 获取 temp, shum 或 pres
            continue

        # 2. 解析数据行，例如: "Month: Jan | RMSE: 1.2441 | R2: 0.9676 | ..."
        if current_var and "Month:" in line and "|" in line:
            # 使用 '|' 分割每一块
            segments = line.split('|')
            
            for seg in segments:
                # 跳过 Month 那一段
                if "Month:" in seg:
                    continue
                
                # 处理指标段，例如 " RMSE: 1.2441 "
                if ":" in seg:
                    parts = seg.split(":")
                    if len(parts) == 2:
                        metric_name = parts[0].strip()  # RMSE, R2, MAB, IOA
                        metric_value = parts[1].strip()
                        
                        # 构造完整的键名，例如 temp_RMSE
                        full_key = f"{current_var}_{metric_name}"
                        
                        # 存入字典
                        if full_key in results:
                            try:
                                results[full_key].append(float(metric_value))
                            except ValueError:
                                pass

    # 计算平均值
    averages = {}
    for key, values in results.items():
        if values:
            averages[key] = sum(values) / len(values)
        else:
            # 可以在这里打印 debug 信息，看看是哪个没读到
            # print(f"Debug: No data for {key}", file=sys.stderr)
            averages[key] = 0.0

    return averages

def main():
    parser = argparse.ArgumentParser(
        description="从日志文件中计算 RMSE, R², MAB, IOA 的 K-Fold 平均值。"
    )
    
    parser.add_argument(
        "filepath",
        type=str,
        help="日志文件路径 (.txt)"
    )

    args = parser.parse_args()

    try:
        with open(args.filepath, 'r', encoding='utf-8') as f:
            content = f.read()
    except Exception as e:
        print(f"无法读取文件: {e}", file=sys.stderr)
        sys.exit(1)

    average_results = process_file_data(content)

    print("\n====== K-Fold 平均指标计算结果 (All Months Averaged) ======")
    
    variables = ['temp', 'shum', 'pres']
    metrics = ['RMSE', 'R2', 'MAB', 'IOA']
    
    for var in variables:
        print(f"\n--- Variable: {var} ---")
        for metric in metrics:
            key = f"{var}_{metric}"
            val = average_results.get(key, 0.0)
            print(f"Avg {metric:<5}: {val:.4f}")

if __name__ == "__main__":
    main()