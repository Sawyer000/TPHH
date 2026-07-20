#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import sys

def process_file_data(file_content):
    results = {
        "temp_error": [],
        "temp_deviation": [],
        "shum_error": [],
        "shum_deviation": [],
        "pres_error": [],
        "pres_deviation": []
    }

    for line in file_content.splitlines():
        if " : " in line:
            try:
                key, value = line.split(" : ")
                key = key.strip()
                if key in results:
                    results[key].append(float(value))
            except ValueError:
                # 忽略无法转换为浮点数的行
                print(f"警告: 无法解析行: {line}", file=sys.stderr)
                continue

    averages = {}
    for key, values in results.items():
        if values:  # 确保列表不为空
            averages[key] = sum(values) / len(values)
        else:
            averages[key] = 0 # 如果没有数据，则平均值为0

    return averages

def main():
    parser = argparse.ArgumentParser(
        description="从一个包含 k-fold 测试结果的文件中计算各项误差指标的平均值。",
        epilog="示例: python calculate_averages.py my_results.txt"
    )
    
    parser.add_argument(
        "--filepath",  # 参数名称
        type=str,
        help="需要处理的 .txt 文件的路径"
    )

    args = parser.parse_args()

    try:
        with open(args.filepath, 'r', encoding='utf-8') as f:
            content = f.read()
    except FileNotFoundError:
        print(f"错误: 文件 '{args.filepath}' 未找到。", file=sys.stderr)
        sys.exit(1) 
    except Exception as e:
        print(f"读取文件时发生错误: {e}", file=sys.stderr)
        sys.exit(1)

    average_results = process_file_data(content)

    print("计算结果:")
    for key, avg_value in average_results.items():
        print(f"{key}_average : {avg_value}")

if __name__ == "__main__":
    main()