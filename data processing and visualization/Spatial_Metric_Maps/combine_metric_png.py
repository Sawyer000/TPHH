import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
from pathlib import Path

# --- 1. 配置 ---

# 假设所有 .png 文件都在此脚本所在的目录中
INPUT_DIR = '.' 
# 将合并后的图片保存在此目录
OUTPUT_DIR = '.' 

# --- 核心修改：我们的主循环现在基于 METRIC ---
METRICS_ORDER = ['RMSE', 'R2', 'MAE', 'IOA'] 
# 定义 1x3 布局中 (a), (b), (c) 的顺序
VARIABLES_ORDER = ['temp', 'shum', 'pres']

# 定义新的输出文件名 (每个指标一个)
OUTPUT_FILENAMES = {
    'RMSE': 'figure_Spatial_Metric_RMSE_combine.png',
    'R2':   'figure_Spatial_Metric_R2_combine.png',
    'MAE':  'figure_Spatial_Metric_MAE_combine.png',
    'IOA':  'figure_Spatial_Metric_IOA_combine.png'
}

# 子图标签 (a, b, c)
SUBPLOT_LABELS = ['(a)', '(b)', '(c)']
# 更友好的变量名，用于子图标题
VARIABLE_NAMES_FRIENDLY = {
    'temp': 'Temperature',
    'shum': 'Specific Humidity',
    'pres': 'Pressure'
}

# --- 2. 主程序 ---

def main():
    print("🚀 Starting new combination process (grouping by METRIC)...")

    # --- 外层循环：按指标 (RMSE, R2, ...) ---
    for metric in METRICS_ORDER:
        output_filename = OUTPUT_FILENAMES[metric]
        print(f"\nProcessing metric: {metric} -> {output_filename}")
        
        # --- 创建 1x3 (水平) 子图布局 ---
        # 1x3 布局适合使用较宽的 figsize, 例如 (24, 8)
        fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(24, 8))
        
        # 确保 ax_list 是一个列表
        if len(VARIABLES_ORDER) == 1:
            ax_list = [axes]
        else:
            ax_list = axes.flatten()
        
        file_paths_found = []
        try:
            # --- 内层循环：按变量 (temp, shum, pres) ---
            for i, var in enumerate(VARIABLES_ORDER):
                
                # 构造文件名: e.g., "spatial_metric_RMSE_temp.png"
                filename = f"spatial_metric_{metric}_{var}.png"
                
                # 构造完整路径: e.g., "./temp/spatial_metric_RMSE_temp.png"
                file_path = os.path.join(INPUT_DIR, var, filename)
                
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"未找到文件: {file_path}")
                
                # 加载图片
                img = mpimg.imread(file_path)
                
                # --- 在子图中显示图片 ---
                ax = ax_list[i]
                ax.imshow(img)
                ax.axis('off') # 关闭坐标轴
                
                # 添加 (a) Temperature, (b) Specific Humidity ... 标签
                var_name_friendly = VARIABLE_NAMES_FRIENDLY.get(var, var.title())
                label = f"{SUBPLOT_LABELS[i]} {var_name_friendly}"
                ax.set_title(label, loc='left', fontsize=14, weight='bold')
                
                file_paths_found.append(file_path) # 记录找到的文件

            # --- 调整布局并保存 (在变量循环之外) ---
            plt.tight_layout(pad=1.0)
            
            output_file_path = os.path.join(OUTPUT_DIR, output_filename)
            fig.savefig(
                output_file_path,
                dpi=300,  # 保持高分辨率
                bbox_inches='tight'
            )
            print(f"  ✅ 成功！已合并 {len(file_paths_found)} 张图片到: {output_file_path}")
            plt.close(fig) # 关闭图像以释放内存
        
        except FileNotFoundError as e:
            print(f"  ❌ 错误: {e}")
            print(f"  - 跳过 {metric} 指标的合并。")
            plt.close(fig) # 即使出错也关闭图像
            continue

    print("\n🎉 All tasks complete.")

if __name__ == '__main__':
    main()