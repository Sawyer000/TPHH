import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
from pathlib import Path

# --- 1. 配置 ---

# 假设所有 'temp', 'shum', 'pres' 文件夹都在此脚本所在的目录中
INPUT_DIR = '.' 
# 将合并后的图片保存在此目录
OUTPUT_DIR = '.' 

# 定义 4x3 网格的顺序
# 4 行
METRICS_ORDER = ['RMSE', 'R2', 'MAE', 'IOA'] 
# 3 列
VARIABLES_ORDER = ['temp', 'shum', 'pres']

# 最终输出的单一文件名
OUTPUT_FILENAME = 'figure_Spatial_Metrics_ALL_combine.png'

# 更友好的变量名，用于子图标题
VARIABLE_NAMES_FRIENDLY = {
    'temp': 'Temperature',
    'shum': 'Specific Humidity',
    'pres': 'Pressure'
}

# --- 2. 主程序 ---

def main():
    print(f"🚀 Starting new 4x3 combination process -> {OUTPUT_FILENAME}")
    
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(18, 15))

    file_paths_found = []
    try:
        # --- 外层循环：按指标 (Rows) ---
        for row_idx, metric in enumerate(METRICS_ORDER):
            
            # --- 内层循环：按变量 (Columns) ---
            for col_idx, var in enumerate(VARIABLES_ORDER):
                
                # 获取当前的子图 (Axes)
                ax = axes[row_idx, col_idx]
                
                # 构造文件名: e.g., "spatial_metric_RMSE_temp.png"
                filename = f"spatial_metric_{metric}_{var}.png"
                
                # 构造完整路径: e.g., "./temp/spatial_metric_RMSE_temp.png"
                file_path = os.path.join(INPUT_DIR, var, filename)
                
                if not os.path.exists(file_path):
                    raise FileNotFoundError(f"未找到文件: {file_path}")
                
                # 加载图片
                img = mpimg.imread(file_path)
                file_paths_found.append(file_path)
                
                # --- 在子图中显示图片 ---
                ax.imshow(img)
                ax.axis('off') # 关闭坐标轴

                # --- 添加标签 ---
                
                # 仅在第一行 (row_idx == 0) 添加列标题 (变量名)
                if row_idx == 0:
                    var_name_friendly = VARIABLE_NAMES_FRIENDLY.get(var, var.title())
                    ax.set_title(var_name_friendly, fontsize=22, weight='bold', pad=20)
                
                # 仅在第一列 (col_idx == 0) 添加行标题 (指标名)
                if col_idx == 0:
                    # 使用 set_ylabel 来创建行标签
                    ax.set_ylabel(metric, fontsize=22, weight='bold', labelpad=40)

        # --- 调整布局并保存 (在所有循环之外) ---
        plt.tight_layout(pad=1.0)
        
        output_file_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
        fig.savefig(
            output_file_path,
            dpi=200,  # 保持高分辨率
            bbox_inches='tight'
        )
        print(f"  ✅ 成功！已合并 {len(file_paths_found)} 张图片到: {output_file_path}")
        plt.close(fig) # 关闭图像以释放内存
    
    except FileNotFoundError as e:
        print(f"  ❌ 错误: {e}")
        print(f"  - 合并失败。")
        plt.close(fig) # 即使出错也关闭图像

    print("\n🎉 All tasks complete.")

if __name__ == '__main__':
    main()