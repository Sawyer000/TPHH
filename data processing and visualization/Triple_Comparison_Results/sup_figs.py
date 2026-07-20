import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def merge_spatial_maps():
    print("Generating Figure S7: Spatial comparison of model performances...")
    
    # 按照您提到的文件名规则
    # 注意: 建议按时间/技术演进顺序排列列：Peng(传统) -> Yang(早期DL) -> Ours(最新)
    datasets = ['Peng2019', 'Yang2023', 'Ours'] 
    metrics = ['RMSE', 'R2', 'MAE', 'IOA']
    
    # 创建 4行(指标) x 3列(模型) 的画布
    # 青藏高原较宽，4x3 的布局在竖版A4纸上展示比例最佳
    fig, axes = plt.subplots(nrows=4, ncols=3, figsize=(20, 18), dpi=300)
    
    for row_idx, metric in enumerate(metrics):
        for col_idx, dataset in enumerate(datasets):
            ax = axes[row_idx, col_idx]
            
            # 拼接文件名，例如: MapPlot_Ours_R2.png
            filepath = f"MapPlot_{dataset}_{metric}.png"
            
            if os.path.exists(filepath):
                img = mpimg.imread(filepath)
                ax.imshow(img)
            else:
                print(f"  Warning: File not found -> {filepath}")
                ax.text(0.5, 0.5, f"Missing:\n{filepath}", 
                        ha='center', va='center', fontsize=12)
            
            # 原图已经自带了标题(如 Yang2023 - IOA) 和 Colorbar，所以关掉坐标轴边框
            ax.axis('off')

    # 调整子图间距，让排版紧凑
    plt.subplots_adjust(wspace=0.05, hspace=0.05)
    
    save_path = "Figure_S7.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    print(f"Successfully saved {save_path}\n")

if __name__ == '__main__':
    merge_spatial_maps()