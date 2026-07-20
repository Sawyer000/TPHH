import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def merge_monthly_plots():
    # 变量目录与图号的映射关系
    variables = {
        'temp': 'S1',
        'shum': 'S2',
        'pres': 'S3'
    }
    
    # 月份缩写列表，与您的文件名对应
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    # 遍历每个变量
    for var, fig_num in variables.items():
        print(f"Generating Figure {fig_num} for {var}...")
        
        # 创建 3行4列 的大画布
        # figsize 可根据原始图片的比例微调，保证文字清晰度
        fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(24, 18), dpi=300)
        axes = axes.flatten()

        for i, month in enumerate(months):
            mm = f"{i+1:02d}"
            # 构建文件路径 (例如: temp/monthly_density_scatter_temp_01_Jan.png)
            filepath = os.path.join(var, f"monthly_density_scatter_{var}_{mm}_{month}.png")

            ax = axes[i]
            if os.path.exists(filepath):
                img = mpimg.imread(filepath)
                ax.imshow(img)
            else:
                print(f"  Warning: File not found -> {filepath}")
                ax.text(0.5, 0.5, f"Missing:\n{filepath}", 
                        ha='center', va='center', fontsize=12)
            
            # 关闭子图的坐标轴（因为原图自带了坐标轴和刻度）
            ax.axis('off')

        # 调整子图间距，让拼图更紧凑
        plt.subplots_adjust(wspace=0.02, hspace=0.02)
        
        # 保存为高分辨率图片
        save_path = f"Figure_{fig_num}.png"
        plt.savefig(save_path, dpi=200, bbox_inches='tight', pad_inches=0.1)
        plt.close()
        print(f"Successfully saved {save_path}\n")

if __name__ == '__main__':
    merge_monthly_plots()