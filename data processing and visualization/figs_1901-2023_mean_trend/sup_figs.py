import os
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def merge_monthly_timeseries():
    variables = {
        'temp': 'S4',
        'shum': 'S5',
        'pres': 'S6'
    }
    
    for var, fig_num in variables.items():
        print(f"Generating Figure {fig_num} for {var}...")
        
        # 采用 6行 x 2列，figsize 设为典型的竖版高分辨率比例
        fig, axes = plt.subplots(nrows=6, ncols=2, figsize=(18, 25), dpi=300)
        axes = axes.flatten()

        for i in range(12):
            mm = f"{i+1:02d}"
            filepath = os.path.join(var, 'month', f"month{mm}_timeseries.png")

            ax = axes[i]
            if os.path.exists(filepath):
                img = mpimg.imread(filepath)
                ax.imshow(img)
            else:
                print(f"  Warning: File not found -> {filepath}")
                ax.text(0.5, 0.5, f"Missing:\n{filepath}", 
                        ha='center', va='center', fontsize=12)
            
            ax.axis('off')

        # 稍微缩小子图间距，让排版更紧凑
        plt.subplots_adjust(wspace=0.02, hspace=0.02)
        
        save_path = f"Figure_{fig_num}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
        plt.close()
        print(f"Successfully saved {save_path}\n")

if __name__ == '__main__':
    merge_monthly_timeseries()