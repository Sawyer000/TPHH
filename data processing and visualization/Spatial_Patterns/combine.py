import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
from pathlib import Path
import matplotlib.gridspec as gridspec

# --- 1. 配置 ---

INPUT_DIR = '.' 
OUTPUT_DIR = 'figs' 
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# 最终输出的单一文件名
OUTPUT_FILENAME = 'Fig_mean_spatial_combined.png'

# --- 2. 定义文件布局 (1行3列) ---
FILES = [
    'spatial_pattern_mean_temp.png',
    'spatial_pattern_mean_shum.png',
    'spatial_pattern_mean_pres.png'
]

# 标签 (a)-(c)
LABELS = [
    '(a) Temperature', 
    '(b) Specific Humidity', 
    '(c) Surface Pressure'
]

# --- 3. 主程序 ---

def main():
    print(f"🚀 Starting 3-image combination (1x3 layout) -> {OUTPUT_FILENAME}")
    
    # 创建 1x3 的大画布 (宽度18，高度6，稍微增加一点高度留给底部文字)
    fig = plt.figure(figsize=(18, 6))
    
    # 调整网格间距：wspace 控制三张图左右的间距
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.1, hspace=0.1)

    try:
        # 遍历 3 张图
        for i, file_name in enumerate(FILES):
            ax = fig.add_subplot(gs[0, i])
            
            # 读取并显示图片
            img_path = os.path.join(INPUT_DIR, file_name)
            img = mpimg.imread(img_path)
            ax.imshow(img)
            
            # 关闭坐标轴边框和刻度
            ax.axis('off')
            
            # 【关键修改】在正下方居中放置标题
            # loc='center' 保证水平居中
            # y=-0.1 保证垂直方向被推到图片底边之下 (数值可根据实际图片的留白程度微调，如 -0.15)
            ax.set_title(LABELS[i], loc='center', x=0.46, y=-0.15, fontsize=14, weight='bold')

    except FileNotFoundError as e:
        print(f"❌ 错误: 未找到文件。 {e}")
        print("请确保您的 3 个 .png 文件名与脚本中的列表完全一致。")
        plt.close(fig)
        return

    # --- 保存最终合图 ---
    output_file_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    fig.savefig(
        output_file_path,
        dpi=300,                # 满足期刊高分辨率印刷要求
        bbox_inches='tight',    # 自动裁剪白边
        pad_inches=0.2          # 【加大边缘保护】留出 0.2 英寸的白边，防止底部的标题文字被切掉
    )
    print(f"✅ 成功！已合并 3 张图片到: {output_file_path}")
    plt.close(fig)

if __name__ == '__main__':
    main()