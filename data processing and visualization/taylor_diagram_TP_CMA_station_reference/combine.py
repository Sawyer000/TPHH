import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
from pathlib import Path
import matplotlib.gridspec as gridspec

# --- 1. 配置 ---

# 假设您的 6 张 .png 文件都在此脚本所在的目录中
INPUT_DIR = '.' 
# 将合并后的图片保存在 'figs' 子目录中
OUTPUT_DIR = 'figs' 
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

# 最终输出的单一文件名
OUTPUT_FILENAME = 'Fig_Taylor_Stations_Combined.png'

# --- 2. 定义文件布局 (按两行三列顺序排列) ---
# 第一排 (post1979: 1979-2023)
FILES_ROW1 = [
    'Fig_Taylor_Station_Reference_temp_post1979.png',
    'Fig_Taylor_Station_Reference_shum_post1979.png',
    'Fig_Taylor_Station_Reference_pres_post1979.png'
]

# 第二排 (pre1979: 1901-1978)
FILES_ROW2 = [
    'Fig_Taylor_Station_Reference_temp_pre1978.png',
    'Fig_Taylor_Station_Reference_shum_pre1978.png',
    'Fig_Taylor_Station_Reference_pres_pre1978.png'
]

ALL_FILES = FILES_ROW1 + FILES_ROW2

# 标签 (a)-(f)
LABELS = [
    '(a) Surface Temperature', '(b) 2 m Specific Humidity', '(c) Surface Pressure',
    '(d) Surface Temperature', '(e) 2 m Specific Humidity', '(f) Surface Pressure'
]

# --- 3. 主程序 ---

def main():
    print(f"🚀 Starting 6-image combination (2x3 layout) -> {OUTPUT_FILENAME}")
    
    # 【关键修改 1】降低画布高度，消除上下两排之间的巨大缝隙
    # 如果依然觉得有缝隙，可以把 9 继续改小，例如 8.5 或 8
    fig = plt.figure(figsize=(18, 11))
    
    # 【关键修改 2】显式设置行间距(hspace)为极小值
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.1, wspace=0.05)

    try:
        # 遍历 6 张图
        for i, file_name in enumerate(ALL_FILES):
            row = i // 3  
            col = i % 3   
            
            ax = fig.add_subplot(gs[row, col])
            
            # 读取并显示图片
            img_path = os.path.join(INPUT_DIR, file_name)
            img = mpimg.imread(img_path)
            ax.imshow(img)
            
            # 关闭坐标轴边框和刻度
            ax.axis('off')
            
            # 【关键修改 3】强制图片在子图区域内“顶部对齐”(North)
            # 这样所有的标题都会处于绝对统一的水平线上
            ax.set_anchor('N')
            
            # 在左上角放置标题，pad 控制标题与图片顶部的呼吸空间
            ax.set_title(LABELS[i], loc='left', fontsize=17, weight='bold', pad=12)

    except FileNotFoundError as e:
        print(f"❌ 错误: 未找到文件。 {e}")
        print("请确保您的 6 个 .png 文件名与脚本中的列表完全一致。")
        plt.close(fig)
        return

    # --- 保存最终合图 ---
    output_file_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    fig.savefig(
        output_file_path,
        dpi=600,                # 600 DPI 期刊高分辨率印刷要求
        bbox_inches='tight',    # 自动裁剪白边
        pad_inches=0.1          # 保护边缘文字
    )
    print(f"✅ 成功！已合并 6 张图片到: {output_file_path}")
    plt.close(fig)

if __name__ == '__main__':
    main()