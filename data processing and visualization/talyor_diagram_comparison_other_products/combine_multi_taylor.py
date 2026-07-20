import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os
from pathlib import Path
import matplotlib.gridspec as gridspec

# --- 1. 配置 ---

# 假设所有 .png 文件都在此脚本所在的目录中
INPUT_DIR = '.' 
# 将合并后的图片保存在 'figs' 子目录中
OUTPUT_DIR = 'figs' 
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True) # 确保 'figs' 目录存在

# 最终输出的单一文件名
OUTPUT_FILENAME = 'Fig_Taylor_Multi_Reference_combine.png'

# --- 2. 定义文件布局 (按变量分组) ---
# (请确保您的文件名与之一致)

FILES_TEMP = [
    'Fig_Taylor_Ref_20CRv3_for_temp.png',
    'Fig_Taylor_Ref_CRU_for_temp.png',
    'Fig_Taylor_Ref_ERA5-land_for_temp.png'
]

FILES_SHUM = [
    'Fig_Taylor_Ref_20CRv3_for_shum.png',
    'Fig_Taylor_Ref_ERA5-land_for_shum.png'
]

FILES_PRES = [
    'Fig_Taylor_Ref_20CRv3_for_pres.png',
    'Fig_Taylor_Ref_ERA5-land_for_pres.png'
]

# 标签 (a, b, c...)
LABELS = [
    '(a) Ref: 20CRv3 (Temp)', '(b) Ref: CRU (Temp)', '(c) Ref: ERA5 (Temp)',
    '(d) Ref: 20CRv3 (Shum)', '(e) Ref: ERA5 (Shum)',
    '(f) Ref: 20CRv3 (Pres)', '(g) Ref: ERA5 (Pres)'
]

# --- 3. 主程序 ---

def main():
    print(f"🚀 Starting 7-image combination (3+2+2 layout) -> {OUTPUT_FILENAME}")
    
    # --- 关键: 创建一个 3x6 的网格 ---
    # 假设图是正方形的，(18, 18) 的 figsize 比较合适 (6*3=18, 3*6=18)
    fig = plt.figure(figsize=(18, 15))
    gs = gridspec.GridSpec(3, 6, figure=fig, hspace=0.1, wspace=0.1)

    all_files = FILES_TEMP + FILES_SHUM + FILES_PRES
    
    try:
        # --- 第 1 行: 3 张 Temp 图 ---
        # (a) 占据 0,0 和 0,1
        ax_a = fig.add_subplot(gs[0, 0:2])
        img_a = mpimg.imread(os.path.join(INPUT_DIR, FILES_TEMP[0]))
        ax_a.imshow(img_a); ax_a.axis('off')
        ax_a.set_title(LABELS[0], loc='left', fontsize=14, weight='bold')

        # (b) 占据 0,2 和 0,3 (居中)
        ax_b = fig.add_subplot(gs[0, 2:4])
        img_b = mpimg.imread(os.path.join(INPUT_DIR, FILES_TEMP[1]))
        ax_b.imshow(img_b); ax_b.axis('off')
        ax_b.set_title(LABELS[1], loc='left', fontsize=14, weight='bold')

        # (c) 占据 0,4 和 0,5
        ax_c = fig.add_subplot(gs[0, 4:6])
        img_c = mpimg.imread(os.path.join(INPUT_DIR, FILES_TEMP[2]))
        ax_c.imshow(img_c); ax_c.axis('off')
        ax_c.set_title(LABELS[2], loc='left', fontsize=14, weight='bold')

        # --- 第 2 行: 2 张 Shum 图 (居中) ---
        # (d) 占据 1,1 和 1,2 (左侧留空1格)
        ax_d = fig.add_subplot(gs[1, 1:3])
        img_d = mpimg.imread(os.path.join(INPUT_DIR, FILES_SHUM[0]))
        ax_d.imshow(img_d); ax_d.axis('off')
        ax_d.set_title(LABELS[3], loc='left', fontsize=14, weight='bold')

        # (e) 占据 1,3 和 1,4 (右侧留空1格)
        ax_e = fig.add_subplot(gs[1, 3:5])
        img_e = mpimg.imread(os.path.join(INPUT_DIR, FILES_SHUM[1]))
        ax_e.imshow(img_e); ax_e.axis('off')
        ax_e.set_title(LABELS[4], loc='left', fontsize=14, weight='bold')

        # --- 第 3 行: 2 张 Pres 图 (居中) ---
        # (f) 占据 2,1 和 2,2 (左侧留空1格)
        ax_f = fig.add_subplot(gs[2, 1:3])
        img_f = mpimg.imread(os.path.join(INPUT_DIR, FILES_PRES[0]))
        ax_f.imshow(img_f); ax_f.axis('off')
        ax_f.set_title(LABELS[5], loc='left', fontsize=14, weight='bold')

        # (g) 占据 2,3 和 2,4 (右侧留空1格)
        ax_g = fig.add_subplot(gs[2, 3:5])
        img_g = mpimg.imread(os.path.join(INPUT_DIR, FILES_PRES[1]))
        ax_g.imshow(img_g); ax_g.axis('off')
        ax_g.set_title(LABELS[6], loc='left', fontsize=14, weight='bold')

    except FileNotFoundError as e:
        print(f"❌ 错误: 未找到文件。 {e}")
        print("请确保您的7个 .png 文件名与脚本中的 'FILES_' 列表完全一致。")
        plt.close(fig)
        return

    # --- 调整布局并保存 ---
    # plt.tight_layout() # GridSpec 已经处理了布局
    
    output_file_path = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    fig.savefig(
        output_file_path,
        dpi=300,
        bbox_inches='tight'
    )
    print(f"  ✅ 成功！已合并 7 张图片到: {output_file_path}")
    plt.close(fig)

if __name__ == '__main__':
    main()