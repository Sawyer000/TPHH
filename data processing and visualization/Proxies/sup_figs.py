import os
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

# --- 配置部分 (根据您的实际路径修改) ---
INPUT_DIR = Path('Proxy_Ternary_Experiment') # 代用实验图片所在文件夹
OUTPUT_DIR = Path('./') # 拼图输出文件夹
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. 确定要拼接的 Group 列表 (0-40, 跳过 3)
all_groups = [g for g in range(41) if g != 3]
# 确保刚好有 40 个 Group
if len(all_groups) != 40:
    print(f"Error: Expected 40 groups, but found {len(all_groups)}. Please check.")
    exit()

# 2. 将 40 个 Group 分成 5 组，每组 8 个，用于拼 5 张大图
grouped_by_8 = [all_groups[i:i + 8] for i in range(0, 40, 8)]

# 子图标签 (a, b, c, d, e, f, g, h)
SUBPLOT_LABELS = [f'({c})' for c in 'abcdefgh']

# 💡 新增：定义季节与对应生成的实验编号映射
SEASONS_EXP_MAP = {
    'AMJ': 1,  # Exp1_AMJ
    'MJJ': 2,  # Exp2_MJJ
    'JJA': 3   # Exp3_JJA
}

def merge_images_2x4(group_list, fig_index, season, exp_idx):
    """拼接 2 列 4 行的大图 (8个Group一组)"""
    
    # 获取该组第一张图确定尺寸
    first_group_id = group_list[0]
    test_path = INPUT_DIR / f'Group_{first_group_id}_Exp{exp_idx}_{season}.png' 
    
    if not test_path.exists():
        print(f"❌ Error: Cannot find test image {test_path}. Please check file naming convention.")
        return

    first_img = Image.open(test_path)
    img_w, img_h = first_img.size
    
    # 3. 定义大图尺寸 (2列4行)
    merged_w = img_w * 2
    merged_h = img_h * 4
    merged_img = Image.new('RGB', (merged_w, merged_h), (255, 255, 255))
    
    # 4. 拼接
    for i, group_id in enumerate(group_list):
        img_path = INPUT_DIR / f'Group_{group_id}_Exp{exp_idx}_{season}.png'
        
        try:
            img = Image.open(img_path)
            
            # 计算位置 (row, col)
            row = i // 2
            col = i % 2
            x = col * img_w
            y = row * img_h
            merged_img.paste(img, (x, y))
            
            # 5. 添加子图标签和 Group ID
            draw = ImageDraw.Draw(merged_img)
            # 尝试加载字体
            try:
                # Arial Bold, 字号 120 (根据原图字号微调)
                font_label = ImageFont.truetype("arialbd.ttf", 120) 
                font_group = ImageFont.truetype("arial.ttf", 100)
            except IOError:
                font_label = font_group = ImageFont.load_default()
            
            # 标签 (a, b...)
            label = SUBPLOT_LABELS[i]
            draw.text((x + 60, y + 60), label, fill="black", font=font_label)
            
            # Group ID
            group_text = f'Group {group_id}'
            draw.text((x + img_w - 550, y + 60), group_text, fill="black", font=font_group)
            
        except Exception as e:
            print(f"⚠️ Warning: Could not add {img_path}. {e}")

    # 6. 保存命名 (动态带上季节后缀)
    output_name = f'Figure_S{fig_index}_{season}.png'
    output_path = OUTPUT_DIR / output_name
    merged_img.save(output_path, dpi=(300, 300))
    print(f"   ✅ Saved: {output_path.name}")

# --- 主程序 ---
def main():
    print(f"🔹 Merging {len(all_groups)} Proxy Experiment Images from: {INPUT_DIR}")
    
    # 💡 嵌套循环：外层遍历三个季节，内层遍历 5 个图片组
    for season, exp_idx in SEASONS_EXP_MAP.items():
        print(f"\n--- 🚀 开始拼接 {season} 季节结果 ---")
        # 起始索引为 9 (S9)
        for i, group_list in enumerate(grouped_by_8):
            current_fig_index = i + 9
            merge_images_2x4(group_list, current_fig_index, season, exp_idx)

    print(f"\n🎉 拼接大功告成！所有 15 张拼图 (AMJ, MJJ, JJA) 均已保存至: {OUTPUT_DIR.resolve()}")

if __name__ == '__main__':
    main()