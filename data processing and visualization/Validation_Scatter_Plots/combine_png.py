import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# --- 1. 定义您的三张图片文件名 ---
img_temp = 'overall_density_scatter_temp.png'
img_shum = 'overall_density_scatter_shum.png'
img_pres = 'overall_density_scatter_pres.png'

# --- 2. 加载图片 ---
try:
    img_a = mpimg.imread(img_temp)
    img_b = mpimg.imread(img_shum)
    img_c = mpimg.imread(img_pres)
except FileNotFoundError as e:
    print(f"错误: 找不到图片文件。 {e}")
    print("请确保图片文件与此脚本在同一目录下。")
    exit()

# --- 3. 创建 3x1 的子图布局 ---
# 宽高比 (2093) : (2113*3) 约等于 1:3
# figsize=(18, 6) 是一个很好的 3:1 比例
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(18, 6))

# --- 4. 在子图(a)中显示第一张图片 (第一行) ---
axes[0].imshow(img_a)
axes[0].axis('off') # 关闭坐标轴
axes[0].set_title('(a) Temperature', loc='left', fontsize=18, weight='bold')

# --- 5. 在子图(b)中显示第二张图片 (第二行) ---
axes[1].imshow(img_b)
axes[1].axis('off')
axes[1].set_title('(b) Specific Humidity', loc='left', fontsize=18, weight='bold')

# --- 6. 在子图(c)中显示第三张图片 (第三行) ---
axes[2].imshow(img_c)
axes[2].axis('off')
axes[2].set_title('(c) Pressure', loc='left', fontsize=18, weight='bold')

# --- 7. 调整布局并保存为单一文件 ---
# pad=1.0 在子图周围留出一点空间
plt.tight_layout(pad=1.0) 

output_filename = 'figure_4_1_combined.png' 
fig.savefig(
    output_filename, 
    dpi=150,  # 确保高分辨率以满足期刊要求
    bbox_inches='tight'
)

print(f"成功！已将三张图片合并为 (横向): {output_filename}")