import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.gridspec as gridspec
import os

# --- 1. 定义您的三张图片文件名 ---
img_temp = 'temp/nonlinear_trend_timeseries.png'
img_shum = 'shum/nonlinear_trend_timeseries.png'
img_pres = 'pres/nonlinear_trend_timeseries.png'

# --- 2. 加载图片 ---
try:
    img_a = mpimg.imread(img_temp)
    img_b = mpimg.imread(img_shum)
    img_c = mpimg.imread(img_pres)
except FileNotFoundError as e:
    print(f"❌ 错误: 找不到图片文件。 {e}")
    print("请确保图片文件与此脚本在相对路径下。")
    exit()

# --- 3. 创建 GridSpec 布局 (2行4列) ---
print("🚀 正在生成 2行布局 (第一行2张，第二行居中)...")
# 时间序列图通常较宽，设定一个较宽的画布尺寸 (14, 10)
fig = plt.figure(figsize=(14, 7.5)) 

# wspace 控制列间距，hspace 控制行间距
gs = gridspec.GridSpec(2, 4, figure=fig, wspace=0.1, hspace=0.2)

# --- 4. 绘制子图(a) (占据第1行，前2列) ---
ax1 = fig.add_subplot(gs[0, 0:2])
ax1.imshow(img_a)
ax1.axis('off')
ax1.set_title('(a) Temperature', loc='left', fontsize=16, weight='bold')

# --- 5. 绘制子图(b) (占据第1行，后2列) ---
ax2 = fig.add_subplot(gs[0, 2:4])
ax2.imshow(img_b)
ax2.axis('off')
ax2.set_title('(b) Specific Humidity', loc='left', fontsize=16, weight='bold')

# --- 6. 绘制子图(c) (占据第2行，中间2列 -> 完美居中) ---
ax3 = fig.add_subplot(gs[1, 1:3])
ax3.imshow(img_c)
ax3.axis('off')
ax3.set_title('(c) Surface Pressure', loc='left', fontsize=16, weight='bold')

# --- 7. 调整布局并保存 ---
output_filename = 'Spatial-mean_TimeSeries_Validation_combined.png'

fig.savefig(
    output_filename, 
    dpi=600,              # 600 DPI 满足顶级期刊要求
    bbox_inches='tight',  # 裁剪多余白边
    pad_inches=0.1        # 保护边缘文字
)

print(f"✅ 成功！已将三张图片合并为完美的金字塔布局: {output_filename}")
plt.close(fig)