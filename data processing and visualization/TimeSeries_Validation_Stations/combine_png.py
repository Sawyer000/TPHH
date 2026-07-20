import matplotlib.pyplot as plt
import matplotlib.image as mpimg

img_temp = 'Mean_TimeSeries_Validation_temp.png'
img_shum = 'Mean_TimeSeries_Validation_shum.png'
img_pres = 'Mean_TimeSeries_Validation_pres.png'

try:
    img_a = mpimg.imread(img_temp)
    img_b = mpimg.imread(img_shum)
    img_c = mpimg.imread(img_pres)
except FileNotFoundError as e:
    print(f"错误: 找不到图片文件。 {e}")
    print("请确保图片文件与此脚本在同一目录下。")
    exit()

fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(6, 6))

axes[0].imshow(img_a)
axes[0].axis('off') # 关闭坐标轴
axes[0].set_title('(a) Temperature', loc='left', fontsize=10, weight='bold')

axes[1].imshow(img_b)
axes[1].axis('off')
axes[1].set_title('(b) Specific Humidity', loc='left', fontsize=10, weight='bold')

#axes[2].imshow(img_c)
#axes[2].axis('off')
#axes[2].set_title('(c) Pressure', loc='left', fontsize=10, weight='bold')

# pad=1.0 在子图周围留出一点空间
plt.tight_layout(pad=1.0) 

output_filename = 'Mean_TimeSeries_Validation_combined_vertical.png' # 更改了文件名以防覆盖
fig.savefig(
    output_filename, 
    dpi=300,  # 确保高分辨率以满足期刊要求
    bbox_inches='tight'
)

print(f"成功！已将两张图片合并为 (纵向): {output_filename}")