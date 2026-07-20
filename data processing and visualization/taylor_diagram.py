# taylor_diagram.py

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy

fig12_size = {
    'corr_text' : 26,
    'corr_tick' : 22,
    'sd' : 22,
    'tick': 22,
    'rmse': 18,
}

fig11_size = {
    'corr_text' : 22,
    'corr_tick' : 20,
    'sd' : 22,
    'tick': 18,
    'rmse': 16,
}

class TaylorDiagram:
    def __init__(self, ref_std, fig=None, rect=111, label='Reference', s_max=None, s_min=0, flag = 'fig12'):
        if flag == 'fig12':
            self.size_dict = fig12_size
        elif flag == 'fig11':
            self.size_dict = fig11_size
        self.ref_std = ref_std
        if fig is None: fig = plt.figure()
        self.ax = fig.add_subplot(rect, polar=True)
        self.ax.set_thetamin(0); self.ax.set_thetamax(90)
        self.ax.set_rlim(s_min, s_max)

        self.ax.text(np.pi/4, s_max * 1.12, "Correlation Coefficient",
                     ha='center', va='center', rotation=-45, fontsize=self.size_dict['corr_text']) 

        self.ax.text(np.deg2rad(110), s_max * 0.5, "Standard Deviation", ha='center', va='center', rotation=90, fontsize=self.size_dict['sd'])
        self.ax.set_yticklabels([])
        r_ticks = self.ax.get_yticks()
        
        for tick in r_ticks[:-1]:
            if tick == 0: continue
            self.ax.text(np.pi/2, tick, f'{tick:.1f} ', ha='right', va='center', fontsize=self.size_dict['tick'])  #Y轴

        for tick in r_ticks[:-1]: 
            if tick == 0: continue
            
            # 核心修正 1：获取 y 轴方向的变换，并强制增加 12 个点的物理位移
            # 这种方式不依赖 R 的缩放，保证所有数字的 Pad 视觉上完全等距
            trans = offset_copy(self.ax.transData, fig=fig, x=0, y=-12, units='points')

            self.ax.text(
                0,              # 角度严格对准 0（水平轴）
                tick,           # 半径严格对准刻度点，不人为做减法
                f'{tick:.1f}', 
                transform=trans, # 应用物理像素级向下偏移
                ha='center',    # 绝对水平居中
                va='top',       # 文字在点下方生长
                fontsize=self.size_dict.get('tick', 22),
                clip_on=False,  # 强制不剪裁，防止刻度消失
                zorder=11
            ) #X轴

        self.ax.grid(True, axis='y', linestyle='--', color='gray', alpha=0.8)
        self.ax.grid(True, axis='x', linestyle='-', color='gray', alpha=0.5)

        default_ticks = np.array([0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1])
        self.ax.set_xticks(np.arccos(default_ticks))
        self.ax.set_xticklabels([f'{c:.2f}' for c in default_ticks], fontsize=self.size_dict['corr_tick']) #相关系数弧线
        self.ax.tick_params(axis='x', pad=15)

        self.ref_point = self.ax.plot([0], self.ref_std, 'k*', markersize=15, label=label, zorder=11, clip_on=False)[0]
        self.sample_points = []
        
    def add_sample(self, std, r, *args, **kwargs):
        point = self.ax.plot(np.arccos(r), std, *args, **kwargs)[0]
        self.sample_points.append(point)
        return point
        
    def add_contours(self, **kwargs):
        rs, ts = np.meshgrid(np.linspace(*self.ax.get_ylim()), np.linspace(*self.ax.get_xlim(), 100))
        rms = np.sqrt(self.ref_std**2 + rs**2 - 2 * self.ref_std * rs * np.cos(ts))
        
        levels = np.linspace(0, self.ax.get_rmax(), 6)[1:]

        contours = self.ax.contour(ts, rs, rms, levels=levels, **kwargs)
        
        if contours.allsegs[0]:
            label_positions = []
            # 针对小量程图，探测角度需要更靠右（角度更小），以防左侧弧线太短
            for level in levels:
                # 探测梯度：从 75度(1.3rad) 到 15度(0.2rad)
                # for target_theta in [1.3, 1.1, 0.9, 0.7, 0.5, 0.3, 0.2]:
                for target_theta in [1.4, 1.1, 0.9, 0.6, 0.4, 0.2, 0.1]:
                    a, b, c = 1, -2 * self.ref_std * np.cos(target_theta), self.ref_std**2 - level**2
                    discriminant = b**2 - 4*a*c
                    if discriminant >= 0:
                        r_root = (-b + np.sqrt(discriminant)) / (2*a)
                        if (self.ax.get_ylim()[0]) <= r_root <= (self.ax.get_ylim()[1]):
                            label_positions.append((target_theta, r_root))
                            break

            # --- 核心修正点 ---
            texts = plt.clabel(contours, 
                               inline=False,    # 关键：设为 False，文字浮在线上，不再受线段长度限制
                               fontsize=self.size_dict.get('rmse', 18), 
                               fmt='%.1f', 
                               manual=label_positions if label_positions else None)
            
            for t in texts:
                # 增加背景确保在不打断虚线的情况下数字依然清晰
                t.set_bbox(dict(facecolor='white', edgecolor='none', pad=0.5))
                t.set_zorder(5)
                # 强制关闭剪裁，防止靠近原点的标注被隐藏
                t.set_clip_on(False)