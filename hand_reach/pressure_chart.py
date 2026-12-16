"""Plot measured forces at a predeclared mid-run cycle, without interpolation."""
from pathlib import Path
import numpy as np
import json,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch,Rectangle
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import to_rgb

OUT=Path(__file__).resolve().parent/'outputs'
CJK=Path('C:/Windows/Fonts/msyh.ttc')
CJK_B=Path('C:/Windows/Fonts/msyhbd.ttc')
def font(bold=False):
    path=CJK_B if bold else CJK
    return FontProperties(fname=str(path)) if path.exists() else FontProperties(family='Noto Sans CJK SC')
plt.rcParams.update({'axes.unicode_minus':False,'font.family':'DejaVu Sans','font.size':10,
    'axes.edgecolor':'#d4dde3','text.color':'#13283a','axes.labelcolor':'#41596a','xtick.color':'#546672',
    'ytick.color':'#546672','axes.spines.top':False,'axes.spines.right':False})
BG='#f3f6f7'
TEXT='#122b3c'
MUTED='#506675'
BORDER='#d7e1e6'
LEFT='#076c94'
RIGHT='#bc5025'
GREEN='#087967'
def mix(color,f):
    return np.array(to_rgb(color))*f+np.ones(3)*(1.-f)
def add(fig,x,y,s,size=11,color=TEXT,bold=False,**kwargs):
    opts=dict(ha='left',va='center',fontproperties=font(bold),fontsize=size,color=color)
    opts.update(kwargs)
    return fig.text(x,y,s,**opts)
def panel(fig,l,b,w,h):
    box=FancyBboxPatch((l,b),w,h,boxstyle='round,pad=.002,rounding_size=.008',
        transform=fig.transFigure,fc='white',ec='#dae4e8',lw=.8,zorder=-10)
    fig.add_artist(box)
def levels(axis,t,A,color,mask=None):
    axis.plot(t,A,c=color,lw=1.5,solid_capstyle='round')
    axis.fill_between(t,A,0,color=color,lw=0,alpha=.12)
def plot(name='walk_support_n7m27h125',out=None):
    a=np.load(OUT/(name+'.npz'))
    report=json.loads((OUT/(name+'_audit.json')).read_text(encoding='utf8'))
    cfg=json.loads(str(a['meta']))
    z=np.load(OUT/(name+'_audit.npz'))
    n=cfg['pad']['count']
    tiled=cfg['pad'].get('family')=='tile'
    label='切平分块' if tiled else '球面接触元'
    if tiled:
        zones=json.loads((OUT/(name+'_zones.json')).read_text(encoding='utf8'))
    g,sc=cfg['gait'],cfg['scene']
    t=a['t']
    N=z['N']
    if tiled:N=np.load(OUT/(name+'_zones.npz'))['grid']
    L,R=N.sum(axis=2).T
    T=2*g['step_t']
    # The same middle cycle and phases are used for every comparison.
    t0=g['start']+.5*g['ramp']+g['phase_delay']+T*int(g['stop_cycle']//2)
    focus=(t>=t0-.35*T)&(t<t0+1.35*T)
    ix=[np.argmin(abs(t-t0-T*p)) for p in (.25,.50,.75)]
    fig=plt.figure(figsize=(13.2,10.4),dpi=160,facecolor=BG)
    add(fig,.042,.958,'交替推球时，掌力落在哪里？',22,bold=True)
    add(fig,.96,.959,f"G1  /  {sc['slope']:g}° 上坡   ·   {sc['mass']:g} kg   ·   球径 {2*sc['R']:.2f} m",
        12,color=MUTED,ha='right')
    add(fig,.042,.92,f"全身动力学仿真    每掌 {n} 个{label}    记录间隔 {1000*sc['dt']:g} ms    仅由 29 个关节位置指令驱动",11,MUTED)
    broad=zones['motion_zone_wide_pct'] if tiled else report['motion_wide8_pct']
    unique=zones['motion_zone_single_pct'] if tiled else report['motion_single_pct']
    vals=[('稳态二维分布承力',f"{broad:.2f}%",GREEN),
          ('单区独占超八成' if tiled else '单元独占超八成',f"{unique:.2f}%",TEXT),
          ('掌面法向误差',f"{report['motion_angle_deg']:.2f}°",TEXT),
          ('掌球切向滑移',f"{1000*report['motion_palm_slip_mps']:.1f} mm/s",TEXT)]
    for i,(label,value,color) in enumerate(vals):
        x=.04+i*.232
        panel(fig,x,.812,.222,.082)
        add(fig,x+.013,.871,label,10.5,MUTED)
        add(fig,x+.013,.835,value,18,color,True)
    panel(fig,.04,.483,.918,.306)
    add(fig,.058,.759,'中段换手的实测法向力',13,bold=True)
    add(fig,.688,.759,'● 左掌',11,LEFT,True)
    add(fig,.777,.759,'● 右掌',11,RIGHT,True)
    add(fig,.866,.759,'单位 N',10,MUTED)
    ax=fig.add_axes([.09,.544,.842,.181])
    levels(ax,t[focus],L[focus],LEFT)
    levels(ax,t[focus],R[focus],RIGHT)
    ax.set_xlim(t[focus][0],t[focus][-1])
    top=max(120.,10*np.ceil(1.22*max(L[focus].max(),R[focus].max())/10))
    ax.set_ylim(0,top)
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.7,color='#dbe4ea')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.1f}'))
    for j,k0 in enumerate(ix):
        ax.axvline(t[k0],lw=.9,color='#59727e',dashes=(3,4))
        ax.text(t[k0],top*.91,'ABC'[j],ha='center',va='center',weight='bold',size=10,
            bbox=dict(boxstyle='circle,pad=.28',fc='white',ec='#8ba1ac',lw=.9))
    line='按行走中间周期预先指定三个相位取样。下方数字为对应采样时刻掌面九区的法向力。' if tiled else '按行走中间周期预先指定三个相位取样。下方数字为对应采样时刻各接触元的法向力。'
    add(fig,.09,.504,line,9.7,MUTED)
    add(fig,.931,.504,'时间  /  s',9.7,MUTED,ha='right')
    yz=np.array([(0,0),(-40,-27),(-40,27),(40,-27),(40,27),(0,-27),(0,27)]) if n==7 else (
        np.array([(y,z) for y in (-cfg['pad']['y'],0.,cfg['pad']['y']) for z in (-cfg['pad']['z'],0.,cfg['pad']['z'])])*1000)
    if tiled:yz=np.array([(i*110/3,j*85/3) for i in (-1,0,1) for j in (-1,0,1)])
    for j,k0 in enumerate(ix):
        l=.04+.31*j
        panel(fig,l,.159,.298,.303)
        add(fig,l+.016,.434,'ABC'[j]+'   '+['左掌主推','交接','右掌主推'][j],12,bold=True)
        add(fig,l+.278,.434,f'{t[k0]:.3f} s',10.2,MUTED,ha='right')
        for hand,(color,label) in enumerate([(LEFT,'左'),(RIGHT,'右')]):
            h0=.287-.117*hand
            p=N[k0,hand]
            add(fig,l+.048,h0+.073,label+'掌',10.8,color,True,ha='center')
            add(fig,l+.048,h0+.044,f'{p.sum():.1f} N',10,TEXT,True,ha='center')
            ab=fig.add_axes([l+.102,h0+.003,.166,.106])
            ab.set_xlim(-63,63);ab.set_ylim(-51,51);ab.set_aspect('equal')
            ab.axis('off')
            ab.add_patch(FancyBboxPatch((-55,-42.5),110.,85.,boxstyle='round,pad=0,rounding_size=8',
                facecolor='#f5f8f9',edgecolor='#d4e1e6',linewidth=.8))
            for (y,v),val in zip(yz,p):
                f=min(1.,val/16.)
                fc=mix(color,.12+.88*f) if val>.02 else '#e4ebee'
                if tiled:
                    ab.add_patch(Rectangle((y-110/6,v-85/6),110/3,85/3,fc=fc,ec='white',lw=1.2,zorder=2))
                else:ab.scatter([y],[v],s=287,facecolors=[fc],edgecolors='white',linewidth=.6,zorder=2)
                ab.text(y,v,f'{val:.1f}' if val>=.05 else '0',size=7.3,ha='center',va='center',
                        color='white' if f>.52 else (TEXT if val>=.05 else '#7f969e'),zorder=4)
    add(fig,.041,.128,'怎样读图',11,TEXT,True)
    line='各掌以局部 y 轴向右、z 轴向上显示。颜色表示该区总法向力，16 N 以上使用同一深色。' if tiled else '各掌以局部 y 轴向右、z 轴向上显示。颜色越深，单元法向力越高，16 N 以上使用同一深色。'
    add(fig,.12,.128,line,10,MUTED)
    add(fig,.041,.095,'二维分布',11,TEXT,True)
    unit='区域' if tiled else '单元'
    add(fig,.12,.095,f'同掌至少 3 个{unit}各承载 ≥10%，且载荷加权接触点的短轴和长轴标准差分别 ≥8 mm、≥10 mm。',10,MUTED)
    add(fig,.041,.062,'统计范围',11,TEXT,True)
    add(fig,.12,.062,'上方四项按匀速参考段的法向冲量加权。离散接触能检验载荷是否分散，无法据此换算真实皮肤压强或连续接触面积。',9.8,MUTED)
    path=OUT/((out or name+'_pressure')+'.png')
    fig.savefig(path,dpi=160)
    plt.close(fig)
    return str(path)
if __name__=='__main__':print(plot(*sys.argv[1:]))
