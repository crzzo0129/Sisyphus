"""Inspection plot from the raw 2 ms samples, with an explicit paired baseline."""
from pathlib import Path
import os,json,argparse
import numpy as np

OUT=Path(__file__).resolve().parent/'outputs'
os.environ.setdefault('MPLCONFIGDIR',str(OUT/'foot_plot_cache'))
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MultipleLocator

def load(tag,suffix):
    return json.loads((OUT/(tag+suffix+'.json')).read_text(encoding='utf8'))

def plot(tag,font):
    item=load(tag,'')
    before=item['before'];after=item['after']
    cases=[before['name'],after['name']]
    colors=['#AD4B30','#126C70'];labels=['原控制','改进控制']
    dark='#152C39';gray='#5B6B72';pale='#ECEFEF'
    chinese=FontProperties(fname=str(font))
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
        'axes.spines.bottom':False,'axes.spines.left':False,'axes.axisbelow':True,'axes.labelcolor':gray,
        'xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,'ytick.major.size':0,
        'text.color':dark,'axes.unicode_minus':False})
    fig=plt.figure(figsize=(13.2,8.7),facecolor='white')
    def text(x,y,label,size=12,col=dark,align='left'):
        fig.text(x,y,label,fontproperties=chinese,fontsize=size,color=col,ha=align,va='center')
    pct=100.*(1.-after['loaded']['peak_N']/before['loaded']['peak_N'])
    text(.057,.948,'接力推球时，足底瞬时冲击降低了 %.1f%%'%pct,23)
    text(.058,.902,'自由根 G1  ·  30 kg 球  ·  12° 至 17° 再越过圆弧坡顶  ·  原脚、摩擦与积分设置相同',12,gray)
    for j,row in enumerate([before,after]):
        text(.73+.117*j,.945,labels[j],11,colors[j])
        text(.73+.117*j,.906,'%.1f N'%row['loaded']['peak_N'],17,colors[j])
    a=fig.add_axes([.079,.525,.871,.265]);b=fig.add_axes([.079,.137,.389,.237]);c=fig.add_axes([.573,.137,.378,.237])
    text(.057,.843,'每次换脚附近的合计法向力峰值',15)
    text(.951,.843,'每 0.38 s 取一个最高实测点，按相位分组',10,gray,'right')
    text(.057,.422,'原峰值附近的 2 ms 实测样本',15)
    text(.545,.422,'不同时间窗的滑动平均峰值',15)
    for ax in (a,b,c):
        ax.grid(axis='y',color=pale,lw=1)
        ax.set_ylim(0 if ax is b else 300,1100)
        ax.yaxis.set_major_locator(MultipleLocator(200))
        ax.set_ylabel('N',rotation=0,labelpad=12)
    a.axvspan(15.48,29.78,color='#ECEDE5',alpha=.67,lw=0)
    a.text(22.63,1040,'胸垫接力控制窗口',color=gray,fontproperties=chinese,fontsize=10,ha='center')
    base=before['physical_peak']['t']
    widths=[2,4,6,10,20,40,80,100]
    peaks=[]
    for j,case in enumerate(cases):
        impact=load(case,'_impact')
        assert impact['qhash']==item[['before','after'][j]]['qhash']
        x=np.load(OUT/(case+'_audit.npz'))
        t=x['t'];y=x['ground_N'][:,:2].sum(axis=1)
        rows=sorted(impact['half_cycle_peaks'],key=lambda r:r['t'])
        clock=[q['t'] for q in rows];maximum=[q['pair_N'] for q in rows]
        peaks.append((clock,maximum))
        a.plot(clock,maximum,color=colors[j],lw=1.5,marker='o',ms=2.8,alpha=.94,zorder=4-j)
        dx=(t-base)*1.e3;ix=abs(dx)<22.
        b.plot(dx[ix],y[ix],color=colors[j],marker='o',lw=1.75,ms=3.8)
        h=[impact['maximum_mean_N_for_ms'][str(k)] for k in widths]
        c.plot(np.arange(len(h)),h,color=colors[j],marker='o',lw=1.75,ms=4.3)
    a.set_xlim(0,50.55);a.set_xticks(np.arange(0,51,5));a.set_xlabel('仿真时间  /  s',fontproperties=chinese)
    b.set_xlim(-20.2,20.2);b.set_xticks([-20,-10,0,10,20])
    b.set_xlabel('相对 %.3f s 的时间  /  ms'%base,fontproperties=chinese)
    c.set_xticks(np.arange(len(widths)),[str(q) for q in widths]);c.set_xlim(-.2,len(widths)-.8)
    c.set_xlabel('窗口宽度  /  ms',fontproperties=chinese)
    text(.058,.041,'统计球下坡度不低于 5° 的时段。双足法向力取实际受力接触的标量和。右下图用于判断脉冲宽度，原始峰值保留。',10,gray)
    out=OUT/(tag+'.png')
    if out.exists():raise FileExistsError(out)
    fig.savefig(out,dpi=155,facecolor='white')
    plt.close(fig)
    print(out.name)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--font',type=Path,default=Path(os.environ.get('WINDIR',''))/'Fonts'/'msyh.ttc')
    a=p.parse_args();plot(a.tag,a.font)
