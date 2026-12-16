"""Generate a local two-mode evidence figure from replayed trajectories."""
from pressure_chart import *
from bridge_stats import folder
from matplotlib.lines import Line2D

def load(name):return json.loads((folder/(name+'.json')).read_text(encoding='utf8'))
def draw(tag='shared_work_15'):
    paired=load(tag)
    q=paired['windows']['eight_cycles']
    a,b=q['hands'],q['hybrid']
    name=paired['hybrid'];J=load(name+'_check')
    raw=np.load(folder/(name+'.npz'))
    t=raw['t'];L,R,C=raw['N'][:,:3].T
    trigger=paired['trigger_s'];first=J['touch_s']
    mu=paired['scene']['mu_palm'];mass=paired['scene']['mass']
    blue='#1b6c97';orange='#bf5b24';green='#077967';dark='#14364d';light='#526a7b'
    fig=plt.figure(figsize=(15.,10.3),dpi=144,facecolor='#f5f7f8')
    add(fig,.039,.950,'从双手交替到胸部分担',23,bold=True)
    add(fig,.039,.906,'两组均移除 G1 头部几何，保留同一套掌垫、胸垫和脚，步频与末段目标速度相同。',11.3,light)
    add(fig,.96,.948,f'12° → 15°     /     {mass:.0f} kg     /     R = 0.72 m',14,dark,True,ha='right')
    add(fig,.96,.909,f'掌面摩擦系数 {mu:.2f}     ·     每 2 ms 采样',10.5,light,ha='right')
    panel(fig,.037,.601,.926,.268)
    add(fig,.056,.838,'01   上坡时的实测负荷和交接时机',13.6,bold=True)
    add(fig,.947,.838,'两条曲线均取前 0.76 s 均值。触发还需满足坡度和站位条件。',10.8,light,ha='right')
    ax=fig.add_axes([.083,.657,.826,.133])
    ax.grid(axis='y',color=BORDER,lw=.6)
    use=(t>=.76)&(t<34.75)
    ax.plot(t[use],raw['reading'][use,1],c=dark,lw=1.7)
    ax.axhline(80.,c=dark,ls='--',lw=.8,alpha=.6)
    ax.set(xlim=(0.,35.),ylim=(57,max(92.,float(raw['reading'][use,1].max())+2.)),yticks=[60,65,70,75,80,85,90],xticks=range(0,36,5))
    ax.set_ylabel('等效推力 (N)',fontproperties=font(),color=dark)
    a2=ax.twinx()
    a2.plot(t[use],raw['reading'][use,3],c=blue,lw=2.)
    a2.set(ylim=(11.0,15.9),yticks=[12,13,14,15])
    a2.set_ylabel('脚下坡度 (°)',fontproperties=font(),color=blue)
    a2.tick_params(axis='y',colors=blue)
    ax.axvline(trigger,c=orange,lw=1.4)
    ax.axvline(first,c=green,lw=1.4)
    ax.axvspan(trigger,first,color=orange,alpha=.075)
    ax.text(trigger-.3,61.6,f'{trigger:.2f} s  启动靠近',fontsize=10,c=orange,ha='right',fontproperties=font(True))
    ax.text(first+.3,61.6,f'{first:.2f} s  胸垫触球',fontsize=10,c=green,fontproperties=font(True))
    ax.text(1.5,81.,'80 N 触发阈值',fontsize=9.6,c=dark,fontproperties=font())
    ax.set_xlabel('时间 (s)',fontproperties=font(),labelpad=2)
    panel(fig,.037,.126,.466,.444)
    add(fig,.056,.537,'02   交接前后的实际法向力',13.5,bold=True)
    ax=fig.add_axes([.083,.257,.393,.213])
    sel=(t>=25.50)&(t<30.50)
    for sig,color,label in ((L,blue,'左掌'),(R,orange,'右掌'),(C,green,'胸垫')):
        ax.plot(t[sel],sig[sel],c=color,lw=1.05,label=label)
    ax.axvline(first,lw=1.,color=green,ls='--')
    ax.legend(ncol=3,frameon=False,prop=font(),loc='lower center',bbox_to_anchor=(.5,1.0),borderpad=0)
    ax.set(xlim=(25.5,30.5),ylim=(0,180),yticks=[0,40,80,120,160])
    ax.grid(axis='y',lw=.6,c=BORDER)
    ax.set_ylabel('法向力 (N)',fontproperties=font());ax.set_xlabel('时间 (s)',fontproperties=font(),labelpad=3)
    add(fig,.058,.188,f"胸垫承担巡航法向载荷的 {b['chest_normal_pct']:.1f}%，贡献等效推进力的 {b['chest_drive_pct']:.1f}%。",10.5,dark,True)
    add(fig,.058,.154,f"胸部仍在滑动，平均滑速为 {b['chest']['weighted_slip_mps']:.3f} m/s。双手继续辅助调节。",10.3,light)
    panel(fig,.522,.126,.441,.444)
    add(fig,.541,.537,'03   同速上坡，负担移到了哪里',13.5,bold=True)
    add(fig,.543,.498,f"末段 8 个完整周期，纯掌和手胸分担分别前进 {a['displacement_m']:.3f} 和 {b['displacement_m']:.3f} m。",10.4,light)
    add(fig,.544,.459,'测量项',10.2,light,True)
    add(fig,.755,.459,'纯掌',10.2,blue,True,ha='right')
    add(fig,.850,.459,'手胸分担',10.2,green,True,ha='right')
    add(fig,.942,.459,'相对变化',10.2,light,True,ha='right')
    entries=[('肩峰值力矩 (N·m)','shoulder','peak_Nm',2),
             ('腕俯仰与偏航峰值 (N·m)','wrist_pitch_yaw','peak_Nm',2),
             ('肘峰值力矩 (N·m)','elbow','peak_Nm',2),
             ('膝正功 (J)','knee','positive_J',1),
             ('足底滑速 (mm/s)','feet','weighted_slip_mps',1),
             ('全身正功 (J/m)','all','positive_J_m',1)]
    for j,(label,grp,key,dec) in enumerate(entries):
        y=.414-.047*j
        vals=[q0['groups'][grp][key] if grp!='feet' else q0[grp][key]*1000. for q0 in (a,b)]
        delta=100.*(vals[1]/vals[0]-1.)
        fig.add_artist(Line2D([.542,.944],[y+.024,y+.024],color=BORDER,lw=.62,transform=fig.transFigure))
        add(fig,.544,y,label,10.25,dark)
        for xp,col,val in zip((.755,.850),(blue,green),vals):
            add(fig,xp,y,f'{val:.{dec}f}',10.8,col,True,ha='right')
        add(fig,.942,y,f'{delta:+.1f}%',10.6,green if delta<0 else orange,True,ha='right')
    add(fig,.039,.083,'等效推力为沿坡推力加上促滚力矩除以球半径。逐关节计算每步力矩与平均角速度的乘积，取正值后积分。该机械正功无法直接换算电池续航。',10.4,light)
    add(fig,.039,.048,'结果来自单一已知地形与刚体接触模型。原头部网格虚拟复装时，手胸分担姿态会与球相交约 11 cm。',10.4,light)
    fig.savefig(folder/(tag+'.png'),dpi=155)
    plt.close(fig)

if __name__=='__main__':draw(*sys.argv[1:])
