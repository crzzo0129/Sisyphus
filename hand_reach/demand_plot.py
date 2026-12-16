"""Show the difference between servo demand and physically applied torque.

The selected pair is the 10 Nm prepared, unaware condition. Both branches
finish, so the question is how often they depend on saturation. The full
failure map remains in condition_plot rather than being filtered here.
"""
from pressure_chart import *
from matplotlib.lines import Line2D
import argparse

IDX=np.array([15,16,17,22,23,24])

def plot(preview):
    home=OUT/'caps'
    folder=OUT/'caps_unaware'
    ref='comparison_partial' if preview else 'comparison'
    results=json.loads((home/(ref+'.json')).read_text(encoding='utf8'))
    if not preview:assert results['audits_ok']
    gain=np.array(results['shoulder_Kp'])
    t0=results['gate_s'];onset=results['delayed_onset_s'];delay=onset-t0
    ceiling=10.
    data={}
    for mode in ('hands','hybrid'):
        with np.load(folder/('prepared_c10_'+mode+'.npz')) as a:
            t=a['t']-t0
            raw=abs((a['ctrl'][:,IDX]-a['qpos'][:,IDX+7])*gain).max(axis=1)
            actual=abs(a['tau'][:,IDX]).max(axis=1)
            z=a['N'][:,2]
            limit=a['active_cap']
        row=next(x for x in results['records'] if x['schedule']=='prepared' and x['information']=='unaware'
            and x['mode']==mode and x['cap_Nm']==10)
        assert row['status']=='pass' and max(abs(np.minimum(raw,limit)-actual))<1.e-7
        assert int(sum(raw-actual>1.e-7))==row['clip_count']
        data[mode]=dict(t=t,raw=raw,actual=actual,N=z,limit=limit,row=row)
    fig=plt.figure(figsize=(14.1,8.3),dpi=150,facecolor=BG)
    add(fig,.042,.941,'两种推法都能完成，肩关节需要多久顶着上限工作？',19.5,TEXT,True)
    add(fig,.042,.884,'规划器始终保留 23.5 N·m 的肩部上限。降额后，仿真器将每个肩关节的实际驱动力矩限制在 10 N·m 内。',10.9,MUTED)
    add(fig,.958,.940,'12° → 15°    /    30 kg',12.,TEXT,True,ha='right')
    for j,(name,title) in enumerate((('hands','继续交替手推'),('hybrid','提前转为手胸分担'))):
        D=data[name];row=D['row'];b=.505-.364*j
        panel(fig,.041,b,.918,.328)
        add(fig,.066,b+.291,title,13.4,TEXT,True)
        add(fig,.309,b+.291,f"降额后发生截断的时间占比  {row['clip_fraction_pct']:.2f}%",11.3,RIGHT,True)
        add(fig,.937,b+.291,f"六轴实际力矩的合成均方根  {row['post_cap_norm_rms_Nm']:.2f} N·m",10.9,GREEN,True,ha='right')
        ax=fig.add_axes([.106,b+.073,.823,.176])
        ax.set(xlim=(0.,13.604),ylim=(0.,26.5),yticks=(0,5,10,15,20,25),xticks=(0,2,4.324,6,8,10,12,13.6))
        ax.set_xticklabels(('0','2','4.324','6','8','10','12','13.6'))
        ax.set_ylabel('最大绝对力矩 (N·m)',fontproperties=font(),labelpad=7)
        ax.set_xlabel('从共同决策状态起算的时间 (s)',fontproperties=font(),labelpad=3)
        ax.grid(axis='y',c=BORDER,lw=.65)
        t=D['t'];actual=D['actual'];command=D['raw']
        ax.fill_between(t,actual,command,where=command>actual+1.e-7,color='#c86230',alpha=.25)
        ax.plot(t,command,c=RIGHT,lw=1.2,alpha=.9)
        ax.plot(t,actual,c=GREEN,lw=1.55)
        ax.step(t,D['limit'],where='post',lw=1.,ls=(0,(5,3)),c='#536777')
        ax.axvline(delay,c='#536777',lw=1.,ls='--')
        if name=='hybrid':
            when=t[np.flatnonzero(D['N']>2.)[0]]
            ax.axvline(when,c=LEFT,lw=1.,ls=':')
            ax.text(when-.08,3.,'胸垫触球',c=LEFT,ha='right',fontproperties=font(True),fontsize=9.2)
        ax.text(delay+.12,24.,'肩部降额',fontproperties=font(True),c=MUTED,fontsize=9.3,va='top')
    for x,label,c in ((.061,'原始伺服力矩需求',RIGHT),(.282,'实际关节驱动力矩',GREEN),(.502,'物理硬上限',MUTED)):
        fig.add_artist(Line2D([x,x+.037],[.088,.088],c=c,lw=1.8,ls='--' if c==MUTED else '-',
            transform=fig.transFigure))
        add(fig,x+.046,.088,label,10.,c)
    add(fig,.042,.039,'曲线取左右肩俯仰、侧摆及偏航六轴中最大的绝对值。任一肩轴超出物理上限即记该 2 ms 时间步发生截断。此图仅展示两组都通过的一档，其余档位见完整网格。',9.55,MUTED)
    fig.savefig(home/('clip_preview.png' if preview else 'clip_demand.png'),facecolor=BG)
    plt.close(fig)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--preview',action='store_true')
    plot(ap.parse_args().preview)
