"""Trace two feasible pathways and a direct hand-only control at 7 Nm."""
import argparse
import xml.etree.ElementTree as ET
from pressure_chart import *
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT=OUT/'fair'
GATE=24.196
DELAY=4.324
LIMIT=47.8-GATE
ALARM='#a4453d'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def load(tag,mode):
    name=tag+'_d4324_c07'
    row=read(ROOT/(name+'.json'))['branches'][mode]
    with np.load(ROOT/(name+'_'+mode+'.npz')) as x:
        a={k:x[k] for k in ('t','qpos','qvel','N','tau','ctrl')}
    return row,a
def axes(fig,pos):
    ax=fig.add_axes(pos)
    ax.set_axisbelow(True);ax.grid(axis='y',color='#e0e7eb',lw=.7)
    ax.tick_params(labelsize=9.1,length=2)
    return ax
def swatch(fig,x,y,label,c,ls='-'):
    fig.add_artist(Line2D((x,x+.019),(y,y),lw=2.2,ls=ls,c=c,transform=fig.transFigure))
    add(fig,x+.024,y,label,10.,c,True)
def graph(preview):
    g=np.fromstring(ET.parse(OUT/'transfer'/'ramp_chest_15b.xml').getroot().find('option').get('gravity'),sep=' ')
    h0,a0=load('standard','hands');h1,a1=load('warn','hands')
    h2,a2=load('gentle_hi','hands');hc,ac=load('lean','hybrid')
    assert h2['strict'] and hc['strict'] and not h0['strict'] and not h1['strict']
    same=(a1['t']<42.76)
    for k in ('qpos','qvel','ctrl','N','tau'):assert np.array_equal(a1[k][same],a2[k][same])
    fig=plt.figure(figsize=(15.1,10.85),dpi=150,facecolor=BG)
    add(fig,.038,.950,'肩部限到 7 N·m 时，两条路线都能把球推上去并停稳',20.3,TEXT,True)
    add(fig,.962,.950,'G1   /   12° → 15°   /   30 kg',12.2,TEXT,True,ha='right')
    add(fig,.039,.905,'从相同状态开始计时，提前 4.324 s 告知新限值。纯掌提前约束伺服命令并在停车时增加阻尼。手胸先换姿再降额。',10.8,MUTED)
    if preview:add(fig,.961,.905,'预览',10.3,RIGHT,True,ha='right')
    panel(fig,.038,.565,.924,.30)
    add(fig,.055,.834,'01   相对决策时刻的球心升高量 (cm)',12.5,TEXT,True)
    for x,label,c in ((.417,'原纯掌降额时改约束',ALARM),(.638,'纯掌预限幅及稳停',LEFT),(.839,'手胸分担',GREEN)):
        swatch(fig,x,.834,label,c)
    ax=axes(fig,[.089,.610,.845,.177])
    ax.axvspan(0.,DELAY,color='#f8f0df',alpha=.8)
    ax.axvspan(LIMIT-3.,LIMIT,color='#e9eff5',alpha=.95)
    for d in (35.,50.):ax.axhline(d,c='#667991',ls='--',lw=.8)
    for a,c in ((a2,LEFT),(ac,GREEN),(a0,ALARM)):
        h=-100.*(a['qpos'][:,36:39]-a['qpos'][0,36:39])@g/np.linalg.norm(g)
        ax.plot(a['t']-GATE,h,c=c,lw=1.9)
        ax.scatter(a['t'][-1]-GATE,h[-1],s=24,color=c,clip_on=False,zorder=5)
    ax.text(2.16,68,'预告期',fontproperties=font(),color='#825c21',ha='center',fontsize=9.8)
    ax.text(LIMIT-1.5,8.,'最后 3 s',fontproperties=font(),color=MUTED,ha='center',fontsize=9.6)
    ax.set(xlim=(0.,LIMIT),ylim=(-1.,80.),yticks=(0,20,35,50,70))
    ax.set_xticks([0.,DELAY,8.,12.,16.,20.,LIMIT],['0','4.324','8','12','16','20','23.60 s'])
    panel(fig,.038,.258,.441,.28);panel(fig,.495,.258,.467,.28)
    add(fig,.054,.506,'02   手胸路线的实际法向力 (N)',12.3,TEXT,True)
    swatch(fig,.301,.506,'两掌',LEFT);swatch(fig,.392,.506,'胸垫',GREEN)
    ax=axes(fig,[.083,.318,.37,.145])
    n=ac['N'][:4000];t=ac['t'][:4000]-GATE
    tx=t.reshape(-1,20).mean(axis=1)
    groups=np.column_stack([n[:,:2].sum(axis=1),n[:,2]]).reshape(-1,20,2).mean(axis=1)
    ax.stackplot(tx,*groups.T,colors=[LEFT,GREEN],alpha=.92)
    ax.axvline(DELAY,lw=1.1,ls='--',c='#7f4921')
    ax.set(xlim=(0.,8.),ylim=(0.,max(130.,groups.sum(axis=1).max()*1.08)))
    ax.set_xticks([0.,2.,DELAY,6.,8.],['0','2','4.324','6','8 s'])
    add(fig,.056,.280,'每 40 ms 取均值用于显示。验收逐 2 ms 物理步进行。',9.4,MUTED)
    add(fig,.513,.506,'03   纯掌稳停前后的球横向速度 (mm/s)',12.3,TEXT,True)
    ax=axes(fig,[.54,.318,.397,.145])
    ax.axhspan(-20,20,fc='#e3f2ea')
    for a,c in ((a1,'#b67536'),(a2,LEFT)):
        take=a['t']>=44.8-1.e-9
        ax.plot(a['t'][take]-44.8,1000.*a['qvel'][take,36],c=c,lw=1.4)
    ax.set(xlim=(0.,3.),ylim=(-40.,40.),yticks=(-40,-20,0,20,40))
    ax.set_xticks([0.,1.,2.,3.],['0','1','2','3 s'])
    swatch(fig,.520,.281,'原停车', '#b67536')
    swatch(fig,.660,.281,'加阻尼并调低球速反馈',LEFT)
    panel(fig,.038,.058,.924,.178)
    add(fig,.055,.204,'04   首次升高 50 cm 时的代价',12.4,TEXT,True)
    add(fig,.944,.204,'两组从决策到升高 50 cm 的球体重力势能均增加 147.15 J。',9.95,MUTED,ha='right')
    columns=[(.093,'姿态'),(.244,'用时 (s)'),(.403,'全身正功 (J)'),(.578,'肩力矩平方积分 (N·m)²·s'),(.75,'降额后硬截断帧'),(.888,'稳停最低高度 (cm)')]
    for x,name in columns:add(fig,x,.167,name,9.9,MUTED,ha='center')
    for y,name,z,c in ((.128,'纯掌',h2,LEFT),(.09,'手胸',hc,GREEN)):
        m=z['heights']['500']['energy']
        fields=[name,f"{m['seconds']:.2f}",f"{m['groups']['all']['positive_J']:.0f}",f"{m['groups']['shoulder']['norm_sq_Nm2s']:.0f}",
            f"{z['post_event_clip_pct']:.2f}%",f"{z['sustained_height_mm']/10.:.2f}"]
        for (x,_),v in zip(columns,fields):add(fig,x,y,v,11.,c,True,ha='center')
    add(fig,.038,.026,'纯掌为 gentle_hi，手胸为 lean。表中前 3 个数值列统计到 50 cm。硬截断比例统计到实验结束，稳停高度取最后 3 s 的最小值。这里只展示两个可行解。',9.7,MUTED)
    fig.savefig(ROOT/('two_paths_preview.png' if preview else 'two_paths.png'),facecolor=BG)
    plt.close(fig)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--preview',action='store_true')
    graph(ap.parse_args().preview)
