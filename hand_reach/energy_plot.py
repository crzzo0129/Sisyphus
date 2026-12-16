"""Equal-height result grid, the duration tradeoff and a voluntary arm bound."""
from pressure_chart import *
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT=OUT/'caps'
def get(path):return json.loads((ROOT/path).read_text(encoding='utf8'))
def paint(fig,x,y,w,h,val):
    color='#e8edef';t='—';ink='#8596a1'
    if val is not None:
        ink=GREEN if val<0 else RIGHT
        color=mix(ink,.07+.18*min(1.,abs(val)/22.))
        t=f'{val:+.1f}%'
    box=FancyBboxPatch((x-w*.5,y-h*.5),w,h,boxstyle='round,pad=0.,rounding_size=.004',
        transform=fig.transFigure,fc=color,ec='none',lw=0)
    fig.add_artist(box)
    add(fig,x,y,t,11.0,ink,True,ha='center')

def plot():
    z=get('energy.json');vol=get('voluntary.json')
    assert z['all_pairs_audited']
    data={(k['information'],k['schedule'],k['cap_Nm']):k['equal_height'] for k in z['pairs']}
    all_v=[q['350']['delta']['positive_pct'] for q in data.values() if '350' in q]
    n=len(all_v);extra=sum(v<0 for v in all_v)
    selected=[('aware','at_gate',25),('unaware','at_gate',13),('unaware','prepared',13),('unaware','prepared',10)]
    names=['未降额','立即降至 13','延后降至 13','延后降至 10']
    colors=['#29465d','#22779c','#8063a7','#087461']
    shape=['o','D','s','^']
    fig=plt.figure(figsize=(14.9,10.6),dpi=154,facecolor=BG)
    add(fig,.039,.951,'球心升高相同距离，换成胸推会减少全身机械正功吗？',21.5,TEXT,True)
    add(fig,.039,.903,f'42 对条件中有 {n} 对都满足严格标准。球心升高 35 cm 时，其中 {extra} 对的手胸方案全身正功更低，均发生在规划器仍沿用旧上限的情形。',11.0,MUTED)
    add(fig,.959,.951,'12° → 15°    /    30 kg    /    G1',12.5,TEXT,True,ha='right')
    panel(fig,.037,.545,.926,.321)
    add(fig,.054,.832,'01   从相同决策状态出发，手胸相对纯掌的机械正功变化',13.1,TEXT,True)
    add(fig,.94,.832,'负值为手胸正功更低，横线表示至少一种动作未严格通过。',10.,MUTED,ha='right')
    add(fig,.056,.789,'肩部物理限值 (N·m)',10.,MUTED)
    caps=(25,22,19,16,13,10,7)
    x0=.332;dx=.0888
    for i,cap in enumerate(caps):add(fig,x0+dx*i,.789,str(cap),11.,TEXT,True,ha='center')
    for i,(sch,schname) in enumerate(zip(('full','at_gate','prepared'),('全程受限','当场降额','延后 4.324 s'))):
        yc=.737-.074*i
        add(fig,.057,yc,schname,11.25,TEXT,True)
        for j,(info,label) in enumerate((('aware','更新上限'),('unaware','保留旧值'))):
            y=yc+(.5-j)*.033
            add(fig,.193,y,label,10.,MUTED)
            for k,cap in enumerate(caps):
                q=data[(info,sch,cap)]
                val=q['350']['delta']['positive_pct'] if '350' in q else None
                paint(fig,x0+k*dx,y,dx-.005,.030,val)
    panel(fig,.037,.115,.451,.403);panel(fig,.505,.115,.458,.403)
    add(fig,.055,.485,'02   计入交接后，正功优势何时出现？',12.5,TEXT,True)
    add(fig,.055,.449,'除未降额基准，三条曲线均保留旧规划上限。单位为 N·m。',9.6,MUTED)
    ax=fig.add_axes([.094,.228,.365,.189])
    ax.set(xlim=(9,41),ylim=(-25,22),xticks=(10,20,30,35,40),yticks=(-20,-10,0,10,20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:+.0f}%' if v else '0%'))
    ax.grid(axis='y',lw=.7,c=BORDER)
    ax.axhline(0,c='#71909d',lw=1.)
    ax.axvline(35,c='#667b8b',lw=1.,ls=(0,(3,3)))
    ax.set_xlabel('决策后球心升高量 (cm)',fontproperties=font(),labelpad=2)
    ax.tick_params(axis='both',labelsize=9.)
    for j,(key,label,c,m) in enumerate(zip(selected,names,colors,shape)):
        q=data[key]
        t=[int(h)/10. for h in q];y=[q[h]['delta']['positive_pct'] for h in q]
        ax.plot(t,y,c=c,lw=1.8,marker=m,ms=5.7,mec='white',mew=.6)
        l=.061+j*.106
        fig.add_artist(Line2D((l,l+.014),(.149,.149),lw=1.7,marker=m,ms=4.5,c=c,transform=fig.transFigure))
        add(fig,l+.019,.149,label,8.6,c)
    add(fig,.524,.485,'03   保持手推，主动降低肩关节规划上限',12.5,TEXT,True)
    add(fig,.524,.449,'物理上限固定 25 N·m。对同一伺服命令逐步复播，无肩部硬截断。',9.55,MUTED)
    xs=[.570,.677,.790,.895]
    for x,t in zip(xs,('规划上限','正功 (J)','肩累计负担','用时 (s)')):add(fig,x,.406,t,10,MUTED,True,ha='center')
    seq=[r for r in vol['records'] if r['mode']=='hands' and r['status']=='pass']
    base=seq[0]['equal_height']['350']['groups']['shoulder']['norm_sq_Nm2s']
    for i,r in enumerate(seq):
        y=.366-i*.039
        u=r['equal_height']['350']
        b=u['groups']
        value=b['shoulder']['norm_sq_Nm2s']/base
        vals=(f"{r['actual_planner_upper_Nm']:.2f}",f"{b['all']['positive_J']:.1f}",
             '基准' if i==0 else f'{100.*(value-1.):+.1f}%',f"{u['seconds']:.2f}")
        best=abs(r['actual_planner_upper_Nm']-15.04)<1.e-8
        if best:
            fig.add_artist(Rectangle((.529,y-.017),.413,.034,transform=fig.transFigure,fc='#e1f1ec',ec='none'))
        for x,t in zip(xs,vals):add(fig,x,y,t,10.9,GREEN if best else TEXT,best,ha='center')
    add(fig,.524,.153,'上限为 9.40 和 6.58 N·m 时任务失败。肩累计负担按六轴力矩平方积分计。',9.25,MUTED)
    add(fig,.039,.072,'机械正功按各关节实际扭矩与平均角速度的乘积逐轴取正，累积至球心首次达到指定升高量。两种动作允许耗时与机器人末态不同。',10.1,MUTED)
    add(fig,.039,.037,'图中的每对条件为确定性仿真。25 N·m 的同一基准出现在不同方案中，计数不表示独立重复次数。此处没有电机损耗或电池模型。',9.9,MUTED)
    fig.savefig(ROOT/'energy.png',facecolor=BG)
    plt.close(fig)
if __name__=='__main__':plot()
