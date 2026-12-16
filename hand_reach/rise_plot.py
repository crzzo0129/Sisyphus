"""Read the exact-equal-height JSON and render a compact evidence figure."""
from pressure_chart import *
from matplotlib.ticker import FuncFormatter

NAMES=('plateau','early_deg16','early_m32')
LABELS=('15° 30 kg · 上段交接','16° 30 kg · 提前交接','15° 32 kg · 提前交接')
COLORS=('#186992','#be572d','#097763')
MARKERS=('o','s','^')

def plot(tag='equal_height'):
    path=OUT/'rise'
    z=json.loads((path/(tag+'.json')).read_text(encoding='utf8'))['cases']
    fig=plt.figure(figsize=(14.5,8.5),facecolor=BG,dpi=155)
    add(fig,.039,.943,'同样把球推高 35 cm，胸推减轻了多少肩部负担？',21,bold=True)
    add(fig,.039,.891,'从同一触发状态出发，比较继续交替手推和开始手胸交接。每条曲线都计入靠近、接触和换姿的过程。',11.4,MUTED)
    add(fig,.961,.948,'G1     /     12° 起坡     /     球径 1.44 m',11.7,TEXT,True,ha='right')
    panel(fig,.038,.396,.924,.455)
    for x,key,title,lo,hi,ticks in [(.096,'shoulder_sq_change_pct','肩部力矩平方积分',-72.,9.,[-60,-40,-20,0]),
                                   (.562,'positive_change_pct','全身机械正功',-5.,21.,[-5,0,5,10,15,20])]:
        add(fig,x-.018,.811,title+'相对纯掌的变化',13,bold=True)
        ax=fig.add_axes([x,.495,.365,.258])
        ax.set(xlim=(7.5,62.5),ylim=(lo,hi),xticks=[10,20,30,35,40,50,60],yticks=ticks)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:('%+.0f'%v+'%') if v else '0%'))
        ax.grid(axis='y',color=BORDER,lw=.75)
        ax.axhline(0,color='#7891a0',lw=1)
        ax.axvline(35,color='#4d6574',ls=(0,(3.5,3.5)),lw=1.0)
        ax.set_xlabel('触发后球心升高量（cm）',fontproperties=font(),labelpad=4)
        for name,color,m in zip(NAMES,COLORS,MARKERS):
            h=z[name]['heights']
            x0=np.array([int(k) for k in h])/10.
            y=np.array([r[key] for r in h.values()])
            ax.plot(x0,y,c=color,marker=m,markersize=5.6,mec='white',mew=.7,lw=2.)
        ax.tick_params(axis='both',labelsize=9.5)
    panel(fig,.038,.114,.924,.256)
    add(fig,.063,.333,'球心升高 35 cm',12.3,bold=True)
    for x,label in ((.353,'肩部累计负担'),(.57,'机械正功 · 纯掌 → 手胸'),(.754,'正功变化'),(.887,'耗时变化')):
        add(fig,x,.333,label,11.,MUTED,True,ha='center')
    for i,(name,label,c,m) in enumerate(zip(NAMES,LABELS,COLORS,MARKERS)):
        h=z[name]['heights']['350'];y=.277-i*.057
        a=h['hands'];b=h['hybrid']
        ax=fig.add_axes([.059,y-.011,.017,.024]);ax.set_axis_off()
        ax.plot(.5,.5,marker=m,ms=7,c=c)
        add(fig,.082,y,label,11.2,c,True)
        add(fig,.353,y,f"{h['shoulder_sq_change_pct']:+.1f}%",12,c,True,ha='center')
        add(fig,.57,y,f"{a['positive_J']:.0f} → {b['positive_J']:.0f} J",11.8,TEXT,ha='center')
        add(fig,.754,y,f"{h['positive_change_pct']:+.1f}%",11.8,TEXT,True,ha='center')
        add(fig,.887,y,f"{h['duration_change_pct']:+.1f}%",11.8,TEXT,ha='center')
    add(fig,.042,.069,'累计负担按双肩六轴力矩平方的时间积分计算。机械正功逐关节取正后相加。两项均不能直接换算成电耗或电机温升。',10.1,MUTED)
    add(fig,.042,.035,'每例为一对确定性仿真。35 cm 时三组球体重力势能均在各自配对内相同，机器人末态和耗时允许不同。上段交接例到终点仅再升约 40.6 cm。',9.75,MUTED)
    fig.savefig(path/(tag+'.png'),facecolor=fig.get_facecolor())
    plt.close(fig)

if __name__=='__main__':plot(*sys.argv[1:])
