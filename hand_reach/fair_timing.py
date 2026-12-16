"""Equal warning for both roles, with the timing and strategy spelled out."""
from fair_plot import *
from matplotlib.lines import Line2D
DELAY=(0,3420,3800,4180,4324,4560)
PLANS=((6,'lean','前倾并提前收紧规划'),(6,'clip','允许硬截断'),(6,'gentle_hi','立刻软限幅和稳停'),(6,'late_hold','末段软限幅和稳停'),
       (7,'standard','降额时更新规划'),(7,'lean','前倾并提前收紧规划'),
       (7,'clip','允许硬截断'),(7,'gentle_hi','立刻软限幅和稳停'),(7,'late_hold','末段软限幅和稳停'))
def graph():
    rec=json.loads((ROOT/'fair_summary.json').read_text(encoding='utf8'))
    assert rec['all_replayed']
    by={(r['cap_Nm'],r['policy'],r['lead_ms'],r['mode']):r for r in rec['rows']}
    plans=[]
    for cap in (6,7):
        plans.extend(x for x in PLANS if x[0]==cap)
        stops=sorted({r['policy'] for r in rec['rows'] if r['cap_Nm']==cap and r['policy'].startswith('settle_')})
        plans.extend((cap,p,'调整规划和停车') for p in stops)
    dy=.54/len(plans)
    fig=plt.figure(figsize=(15.35,14.40),facecolor=BG,dpi=150)
    add(fig,.036,.949,'同样知道肩部限幅，提前多久开始准备？',20.,TEXT,True)
    add(fig,.964,.949,'12° → 15°   /   30 kg   /   肩部六轴同时降额',11.9,TEXT,True,ha='right')
    add(fig,.037,.904,'决策状态固定在 24.196 s。列表示从得到预告到真实降额之间的时间。原肩上限为 25 N·m，限幅时刻和新上限同时告知两组。',11.2,MUTED)
    panel(fig,.036,.204,.928,.655)
    add(fig,.054,.821,'首达高度和末段 3 s 结果',12.5,TEXT,True)
    add(fig,.944,.821,'浅灰短线为未测组合。0 s 表示当场降额。',10.4,MUTED,ha='right')
    xx=np.linspace(.343,.893,len(DELAY))
    for x,ms in zip(xx,DELAY):
        add(fig,x,.774,'0 s' if not ms else f'{ms*.001:.3f} s',11.,TEXT,True,ha='center')
    add(fig,.054,.774,'肩上限 / 控制策略',10.2,MUTED)
    for i,(cap,policy,label) in enumerate(plans):
        center=.754-(i+.5)*dy
        if i:fig.add_artist(Line2D((.055,.945),(center+.5*dy,)*2,lw=.90 if cap!=plans[i-1][0] else .52,c='#c2d3de' if cap!=plans[i-1][0] else '#e5ebee',transform=fig.transFigure))
        add(fig,.054,center+.010,f'{cap} N·m   {policy}',9.65 if policy.startswith('settle_') else 10.4,TEXT,True)
        add(fig,.054,center-.010,label,9.7,MUTED)
        for mode,d,name,c in (('hands',.0118,'纯掌',LEFT),('hybrid',-.0118,'手胸',GREEN)):
            y=center+d
            add(fig,.238,y,name,10.3,c,True,ha='center')
            for x,ms in zip(xx,DELAY):
                row=by.get((cap,policy,ms,mode))
                if row:box(fig,x,y,.104,.021,tag(row),9.7)
                else:add(fig,x,y,'—',11.,'#afbdc6',ha='center')
    add(fig,.037,.162,'35、50 表示球心相对决策时的垂直升高量，单位 cm。首达前逐帧检查上身接触、足支撑、球地支撑、横漂、回滚和关节限位。',10.4,MUTED)
    add(fig,.037,.117,'“到 50 并停稳”还要求全程符合约束，停车后连续 3 s 不低于目标高度，并通过纵横速度与位移范围检查。失败轨迹均保留。',10.4,MUTED)
    add(fig,.037,.072,'两组同时获得预告。各控制器可以选择是否改变当前动作。变化预告时间也会改变限幅发生时的步态相位，本图无法单独估计纯粹的预告效应。',10.4,MUTED)
    add(fig,.037,.027,'同一初态、实际接触与驱动限幅。每格为一条确定性仿真轨迹，没有估计随机成功率。',10.4,MUTED)
    fig.savefig(ROOT/'timing.png',facecolor=BG)
    plt.close(fig)
if __name__=='__main__':graph()
