"""Paired completion stages and matched-height mechanical work."""
import argparse
from pressure_chart import *
from matplotlib.lines import Line2D

ROOT=OUT/'fair'
KEN=('#f8e8e4','#faebcf','#ddebfa','#d6f0e5')
INK=('#9d3e2e','#976318','#155984','#006951')
LABEL=('未达 35','到 35','到 50','到 50 并停稳')
MODES=('hands','hybrid')
PRE=4324
def tag(row):
    return 3 if row['passed_500'] else 2 if row['clean_500'] else 1 if row['clean_350'] else 0
def box(fig,x,y,w,h,value,fs=10.):
    stroke=KEN[value]
    fig.add_artist(FancyBboxPatch((x-w*.5,y-h*.5),w,h,
        boxstyle='round,pad=0,rounding_size=.004',transform=fig.transFigure,fc=stroke,ec='none'))
    add(fig,x,y,LABEL[value],fs,INK[value],True,ha='center')
def textblock(fig,y,values):
    for x,w,v in values:
        add(fig,x,y,v,10.2,MUTED,ha='center',bold=w)
def plot(partial=False):
    j=json.loads((ROOT/('fair_partial.json' if partial else 'fair_summary.json')).read_text(encoding='utf8'))
    if not partial:assert j['all_replayed']
    transfer=None
    if not partial:
        transfer=json.loads((ROOT/'carryover.json').read_text(encoding='utf8'))
        assert transfer['shared_state']==j['branch_state']
    rows=[r for r in j['rows'] if r['lead_ms']==PRE]
    # True matched menus only. A duplicated 25 Nm control is not counted twice.
    pool={}
    for cap in sorted(set(z['cap_Nm'] for z in rows)):
        options=[r for r in rows if r['cap_Nm']==cap]
        both=set.intersection(*[{r['policy'] for r in options if r['mode']==mode} for mode in MODES])
        if not both:continue
        pool[cap]={mode:[r for r in options if r['mode']==mode and r['policy'] in both] for mode in MODES}
    caps=sorted(pool)
    if partial and (len(caps)<2 or not any(r['passed_500'] for group in pool.values() for bucket in group.values() for r in bucket)):
        print('Skipping multi-limit plot for limited subset',flush=True)
        return
    assert 2<=len(caps)<=10
    fig=plt.figure(figsize=(15.0,10.7),dpi=150,facecolor=BG)
    add(fig,.036,.951,'两组都提前知道肩部限值，换用胸推能改善什么？',20.6,TEXT,True)
    add(fig,.962,.951,'G1   /   12° → 15°   /   30 kg',12.6,TEXT,True,ha='right')
    add(fig,.037,.906,'两组在相同状态得知新限值，4.324 s 后生效。上表只统计各档直接试验，下表另计满足真实限幅且逐条复播通过的跨档策略。' if transfer else '两组在相同状态得知新限值，4.324 s 后生效。只列出已运行的直接试验。',11.1,MUTED)
    if partial:add(fig,.959,.907,'中途数据',10.,RIGHT,True,ha='right')
    panel(fig,.036,.601,.928,.266)
    add(fig,.055,.833,'01   球心净升高和停止后的保持',13.2,TEXT,True)
    add(fig,.944,.833,'35 和 50 为相对决策时刻的垂直升高，单位 cm。停稳需要最后 3 s 通过全部检查。',10.,MUTED,ha='right')
    for y,label in ((.797,'单轴上限 N·m'),(.766,'每组候选数'),(.730,'纯掌'),(.691,'手胸'),(.653,'零截断达标数')):
        add(fig,.057,y,label,10.6,TEXT if y<.75 else MUTED,y<.75)
    dx=.768/len(caps)
    for i,cap in enumerate(caps):
        x=.18+(i+.5)*dx
        add(fig,x,.797,str(cap),12.,TEXT,True,ha='center')
        add(fig,x,.766,str(len(pool[cap]['hands'])),10.55,MUTED,ha='center')
        for k,mode in enumerate(MODES):
            score=max(tag(r) for r in pool[cap][mode])
            box(fig,x,.730-.039*k,dx-.005,.034,score,10.1 if len(caps)<=8 else 9.1)
        zero=[sum(bool(r['passed_500'] and r['no_hard_clip']) for r in pool[cap][mode]) for mode in MODES]
        add(fig,x,.653,f'{zero[0]} / {zero[1]}',10.35,TEXT,True,ha='center')
    add(fig,.055,.619,'零截断达标数按纯掌 / 手胸排序。它要求到 50 cm 并停稳，同时从收到预告到停车结束全程没有肩轴触发软件或物理截断。',10.0,MUTED)
    panel(fig,.036,.149,.928,.425)
    add(fig,.055,.541,'02   严格达标后，比较升高 50 cm 的全身机械正功',13.1,TEXT,True)
    add(fig,.944,.541,'每组选择自身正功最低的达标轨迹。星号表示从其他档位移入并验证。' if transfer else '直接试验正功最低的达标轨迹。空白横线表示没有达标候选。',10.,MUTED,ha='right')
    add(fig,.056,.496,'肩上限',10.,MUTED)
    for x,label in ((.305,'机械正功 J'),(.555,'用时 s'),(.676,'肩力矩平方积分'),(.801,'截断帧 (%)'),(.907,'正功变化')):
        add(fig,x,.496,label,10.,MUTED,ha='center')
    for x,name,c in ((.208,'纯掌',LEFT),(.305,'手胸',GREEN)):
        fig.add_artist(Line2D((x-.018,x-.006),(.457,.457),lw=5,c=c,transform=fig.transFigure,solid_capstyle='butt'))
        add(fig,x,.457,name,10.1,c,True)
    for x,label in ((.555,'纯掌 / 手胸'),(.676,'(N·m)²·s'),(.801,'降额后'),(.907,'手胸相对纯掌')):
        add(fig,x,.457,label,9.35,MUTED,ha='center')
    selected={}
    for cap in caps:
        for mode in MODES:
            choices=[r for r in pool[cap][mode] if r['passed_500']]
            selected[cap,mode]=min(choices,key=lambda y:(y['all_positive_J_500'],y['trial'])) if choices else None
    if transfer:
        for entry in transfer['ledger']:
            if entry['panel']!='full' or entry['objective']!='all_positive_J_500':continue
            for mode in MODES:
                trial=entry[mode+'_trial'];cap=entry['physical_Nm']
                if not trial:continue
                cand=next(r for r in rows if r['mode']==mode and r['trial']==trial)
                assert cand['passed_500']
                if cand['cap_Nm']!=cap:
                    assert transfer['transfers'][trial+'_'+mode+'_at_'+str(cap)]['max_error']<1.e-7
                selected[cap,mode]=cand
    peak=max(r['all_positive_J_500'] for r in selected.values() if r)
    dy=.271/len(caps)
    for i,cap in enumerate(caps):
        yc=.437-(i+.5)*dy
        add(fig,.08,yc,str(cap),11.,TEXT,True,ha='center')
        if i:
            fig.add_artist(Line2D((.054,.946),(yc+.5*dy,)*2,lw=.52,c='#e5ebee',transform=fig.transFigure))
        a,b=[selected[cap,v] for v in MODES]
        for k,(r,c) in enumerate(((a,LEFT),(b,GREEN))):
            y=yc+(1.-2.*k)*.216*dy
            if r:
                width=.305*r['all_positive_J_500']/peak
                fig.add_artist(Rectangle((.128,y-.117*dy),width,.234*dy,transform=fig.transFigure,fc=c,ec='none'))
                add(fig,.135+width,y,f"{r['all_positive_J_500']:.0f}"+("*" if r['cap_Nm']!=cap else ""),9.7,c,True)
            else:add(fig,.139,y,'—',9.2,MUTED)
        def pair(field,fmt):
            return ' / '.join(format(z[field],fmt) if z else '—' for z in (a,b))
        for xpos,field,fmt in ((.555,'seconds_500','.2f'),(.676,'shoulder_norm_sq_Nm2s_500','.0f'),(.801,'any_post_pct','.1f')):
            add(fig,xpos,yc,pair(field,fmt),10.0,TEXT,False,ha='center')
        if a and b:
            ratio=100.*(b['all_positive_J_500']/a['all_positive_J_500']-1.)
            add(fig,.908,yc,f'{ratio:+.1f}%',10.65,GREEN if ratio<0 else RIGHT,True,ha='center')
        else:add(fig,.908,yc,'—',10.,MUTED,ha='center')
    add(fig,.037,.107,'肩负担为两肩六轴驱动力矩平方和的时间积分。截断占比是降额后至少一个肩轴的命令被预设软件限值或真实物理限值截断的帧数百分比。',10.25,MUTED)
    add(fig,.037,.068,'比较从同一决策时刻到首次升高 50 cm 的正功，包含交接动作。时间、姿态与停止位置不要求相同。该指标不能直接换算成电耗或电机温度。',10.25,MUTED)
    add(fig,.037,.029,'各列的候选数不同，均为确定性探索。达标只说明在已测候选中存在可行控制。未达标不能证明该姿态在物理上不可行。',10.25,MUTED)
    fig.savefig(ROOT/('frontier_preview.png' if partial else 'frontier.png'),facecolor=BG)
    plt.close(fig)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true')
    plot(ap.parse_args().partial)
