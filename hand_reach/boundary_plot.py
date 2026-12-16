"""Draw the fixed-policy sensitivity panel from verified summary rows."""
from pressure_chart import OUT,LEFT,RIGHT,BG,TEXT,MUTED,GREEN,add,panel,plt,FancyBboxPatch
from matplotlib.lines import Line2D
import numpy as np
import json
FOLDER=OUT/'boundary'
MODE=('hands','hybrid')
COND=('base','early','late','foot_m5','foot_p5','palm_m5','palm_p5')
TEXT_ROWS=('名义条件','预告缩短到 4.180 s','预告延长到 4.560 s',
           '足地摩擦降低 5%','足地摩擦提高 5%','掌球摩擦降低 5%','掌球摩擦提高 5%')
GOOD=('#d8f1e5','#006747','无截断')
CLIP=('#f9e7c8','#764a06','有截断')
FAIL=('#fce3de','#993d35','未达标')
def separator(fig,level):
    fig.add_artist(Line2D([.052,.948],[level,level],lw=.60,color='#d7e1e6',transform=fig.transFigure))
def chip(fig,x,y,status):
    bg,fg,s=status
    fig.add_artist(FancyBboxPatch((x-.0318,y-.015),.0636,.0300,
      boxstyle='round,pad=0,rounding_size=.004',transform=fig.transFigure,fc=bg,ec='none'))
    add(fig,x,y,s,10.,fg,True,ha='center')
def main():
    data=json.loads((FOLDER/'sensitivity.json').read_text(encoding='utf8'))
    setup=data['plan'];cfg=setup['grid'];caps=cfg['caps']
    assert len(caps)==5 and len(cfg['order'])==10
    primary={(z['cap_Nm'],z['mode']):z for z in setup['nominal']}
    rows={(z['condition'],z['cap_Nm'],z['mode']):z for z in data['rows']}
    assert len(rows)==70 and len(primary)==10 and all(r['audit_error']<1.e-7 for r in rows.values())
    colors=(LEFT,GREEN)
    fig=plt.figure(figsize=(15.6,12.25),facecolor=BG,dpi=145)
    add(fig,.037,.951,'肩力矩降额后，哪些结果经得起时刻或摩擦变化？',20.3,TEXT,True)
    add(fig,.962,.951,'12° → 15°   /   30 kg   /   G1',12.5,TEXT,True,ha='right')
    add(fig,.038,.906,'先用同一组 10 个候选选择每档的纯掌和手胸控制，再固定控制参数。各分支从同一个 24.196 s 状态接续，持续 23.604 s 或遇失稳提前终止。',11.1,MUTED)
    panel(fig,.036,.602,.928,.269)
    add(fig,.054,.837,'01   名义预告 4.324 s，两种姿态可做什么',13.2,TEXT,True)
    add(fig,.945,.837,'通过者优先选择肩轴零截断方案，再比较升高 50 cm 的正功。',10.55,MUTED,ha='right')
    xs=np.linspace(.31,.875,5)
    for x,cap in zip(xs,caps):
        add(fig,x,.794,str(cap)+' N·m',11.3,TEXT,True,ha='center')
        p=[primary[cap,m] for m in MODE]
        def duo(k,fmt):return ' / '.join(fmt.format(r[k]) for r in p)
        for y,k,fmt in ((.761,'strict','{}'),(.729,'no_clip','{}'),(.695,'J','{:.0f}')):
            add(fig,x,y,duo(k,fmt),11.2,TEXT,True,ha='center')
        for i,r in enumerate(p):
            add(fig,x,.656-.030*i,r['frozen'],10.3 if len(r['frozen'])<=14 else 9.1,colors[i],True,ha='center')
    for y,label,c in ((.794,'肩轴上限',TEXT),(.761,'严格完成个数',MUTED),(.729,'其中零截断个数',MUTED),
                      (.695,'选定方案正功 J',MUTED),(.656,'纯掌控制',LEFT),(.626,'手胸控制',GREEN)):
        add(fig,.055,y,label,10.7,c,True)
    add(fig,.215,.794,'纯掌 / 手胸',9.4,MUTED,ha='center')
    separator(fig,.676)
    panel(fig,.036,.168,.928,.410)
    add(fig,.054,.546,'02   保持同一控制，单独改变一个条件',13.2,TEXT,True)
    add(fig,.945,.546,'“有截断”和“无截断”均要求严格达标。“未达标”包括到达后失稳或停车不合格。',10.5,MUTED,ha='right')
    for x,cap in zip(xs,caps):
        add(fig,x,.505,str(cap)+' N·m',11.3,TEXT,True,ha='center')
        for i,label in enumerate(('纯掌','手胸')):
            add(fig,x+(.5*i-.25)*.136,.476,label,10.3,colors[i],True,ha='center')
    for n,(k,name) in enumerate(zip(COND,TEXT_ROWS)):
        yy=.440-.041*n
        if n in (1,3,5):separator(fig,yy+.0205)
        add(fig,.055,yy,name,10.55,TEXT if not n else MUTED,not n)
        for x,cap in zip(xs,caps):
            for i,m in enumerate(MODE):
                r=rows[k,cap,m]
                assert r['template']==primary[cap,m]['frozen']
                state=FAIL if not r['strict'] else GOOD if r['no_clip_pass'] else CLIP
                chip(fig,x+(.5*i-.25)*.136,yy,state)
    add(fig,.037,.129,'严格达标要求球心净升高 50 cm，末段连续 3 s 稳停，全程支撑、接触、限位、回滚与侧漂达标。截断包含预告期间与生效后的软件和物理截断。',10.45,MUTED)
    add(fig,.037,.088,'两种姿态都提前知道肩部新上限与生效时刻。摩擦改变发生在决策点，控制器的内部模型仍按原值计算。足地摩擦原值 0.85，掌球摩擦原值 0.28。',10.45,MUTED)
    add(fig,.037,.047,'这里的每格只检验一条固定初态的确定性轨迹。预告时长和限幅发生时的落脚相位一起改变，失败无法排除其它控制器仍可完成任务。',10.45,MUTED)
    fig.savefig(FOLDER/'boundary.png',facecolor=BG)
    plt.close(fig)
if __name__=='__main__':main()
