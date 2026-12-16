"""Paired condition maps. Preserve failed common approaches and dropouts.

Both figures use the exact predeclared status labels and the full grids,
including the additional 4.324 s schedule used in the original screening.
"""
from pressure_chart import *
from matplotlib.lines import Line2D
import argparse,csv

LEADS=sorted([*range(0,4561,380),4324])
CAPS=(25,22,19,16,13,10,7)
KINDS=('hands','hybrid')
INFO=('aware','unaware')
SCHED=('full','at_gate','prepared')
DONE={'pass':('#09755f','#d8f0e6','过'),'quality':('#9e590d','#f9e7bf','缺'),
      'fail':('#ad4041','#f8dedd','失'),'pre':('#5d6a73','#e2e8eb','未分叉'),
      'na':('#b0bac3','#f3f6f8','·')}

def source(f):
    return json.loads(f.read_text(encoding='utf8'))
def home(info,lead=False):
    return OUT/(('lead' if lead else 'caps')+('_unaware' if info=='unaware' else ''))
def read(s,cap,info,lead=None):
    root=home(info)
    if lead not in (0,4324,None):root=home(info,True)/('lead_%04d'%lead)
    filename=root/(s+'_c%02d.json'%cap)
    if not filename.is_file():return ('na','na')
    p=source(filename)
    def status(r):return 'pass' if r['strict'] else 'quality' if r['task'] else 'fail'
    return tuple(status(p['branches'][k]) if p['gate'] else 'pre' for k in KINDS)
def draw_box(fig,x,y,w,h,code,fs=10.):
    a,b,label=DONE[code]
    box=FancyBboxPatch((x-w*.5,y-h*.5),w,h,boxstyle='round,pad=0.,rounding_size=.0034',
        transform=fig.transFigure,fc=b,ec='none',lw=0)
    fig.add_artist(box)
    add(fig,x,y,label,fs,a,True,ha='center')
def legend(fig,y,pre=False):
    v=[('pass','满足全部标准'),('quality','已到达并停稳，接触或支撑有缺口'),('fail','有任务或约束失败')]
    places=[.065,.291,.696]
    if pre:
        places=[.059,.241,.572,.796];v.append(('pre','共同前段失败'))
    for x,(code,label) in zip(places,v):
        width=.040 if code!='pre' else .061
        draw_box(fig,x,y,width,.029,code,9.6)
        add(fig,x+width*.5+.007,y,label,10.2,MUTED)
def paired(fig,x,cy,w,h,codes):
    if codes==('pre','pre'):draw_box(fig,x,cy,w-.003,2*h-.002,'pre',9.0)
    else:
        for i,z in enumerate(codes):draw_box(fig,x,cy+(.5-i)*h,w-.003,h-.0022,z,9.65)
def heading(fig,preview,focus):
    if focus:
        title='肩部降额前，留多长时间给换姿？'
        subtitle='在同一状态决定继续手推或转为手胸分担。横轴为从决策到限幅生效的间隔，单位为秒。各列间距相同。'
    else:
        title='给肩关节设限，何时改用胸推有帮助？'
        subtitle='双肩六个转轴采用相同的单轴力矩上限。纵向比较不同生效时刻，横向比较两种规划方式。'
    add(fig,.038,.950,title,21.5,bold=True)
    add(fig,.038,.901,subtitle,11.,MUTED)
    add(fig,.96,.950,'12° → 15°    /    30 kg    /    2 ms',13.2,TEXT,True,ha='right')
    if preview:add(fig,.961,.901,'预览 · 部分试验未完成',10.4,RIGHT,True,ha='right')

def focused(preview):
    fig=plt.figure(figsize=(15.0,10.45),dpi=154,facecolor=BG)
    heading(fig,preview,True)
    for k,info in enumerate(INFO):
        top=.863-.337*k
        panel(fig,.037,top-.319,.926,.319)
        name='A    规划器同步更新上限' if info=='aware' else 'B    规划器保留原上限'
        note='生效后按新上限的 94% 规划，物理仿真同时施加硬限幅。' if info=='aware' else '始终按 23.5 N·m 规划，超过物理上限的力矩由仿真器截断。'
        add(fig,.056,top-.031,name,13,bold=True)
        add(fig,.94,top-.031,note,10.2,MUTED,ha='right')
        start=.178;dx=.77/len(LEADS)
        add(fig,.057,top-.067,'上限 (N·m)',9.6,MUTED)
        for i,ms in enumerate(LEADS):
            x=start+(i+.5)*dx
            title='4.324' if ms==4324 else '0' if not ms else f'{ms/1000:.2f}'
            add(fig,x,top-.067,title,10.2,RIGHT if ms==4324 else MUTED,ms==4324,ha='center')
        h=.0348
        for j,cap in enumerate((13,10,7)):
            cy=top-.116-j*.076
            add(fig,.083,cy,str(cap),12.1,TEXT,True,ha='center')
            for i,code in enumerate(('纯掌','手胸')):
                add(fig,.144,cy+(.5-i)*h,code,10.2,TEXT,i==1,ha='center')
            for i,ms in enumerate(LEADS):
                s='at_gate' if ms==0 else 'prepared'
                codes=read(s,cap,info,ms)
                if not preview:assert 'na' not in codes,(s,cap,info,ms)
                paired(fig,start+(i+.5)*dx,cy,dx,h,codes)
        line=start+10*dx
        fig.add_artist(Line2D((line,line),(top-.304,top-.053),transform=fig.transFigure,
                              color='#536777',lw=1.1,ls=(0,(3,3))))
    legend(fig,.158)
    add(fig,.04,.107,'决策时刻为 24.196 s。虚线标出原始手胸轨迹首次触球的位置，约在决策后 3.49 s。4.324 s 取自初次试验，其余每隔半个步态周期取样。',10.25,MUTED)
    add(fig,.04,.069,'同一格内的两组从相同状态出发。预留时间大于零时，在降额生效的瞬间，姿势与球位置已经可能不同。两组全程使用同一型号的胸垫、掌垫和足。',10.25,MUTED)
    add(fig,.04,.031,'上限为 7、10、13 N·m 的三行来自七档初试。每格对应单次确定性物理仿真，不能据此估算成功概率。',10.25,MUTED)
    fig.savefig(OUT/'caps'/('lead_map_preview.png' if preview else 'lead_map.png'),facecolor=BG)
    plt.close(fig)

def wide(preview):
    fig=plt.figure(figsize=(15.,8.5),dpi=155,facecolor=BG)
    heading(fig,preview,False)
    panel(fig,.037,.283,.926,.574)
    x0=[.222,.596];dx=.0498
    for i,info in enumerate(INFO):
        l=x0[i]
        title='A    规划器同步更新上限' if i==0 else 'B    规划器保留原上限'
        note='生效后按物理上限的 94% 规划' if i==0 else '始终按 23.5 N·m 规划'
        add(fig,l+.5*dx*7,.805,title,13.5,bold=True,ha='center')
        add(fig,l+.5*dx*7,.762,note,10.3,MUTED,ha='center')
        for j,cap in enumerate(CAPS):
            add(fig,l+(j+.5)*dx,.713,str(cap),11.2,TEXT,True,ha='center')
    add(fig,.056,.713,'单轴上限 (N·m)',10.5,MUTED)
    titles=('全程受限','决策时受限','提前换姿后受限')
    times=('0.000 s','24.196 s','28.520 s')
    h=.052
    for j,s in enumerate(SCHED):
        cy=.632-j*.131
        add(fig,.056,cy+.017,titles[j],11.15,TEXT,True)
        add(fig,.056,cy-.026,times[j],10.2,MUTED)
        for i,kind in enumerate(('纯掌','手胸')):
            add(fig,.191,cy+(.5-i)*h,kind,10.8,TEXT,i==1,ha='center')
        for i,info in enumerate(INFO):
            for k,cap in enumerate(CAPS):
                codes=read(s,cap,info)
                if not preview:assert 'na' not in codes
                paired(fig,x0[i]+(k+.5)*dx,cy,dx,h,codes)
    legend(fig,.223,True)
    add(fig,.04,.162,'“未分叉”表示两种动作共用的起步阶段已经失败，没有机会比较纯掌与手胸。末两行均从同一决策状态出发，最后一行给两组 4.324 s 后才降额。',10.3,MUTED)
    add(fig,.04,.118,'到达标准包括决策后前进至少 1.4 m、回滚不超过 2 cm、横偏不超过 10 cm，并通过速度、关节范围和意外碰撞检查。',10.3,MUTED)
    add(fig,.04,.074,'严格标准另要求每 2 ms 的手胸合力、双脚合力、球地法向力均不低于 10 N。模拟的关节降额不等于实机过热模型。',10.3,MUTED)
    fig.savefig(OUT/'caps'/('seven_caps_preview.png' if preview else 'seven_caps.png'),facecolor=BG)
    plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preview',action='store_true')
    ap.add_argument('--view',choices=('both','lead','wide'),default='both')
    opt=ap.parse_args()
    if opt.view in ('both','wide'):wide(opt.preview)
    if opt.view in ('both','lead'):focused(opt.preview)
