"""Make a comparison figure from the measured gravity-projection report."""
from pathlib import Path
import os,argparse,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT=Path(__file__).resolve().parent/'outputs'

def draw(tag,font):
    p=OUT/(tag+'.png')
    if p.exists():raise FileExistsError(p)
    data=json.loads((OUT/(tag+'.json')).read_text(encoding='utf8'))
    rows=[data['runs'][case]['windows']['grade'] for case in ('control','relay')]
    assert all(r['frames']==2660 for r in rows)
    mean=lambda r,key:r[key]['mean']
    tip=[mean(r,'ahead_of_leading_sole_mm') for r in rows]
    lead=[mean(r,'ahead_of_vertical_center_mm') for r in rows]
    contact=[x-y for x,y in zip(tip,lead)]
    torso=[mean(r,'body_pitch_deg') for r in rows]
    colors=['#27638D','#05756C'];ink='#172C3A';faint='#576B79';light='#E7ECEF'
    orange='#B95327';white='#FFFFFF'
    def fp(sz):return FontProperties(fname=str(font),size=sz)
    fig=plt.figure(figsize=(13.4,8.6),facecolor=white)
    def note(x,y,msg,size=12,c=ink,ha='left'):
        fig.text(x,y,msg,ha=ha,va='center',fontproperties=fp(size),color=c)
    note(.050,.941,'换成胸推后，质心和足底受力中心都在变',23)
    note(.052,.888,'同一台 G1 推动 30 kg 球，球下坡度 17°  ·  取 7 个完整步态周期，共 2,660 个物理帧',12,faint)
    note(.052,.810,'与承重脚最前缘的水平距离',15)
    note(.946,.810,'向前为正，单位 mm',10,faint,'right')
    box=fig.add_axes([.204,.532,.732,.235])
    box.set_xlim(-181.,89.);box.set_ylim(-.54,1.63)
    box.set_xticks([-160,-120,-80,-40,0,40,80]);box.set_yticks([])
    box.tick_params(axis='x',length=0,labelcolor=faint,labelsize=10,pad=7)
    for s in box.spines.values():s.set_visible(False)
    for k in [-160,-120,-80,-40,0,40,80]:
        box.axvline(k,color=light if k else '#738996',lw=1 if k else 1.3,ls='-' if k else '--',zorder=0)
    def text(ax,x,y,txt,size=10,c=ink,ha='center'):
        ax.text(x,y,txt,ha=ha,va='center',color=c,fontproperties=fp(size))
    text(box,0,1.51,'脚底前缘',10,faint)
    for i,r in enumerate(rows):
        h=1-i
        col=colors[i];v=tip[i];u=contact[i]
        label=['双掌交替','胸掌接力'][i]
        text(box,-234,h+.10,label,13,col,'left')
        text(box,-234,h-.16,'躯干前倾 %.1f°'%torso[i],10,faint,'left')
        box.plot([u,v],[h,h],color=col,lw=2.,zorder=1)
        box.scatter([u],[h],marker='s',s=89,color=col,edgecolors=white,lw=1,zorder=2)
        box.scatter([v],[h],s=104,color=white,edgecolors=col,lw=2,zorder=3)
        text(box,u,h+.23,'受力中心 %.1f'%u,11,col)
        text(box,v,h+.23,'质心投影 +%.1f'%v,11,col)
        text(box,(u+v)*.5,h-.24,'水平力臂 %.1f mm'%lead[i],10,col)
    note(.052,.442,'胸掌接力时，质心投影相对脚前缘多向前 %.1f mm，受力中心相对脚前缘后移 %.1f mm。'%(tip[1]-tip[0],contact[0]-contact[1]),12)
    note(.052,.367,'绕足底受力中心的平均俯仰力矩',15)
    note(.946,.367,'向前翻为正，单位 N·m',10,faint,'right')
    b=fig.add_axes([.204,.164,.732,.167])
    b.set_xlim(-78.,78.);b.set_ylim(-.48,1.6)
    b.set_xticks([-60,-40,-20,0,20,40,60]);b.set_yticks([])
    b.tick_params(axis='x',length=0,labelcolor=faint,labelsize=10,pad=6)
    for sp in b.spines.values():sp.set_visible(False)
    for j in [-60,-40,-20,0,20,40,60]:b.axvline(j,color=light if j else '#738996',lw=1.,zorder=0)
    for i,r in enumerate(rows):
        h=1-i
        ball=mean(r,'ball_reaction_Nm');weight=mean(r,'weight_moment_Nm')
        text(b,-108,h,['双掌交替','胸掌接力'][i],12,colors[i],'left')
        b.barh(h,ball,height=.52,color=colors[i],zorder=1)
        b.barh(h,weight,height=.52,color=orange,zorder=1)
        text(b,ball*.5,h,'球的反作用力矩 %.2f'%ball,11,white)
        text(b,weight*.5,h,'重力矩 +%.2f'%weight,11,white)
    note(.052,.083,'足底受力中心取接触点竖直分力加权均值。脚前缘取法向承力超过 5 N 的脚底碰撞盒最前端。',10,faint)
    note(.052,.050,'力矩图另有足地剩余力矩和动态项，详见正文。所有距离沿世界水平轴测量。',10,faint)
    fig.savefig(p,dpi=155,facecolor=white)
    plt.close(fig);print(p.name)

if __name__=='__main__':
    opt=argparse.ArgumentParser()
    opt.add_argument('tag')
    opt.add_argument('--font',type=Path,default=Path(os.environ.get('WINDIR',''))/'Fonts'/'msyh.ttc')
    a=opt.parse_args();draw(a.tag,a.font)
