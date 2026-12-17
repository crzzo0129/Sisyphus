"""Optional paired comparison chart from the released screen summaries."""
from pathlib import Path
import os,json,argparse
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from score_phase import report
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

BASE=Path(__file__).resolve().parent
INK='#17283B'
NOTE='#465970'
GRID='#DFE6ED'
PASS='#047761'
REVIEW='#B8660B'
EARLY='#C13948'
COLORS={'pass':PASS,'rejected':REVIEW,'early':EARLY}
MARKERS={'pass':'o','rejected':'^','early':'X'}
NAMES={'fixed':'Fixed tracker','static':'Static balance','phase':'Phase response','scalar':'Phase, one scalar'}

def status(r):
    if r['success']:return 'pass'
    return 'rejected' if r['duration_s']==69.5 else 'early'

def table(folder,group,mode):
    return json.loads((folder/('phase_'+group+'_'+mode+'.json')).read_text(encoding='utf8'))

def draw(folder,dest,zh=False):
    metrics={g:report(folder,g) for g in ('stress','test')}
    labels=({'fixed':'固定跟踪','static':'静力补偿','phase':'分阶段双参数','scalar':'分阶段单标量'}
            if zh else NAMES)
    def tr(en,cn):return cn if zh else en
    mpl.rcParams.update({'font.family':tr('DejaVu Sans','Microsoft YaHei'),'font.size':10.,'text.color':INK,'axes.labelcolor':NOTE,
               'axes.titlecolor':INK,'xtick.color':NOTE,'ytick.color':NOTE,'axes.spines.right':False,
               'axes.spines.top':False,'axes.edgecolor':GRID,'svg.fonttype':tr('none','path'),'svg.hashsalt':'sisyphus'})
    fig=plt.figure(figsize=(12.75,8.6))
    fig.text(.063,.938,tr('The uphill turn under combined disturbances','球重、坡度和横向初始偏差同时变化时，机器人能否完成带载转身？'),fontsize=21,fontweight='bold')
    fig.text(.063,.903,tr('Nominal sphere mass 30 kg, slope 12°. Each trial must gain at least 3.5 m with less than 20 mm of rollback.',
                            '基准球重 30 kg，坡度 12°。每条轨迹需向上推进至少 3.5 m，途中任意时刻从此前最高点回撤小于 20 mm。'),fontsize=11,color=NOTE)
    names={'pass':tr('Pass','通过筛查'),'rejected':tr('Completed but failed a check','走完但未通过筛查'),'early':tr('Tracking lost','中途失稳')}
    handles=[Line2D([],[],linestyle='',color=COLORS[key],marker=MARKERS[key],markersize=8,label=names[key]) for key in COLORS]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.958,.877),ncol=3,frameon=False,handletextpad=.36,columnspacing=1.35)
    fig.text(.063,.836,tr('A    Paired stress test','A    同工况压力测试'),fontsize=13,fontweight='bold')
    for col,mode in enumerate(('fixed','static','phase')):
        rows=table(folder,'stress',mode)
        ax=fig.add_axes([.088+.299*col,.519,.255,.237])
        ax.set_axisbelow(True)
        ax.grid(True,color=GRID,lw=.7)
        ax.axhline(0.,color=NOTE,lw=.7);ax.axvline(0.,color=NOTE,lw=.7)
        for key,color in COLORS.items():
            pts=np.asarray([r['offsets'] for r in rows if status(r)==key],float).reshape(-1,3)
            ax.scatter(pts[:,1],pts[:,0],s=45,c=color,marker=MARKERS[key],edgecolors='white',lw=.6,zorder=4)
        n=metrics['stress'][mode]['passed']
        ax.set_title(labels[mode],loc='left',fontsize=11.5,pad=10,fontweight='bold')
        ax.set_title(f'{n} / 32',loc='right',fontsize=11.5,pad=10,color=PASS,fontweight='bold')
        ax.set(xticks=[-.18,-.09,0.,.09,.18],yticks=[-.8,-.4,0.,.4,.8],xlim=(-.205,.205),ylim=(-.94,.94))
        ax.tick_params(length=0,pad=5,labelsize=9)
        ax.set_xlabel(tr('Slope change (degrees)','坡度变化 (°)'),labelpad=6)
        if col==0:ax.set_ylabel(tr('Mass change (kg)','球重变化 (kg)'),labelpad=5)
    fig.text(.063,.408,tr('The same 32 triples appear in all three panels. Initial transverse offsets up to 3.5 mm are omitted from the axes.',
                          '三张图使用相同的 32 组扰动。还同时改变了球的横向初始位置，偏移范围为 ±3.5 mm，图中未单独标出。'),fontsize=10,color=NOTE)
    fig.text(.063,.350,tr('B    Separate 24-case test','B    另取 24 组扰动进行独立测试'),fontsize=13,fontweight='bold')
    fig.text(.063,.315,tr('Each column represents one initial condition. Static and dynamic corrections use the same first 640 ms of joint angles.',
                          '每列对应同一工况。各补偿器读取前 640 ms 的关节角，原跟踪器仍使用完整仿真状态。'),color=NOTE)
    ax=fig.add_axes([.195,.158,.68,.127])
    modes=['fixed','static','scalar','phase']
    table_data=table(folder,'test','fixed')
    effective=np.array([r['offsets'][0]+4.7*r['offsets'][1] for r in table_data])
    order=np.argsort(effective)
    for row,mode in enumerate(modes):
        data=table(folder,'test',mode)
        ax.axhline(row,color=GRID,lw=.6,zorder=1)
        for key,color in COLORS.items():
            xx=[j for j,i in enumerate(order) if status(data[i])==key]
            ax.scatter(xx,[row]*len(xx),s=71,c=color,marker=MARKERS[key],edgecolors='white',lw=.6,zorder=3)
        ax.text(-1.,row,labels[mode],ha='right',va='center',fontsize=10.5)
        ax.text(24.,row,str(metrics['test'][mode]['passed'])+' / 24',ha='left',va='center',color=PASS,fontweight='bold')
    ax.set(xlim=(-.55,23.55),ylim=(3.6,-.6))
    ax.text(0,4.45,tr('Lower load','估算负载较低'),ha='left',color=NOTE,fontsize=9.5)
    ax.text(23,4.45,tr('Higher load','估算负载较高'),ha='right',color=NOTE,fontsize=9.5)
    ax.text(11.5,4.45,tr('Ordered by Δmass + 4.7 × Δslope','按球重变化 (kg) + 4.7 × 坡度变化 (°) 排序'),ha='center',color=NOTE,fontsize=9.5)
    ax.set_axis_off()
    fig.text(.063,.058,tr('Every 2 ms the simulation checks ground contact, support, joint limits and loaded shoulder surfaces. Ten self-distance pairs are sampled every 20 ms.',
                          '每 2 ms 检查球地接触、足底支撑、关节限位和受载肩部原始网格。每 20 ms 检查 10 对容易发生干涉的部件。'),color=NOTE,fontsize=9)
    fig.text(.063,.033,tr('Pass counts refer to these screens. Selected full-geometry replays are reported separately.',
                          '通过数限于上述筛查。另选的 3 条轨迹已逐步复放，并分别检查全部 1,582 对部件的间隙。'),color=NOTE,fontsize=9)
    dest.mkdir(exist_ok=True,parents=True)
    name='phase_comparison_zh' if zh else 'phase_comparison'
    fig.savefig(dest/(name+'.svg'),metadata={'Date':None})
    fig.savefig(dest/(name+'.png'),dpi=155)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',default='cases')
    p.add_argument('--zh',action='store_true',help='Chinese labels using Microsoft YaHei')
    a=p.parse_args()
    draw(BASE/a.folder,BASE/'outputs',a.zh)
