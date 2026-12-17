"""Two independently integrated uphill turns. No interpolation of poses."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from PIL import Image,ImageDraw
from .crestfilm import text,INK,WHITE,FAINT,GOLD,MINT,MIST
from .filming import Stage
from .dawn import Peak

CORAL=(250,150,125)
class Episode:
    def __init__(self,p):
        from brace.pivot.scene import Task
        def side(k):return json.loads(p.with_name(p.stem+'_'+k+'.json').read_text(encoding='utf8'))
        r=side('verified')
        z=np.load(p)
        assert not r['external']
        for s,h in r['sha256'].items():
            assert hashlib.sha256(z[s].tobytes()).hexdigest()==h
        assert max(r['replay_max_'+k+'_err'] for k in ('q','v','force'))<1.e-8
        self.end=int(r['steps'])
        self.observation=side('observation')
        self.task=Task(**json.loads(str(z['task'])))
        assert self.task.mass==30.25 and self.task.dt==.002 and self.task.slope==12.
        self.q,self.u=z['qpos'],z['ctrl']
        self.p=z['pressure'].sum(1)
        self.x=self.q[:,36]-self.q[0,36]
        self.level=self.q[:,2]
        self.center=gaussian_filter1d(.54*self.q[:,:3]+.46*self.q[:,36:39],55,axis=0,mode='nearest')
        self.center[:,2]=.66
        self.fail=r['failures']
        assert len(self.p)==self.end and self.q.shape==(self.end+1,43)
        self.pose=self.q[-1]

class Comparison(Peak):
    def __init__(self,base):
        from brace.pivot.scene import make_turn
        a,b=self.trials=[Episode(base/('extra_mass_'+key+'.npz')) for key in ('fixed','active')]
        assert a.task==b.task and a.fail==['tracking'] and not b.fail
        assert a.end==18820 and b.end==34750
        assert not a.observation['uses_estimate'] and b.observation['uses_estimate']
        assert b.observation['sample_count']==32
        assert np.array_equal(a.q[:321],b.q[:321]) and np.array_equal(a.u[:320],b.u[:320])
        self.mhat=30.+b.observation['estimated'][0]
        assert np.flatnonzero(a.p<1.e-6)[0]==18533 and min(b.p)>23.
        self.fps,self.w,self.h=50,1920,1080
        # Physical time is displayed separately from video time. Cuts are
        # shared by the two panels. Every displayed pose is a physical sample.
        self.q=np.concatenate([np.arange(0,1430,10),np.arange(13300,18000,10),
                   np.arange(18000,18820,2),np.arange(18820,21100,10),
                   np.arange(23980,26500,10),np.arange(32990,34750,10)])
        m,_,_=make_turn(a.task,False)
        self.st=Stage(m,12.,934,565,4,3072,dusk=False)
        self.top=int(np.ceil(max(E.p[18000:18820].max() for E in self.trials)/100.)*100.)
        self.graph=Image.new('RGB',(1828,105),INK)
        draw=ImageDraw.Draw(self.graph)
        self.win=range(18000,18820)
        for u in range(18000,18820,100):
            x=self.px(u)
            draw.line((x,0,x,104),MIST,2)
        for y in [1,51,103]:draw.line((0,y,1827,y),MIST,1)
        for E,col in zip(self.trials,[CORAL,MINT]):
            draw.line([(self.px(i),self.py(E.p[i])) for i in self.win],col,2)
    def px(self,i):return round((i-18000)*1826/819)
    def py(self,v):return 103-round(101*min(1.,v/self.top))
    def frame(self,k):
        i=self.q[k];t=i*.002
        slow=18000<=i<18820
        im=Image.new('RGB',(self.w,self.h),INK);d=ImageDraw.Draw(im)
        title=('先读 32 帧关节角，起步指令相同' if t<.64 else '测量完成，右侧启用负载补偿' if t<2.86
            else '从左掌交给胸部，两边都还稳' if t<35.5 else '胸部卸力，右肩开始接球' if t<37.066
            else '左侧短暂丢球，右侧仍在承重' if t<37.64 else '左侧失稳，右侧把球交给上背' if t<42.2
            else '负载补偿保住这次转身' if t<65.98 else '上背保持承重，停稳')
        text(d,25,45,'多 250 克，会怎样？',36,WHITE,True)
        text(d,427,45,title,30,FAINT,True)
        text(d,1895,45,'12°    /    30.25 kg    /    Ø 1.44 m    /    '+('0.2×' if slow else '1×'),27,GOLD,True,'rm')
        for j,E in enumerate(self.trials):
            x=18+950*j;col=[CORAL,MINT][j]
            stop=i>=E.end
            r=min(i,E.end);q=E.q[r]
            cam=(E.center[r],4.36,-15.,10.,30.)
            im.paste(self.st.draw(q,cam),(x,92))
            d.rectangle((x,92,x+933,97),fill=col)
            d.rectangle((x+18,110,x+267,164),fill=INK)
            text(d,x+38,136,['固定负载参数','起步估计负载'][j],28,col,True)
            d.rectangle((x+735,110,x+913,164),fill=INK)
            text(d,x+897,136,f'{r*.002:.3f} s',28,WHITE,True,'rm')
            if stop:
                d.rectangle((x+16,582,x+917,637),fill=INK)
                text(d,x+37,608,'37.640 秒跟踪失败，左图停在最后一个物理状态',27,CORAL,True)
            force='—' if stop else f'{E.p[r]:.1f} N'
            text(d,x+15,700,'人球法向力',26,FAINT,True)
            text(d,x+309,700,force,32,col,True,'rm')
            text(d,x+375,700,'净推进',26,FAINT,True)
            text(d,x+600,700,f'{E.x[r]:.3f} m',30,WHITE,True,'rm')
            text(d,x+651,700,'骨盆高',26,FAINT,True)
            text(d,x+913,700,f'{E.level[r]:.3f} m',30,WHITE,True,'rm')
        d.line((24,748,1894,748),MIST,2)
        if 36.<=t<42.2:
            text(d,48,790,'机器人对球的法向力     /     36.000 至 37.638 秒',27,WHITE,True)
            text(d,1874,790,f'纵轴 0 至 {self.top} N    ·    2 ms 采样',25,FAINT,True,'rm')
            im.paste(self.graph,(46,825))
            if slow:
                x=46+self.px(i)
                d.line((x,824,x,932),WHITE,2)
                for E,col in zip(self.trials,[CORAL,MINT]):
                    y=825+self.py(E.p[i])
                    d.ellipse((x-6,y-6,x+6,y+6),fill=col,outline=WHITE,width=2)
            for j in range(5):
                text(d,46+j*445,957,f'{36.+.4*j:.1f} s',21,FAINT,True,'lm' if j<4 else 'rm')
        else:
            phrase='30.000 kg' if i<320 else f'{self.mhat:.4f} kg'
            for j,(hdr,body,col) in enumerate([('左侧固定参数','30.000 kg',CORAL),('右侧控制器采用的质量',phrase,MINT),('两次仿真使用的实际质量','30.250 kg',WHITE)]):
                x=49+624*j
                text(d,x,812,hdr,27,FAINT,True)
                text(d,x,896,body,54,col,True)
            if t>42.2:text(d,49,966,'单个配对案例。这个控制器在邻近载荷下仍可能失败。',24,FAINT)
        text(d,48,1027,'同一初始状态、坡面与 50 Hz 全身反馈　   /　 仅右侧使用启动补偿　   /　 按仿真时刻对齐的片段',26,FAINT)
        return im

def main():
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    movie=Comparison(a.base)
    print(len(movie.q),movie.top)
    if a.out.suffix=='.jpg':
        sheet=Image.new('RGB',(1600,900))
        for j,n in enumerate([530,14500,18762,25400]):
            sheet.paste(movie.frame(np.argmin(abs(movie.q-n))).resize((800,450)),(j%2*800,j//2*450))
        sheet.save(a.out)
    else:movie.export(a.out)
if __name__=='__main__':main()
