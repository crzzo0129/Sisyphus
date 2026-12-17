"""Two full-physics trials, one clock, one camera and one contact model."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import mujoco as mj
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from .crestfilm import INK,MINT,GOLD,WHITE,MIST,FAINT,text,encode
from .filming import Stage

class Twin:
    scale=1.
    fps=50
    def __init__(self,p,h,start=12.,stop=32.,rate=1,report=None):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gait_seed'/'crest'))
        from summit import Summit,Hill
        assert rate in [1,2,5]
        self.rate=rate
        a,b=[np.load(x) for x in [p,h]]
        for z in a,b:
            meta=json.loads(str(z['meta']))
            assert meta['scene']['dt']==.002
            assert hashlib.sha256(z['qpos'].tobytes()).hexdigest()==meta['qhash']
        metrics=json.loads(report.read_text(encoding='utf8')) if report else None
        self.identical=float(metrics.get('before_s',15.48)) if metrics else 15.48
        same=round(self.identical*500)
        assert 0<same<=len(a['t'])
        self.window=tuple(metrics['control'][k] for k in ('start_s','stop_exclusive_s')) if metrics else (19.78,25.10)
        self.hit=np.flatnonzero(b['chest_N']>=10.)
        self.first,self.last=b['t'][self.hit[[0,-1]]]
        for key in ('qpos','qvel','ctrl','tau','pad_N','chest_N'):
            np.testing.assert_array_equal(a[key][:same],b[key][:same])
        xmls=[x.with_name(x.stem+'_scene.xml') for x in (p,h)]
        assert xmls[0].read_bytes()==xmls[1].read_bytes()
        assert a['chest_N'].max()==0
        assert np.array_equal(a['t'],b['t'])
        assert .76<=start<stop<=len(a['t'])*.002
        self.k=np.arange(round(start*500),round(stop*500),10//rate)
        self.t=a['t'][self.k]
        hill=Summit(Hill(**meta['hill']))
        m=mj.MjModel.from_xml_path(str(xmls[0]))
        self.up=-m.opt.gravity/9.81
        self.v=Stage(m,hill.g.initial_deg,934,634,4,3072,profile=hill,dusk=True)
        self.q=np.array([z['qpos'][self.k] for z in (a,b)])
        self.force=np.array([np.stack([z['pad_N'].sum((1,2)),z['chest_N']],axis=1)[self.k] for z in (a,b)])
        q=self.q.mean(0)
        self.focus=gaussian_filter1d(.48*q[:,:3]+.52*q[:,36:39],self.fps*.32*rate,axis=0,mode='nearest')+.025*self.up
        self.lean=np.zeros((2,len(self.t)))
        d=mj.MjData(m)
        for j in (0,1):
            for k,pos in enumerate(self.q[j]):
                d.qpos[:]=pos
                mj.mj_fwdPosition(m,d)
                u=d.body('torso_link').xmat.reshape(3,3)[:,2]
                self.lean[j,k]=np.rad2deg(np.arctan2(u@hill.tangent,u@self.up))
        # The plotted peak is across all 500 Hz samples in the PRECEDING
        # gait period, not just the currently visible frame.
        self.peaks=np.zeros((2,len(self.t),2))
        left,right=[round(t*500) for t in self.window]
        for j,z in enumerate([a,b]):
            for i,idx in enumerate(([15,16,17,22,23,24],list(range(12)))):
                arr=np.max(abs(z['tau'][:,idx]),axis=1)
                self.peaks[j,:,i]=np.lib.stride_tricks.sliding_window_view(arr,380)[self.k-379].max(1)
                peak=arr[left:right].max()
                if metrics:
                    row=metrics[('control','relay')[j]]
                    assert row['qhash']==json.loads(str(z['meta']))['qhash']
                    assert (row['start_s'],row['stop_exclusive_s'])==self.window
                    exp=row['joint_metrics'][('shoulders','legs')[i]]['peak_abs_Nm']
                    np.testing.assert_allclose(peak,exp,atol=1.e-7)
                else:assert abs(peak-((23.5,70.83),(14.03,102.52))[j][i])<.01,peak
        self.chart=Image.new('RGB',(1920,1080),INK)
        D=ImageDraw.Draw(self.chart)
        text(D,35,42,f"西西弗斯     /     {hill.g.high_deg:g}° 陡坡    ·    {meta['scene']['mass']:g} kg",30,WHITE,True)
        text(D,960,42,'同一机体   /   同一起点   /   全身反馈控制',26,FAINT,anchor='mm')
        for j,(title,color) in enumerate([('双掌持续推进',MINT),('胸垫与双掌接力',GOLD)]):
            x=33+952*j
            text(D,x,108,title,39,color,True)
            for y,label in [(813,'双掌'),(873,'胸垫'),(953,'肩部'),(1013,'双腿')]:
                text(D,x,y,label,28,WHITE,True)
                D.rounded_rectangle((x+116,y-8,x+664,y+8),radius=8,fill=MIST)
        D.line((25,911,1895,911),fill=MIST,width=2)
    def frame(self,k):
        t=self.t[k]
        im=self.chart.copy()
        D=ImageDraw.Draw(im)
        text(D,1885,42,f'{t:05.2f} s    /    {1/self.rate:g}×',34,WHITE,True,'rm')
        phase='相同动作' if t<self.identical else '靠近中' if t<self.first else '回到手推' if t>self.last else '胸垫参与' if self.force[1,k,1]>=10. else '胸垫卸力'
        if self.window[0]<=t<self.window[1]:phase='对照时段'
        for j,color in enumerate([MINT,GOLD]):
            x=33+952*j
            im.paste(self.v.draw(self.q[j,k],(self.focus[k],4.30,-11.,3.,31.8)),(17+952*j,147))
            text(D,x+898,108,f'前倾  {self.lean[j,k]:.1f}°',33,WHITE,True,'rm')
            if j:text(D,x+460,108,phase,29,FAINT,anchor='mm')
            for y,v,limit,unit in [(813,self.force[j,k,0],160,'N'),(873,self.force[j,k,1],160,'N'),
                                    (953,self.peaks[j,k,0],25,'N·m'),(1013,self.peaks[j,k,1],139,'N·m')]:
                w=round(548*min(v/limit,1.))
                if w>0:D.rounded_rectangle((x+116,y-8,x+116+w,y+8),radius=min(8,w//2),fill=color)
                text(D,x+898,y,f'{v:5.1f} {unit}',32,WHITE,True,'rm')
        text(D,960,1060,'上两行是该时刻的法向力，下两行是过去一个步态周期内各关节的最大绝对力矩。',22,FAINT,anchor='mm')
        return im
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('hands',type=Path)
    p.add_argument('chest',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--start',type=float,default=12.)
    p.add_argument('--stop',type=float,default=32.)
    p.add_argument('--slow',type=int,default=1)
    p.add_argument('--frames',type=float,nargs='+')
    p.add_argument('--report',type=Path)
    o=p.parse_args()
    film=Twin(o.hands,o.chest,start=o.start,stop=o.stop,rate=o.slow,report=o.report)
    if o.frames:
        for t in o.frames:
            k=int(np.argmin(abs(film.t-t)))
            film.frame(k).resize((1152,648),Image.Resampling.LANCZOS).save(o.out.with_name(o.out.stem+f'_{t:g}.png'))
    else:encode(film,o.out)
