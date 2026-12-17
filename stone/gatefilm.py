"""Two continuous 50 Hz sensor-driven runs, sharing one calibrated decision."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from PIL import Image,ImageDraw
from .crestfilm import INK,MINT,GOLD,WHITE,MIST,FAINT,text,encode
from .filming import Stage
from .model import Scene,build
from .hill import profile_for


def read_run(path):
    src=np.load(path)
    meta=json.loads(str(src['meta']))
    check=np.load(path.parent/'checks'/path.name)
    audit=json.loads(path.with_suffix('.audit.json').read_text())
    sensors=json.loads(path.with_suffix('.sensors.json').read_text())
    assert audit['delivery'] and max(audit['replay_peak'])<1.e-7
    assert audit['qhash']==hashlib.sha256(src['qpos'].tobytes()).hexdigest()
    assert sensors['peak_ctrl_error']<1.e-6
    assert json.loads(path.with_suffix('.mesh.json').read_text())['passed']
    scene=meta['scene']
    cfg=meta['task']
    gate=meta['rollout']['shoulder_gate']
    assert cfg['inputs']=='kinematic' and gate['applied'] and gate['branch']==sensors['branch']
    dec=round(.02/scene['dt'])
    shoulder=check['torque'][dec-1::dec][:,[15,16,17,22,23,24]]/25.
    size=round(gate['window_s']/.02)
    rms=np.sqrt(np.lib.stride_tricks.sliding_window_view(shoulder**2,size,axis=0).mean(2)).max(1)
    ratio=np.r_[np.zeros(size),rms]
    np.testing.assert_allclose(ratio[gate['tick']],gate['max_fraction'],atol=1.e-9)
    return dict(scene=scene,cfg=cfg,rollout=meta['rollout'],gate=gate,clock=src['t'][::dec],
            q=src['qpos'][::dec],v0=src['qvel'][0],lean=check['torso'][::dec],
            hands=check['pad'][::dec].sum((1,2)),chest=check['brace'][::dec],ratio=ratio,size=size)


class TwoLoads:
    fps=50
    scale=1.
    def __init__(self,pa,pb):
        a,b=self.traces=read_run(pa),read_run(pb)
        assert [a['gate']['branch'],b['gate']['branch']]==[1,0]
        for field,exclude in [('scene','mass'),('cfg','branch')]:
            assert {k for k in a[field] if a[field][k]!=b[field][k]}=={exclude}
        assert a['rollout']['trained_steps']==b['rollout']['trained_steps']
        for k in ('tick','threshold','window_s'):assert a['gate'][k]==b['gate'][k]
        np.testing.assert_array_equal(a['clock'],b['clock'])
        np.testing.assert_array_equal(a['q'][0],b['q'][0])
        np.testing.assert_array_equal(a['v0'],b['v0'])
        self.t=a['clock']
        self.tick=a['gate']['tick']
        self.threshold=a['gate']['threshold']
        self.t0=self.t[self.tick]
        self.duration=len(self.t)*.02
        assert abs(self.t0-self.tick*.02)<1.e-6
        sc=Scene(**dict(a['scene'],visual=True))
        self.stage=Stage(build(sc),sc.slope,938,623,4,3072,profile=profile_for(sc.course),dusk=True)
        q=.5*(a['q']+b['q'])
        self.focus=gaussian_filter1d(.48*q[:,:3]+.52*q[:,36:39],16.,axis=0,mode='nearest')
        self.cam=PchipInterpolator([0.,.1,.2,.3,.5,.67,.8,.92,1.],
          [[-24.,11.,5.3],[-13.,7.,4.47],[-8.,3.,4.22],[-8.,4.,4.3],[-14.,7.,4.6],
          [-25.,11.,5.3],[-13.,6.,5.05],[-10.,5.,4.95],[-11.,6.,5.55]])
        chart=self.base=Image.new('RGB',(1920,1080),INK)
        d=ImageDraw.Draw(chart)
        text(d,35,39,'西西弗斯    /    同一网络，两个负载',32,WHITE,True)
        text(d,960,39,'12° → 18° → 平台      ·      本体反馈与动作参考',26,FAINT,anchor='mm')
        for j,(z,c) in enumerate(zip(self.traces,(MINT,GOLD))):
            x=33+j*953
            text(d,x,104,f"{z['scene']['mass']:g} kg",40,c,True)
            text(d,x+117,104,'策略不知道球重',22,FAINT)
            text(d,x,824,'肩部负荷',28,WHITE,True)
            text(d,x,922,'双掌',25,WHITE,True)
            text(d,x,978,'胸垫',25,WHITE,True)
            for y in (922,978):d.rounded_rectangle((x+122,y-7,x+712,y+7),7,fill=MIST)
            d.line((x+204,844,x+712,844),fill=MIST,width=2)
            for perc in (.45,.50,.55,.6):
                a=x+204+round(508*(perc-.45)/.15)
                d.line((a,839,a,852),fill=FAINT,width=2)
                text(d,a,871,f'{perc*100:g}%',20,FAINT,anchor='mm')
            p=x+204+round(508*(self.threshold-.45)/.15)
            d.line((p,781,p,840),fill=WHITE,width=3)
            text(d,p,771,f'阈值 {self.threshold*100:g}%',20,WHITE,anchor='mm')
        d.line((24,1016,1896,1016),fill=MIST,width=2)
    def frame(self,k):
        frame=self.base.copy()
        d=ImageDraw.Draw(frame)
        t=self.t[k]
        az,el,dist=self.cam(t/self.duration)
        center=self.focus[k].copy()
        center[2]-=.025
        text(d,1884,39,f'{t:05.2f} s     1×',30,WHITE,True,'rm')
        for j,(r,c) in enumerate(zip(self.traces,(MINT,GOLD))):
            x=33+953*j
            frame.paste(self.stage.draw(r['q'][k],(center,dist,az,el,33.)),(15+953*j,136))
            if k<self.tick:word='观察肩部受力'
            elif j==0:word='选择继续手推'
            else:word='选择胸掌接力'
            text(d,x+465,103,word,29,c,True,'mm')
            text(d,x+886,103,f"前倾  {r['lean'][k]:.1f}°",30,WHITE,True,'rm')
            idx=min(k,self.tick)
            val=r['ratio'][idx]
            if idx>=r['size']:
                limit=x+204+round(508*np.clip((val-.45)/.15,0.,1.))
                if limit>x+205:d.rectangle((x+204,805,limit,823),fill=c)
                d.ellipse((limit-9,805,limit+9,823),fill=c)
            text(d,x+886,824,(f'{val*100:.2f}%' if idx>=r['size'] else '采样中'),36,c,True,'rm')
            for y,key in [(922,'hands'),(978,'chest')]:
                v=r[key][k]
                w=round(590*min(v/160.,1.))
                if w>1:d.rounded_rectangle((x+122,y-7,x+122+w,y+7),min(7,w//2),fill=c)
                text(d,x+886,y,f'{v:.0f} N',31,WHITE,True,'rm')
        if k<self.tick:
            message=f'第 {self.t0:.2f} 秒选择一次推法    ·    依据过去 {r["gate"]["window_s"]:.2f} 秒内六个肩轴的最大力矩均方根占比'
        else:
            message=f'肩部负荷保留在第 {self.t0:.2f} 秒的决策值    ·    双掌、胸垫显示实时法向力    ·    换姿时序预先给定'
        text(d,960,1049,message,24,FAINT,anchor='mm')
        return frame


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('light',type=Path)
    p.add_argument('firm',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--frames',nargs='+',type=float)
    a=p.parse_args()
    video=TwoLoads(a.light,a.firm)
    if a.frames:
        for t in a.frames:
            video.frame(round(t*50.)).resize((1104,621),Image.Resampling.LANCZOS).save(
                a.out.with_name(a.out.stem+f'_{t:g}.png'))
    else:encode(video,a.out)
