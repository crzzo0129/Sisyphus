"""A synchronous contact and footwork view of the 69.5 s measured turn."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from PIL import Image,ImageDraw
from .crestfilm import text,INK,WHITE,FAINT,GOLD,MINT,MIST
from .filming import Stage
from .dawn import Peak

PALETTE=[MINT,GOLD,(241,141,112),(143,189,251),(214,160,247)]
class StepFilm(Peak):
    def __init__(self,path):
        from brace.pivot.scene import make_turn,Task
        z=np.load(path)
        proof=json.loads(path.with_name(path.stem+'_verified.json').read_text())
        assert proof['geometry'] and proof['geometry_stride']==1 and not proof['external']
        for key,h in proof['sha256'].items():
            assert hashlib.sha256(z[key].tobytes()).hexdigest()==h
        assert max(proof['replay_max_'+k+'_err'] for k in ('q','v','force'))<1.e-8
        assert proof['steps']==34750 and abs(proof['duration']-69.5)<1.e-6
        task=Task(**json.loads(str(z['task'])))
        assert task.mass==30. and task.slope==12. and task.dt==.002
        m,_,_=make_turn(task,False)
        self.fps=50;self.w=1920;self.h=1080
        self.st=Stage(m,12.,934,598,4,3072,dusk=False)
        self.q=z['qpos'][:-1:10]
        self.t=z['t'][:-1:10]
        self.x=self.q[:,36]-self.q[0,36]
        self.foot=np.degrees(np.unwrap(np.arctan2(z['fr'][:, :,1,0],z['fr'][:,:,0,0]),axis=0))[::10]
        self.sole=z['foot'][::10,:,2]
        names=list(z['names'])
        self.P=z['pressure'][::10]
        def group(labels):return self.P[:,[names.index(k) for k in labels]].sum(1)
        self.load=np.stack([group([s+'_pad_'+str(j) for j in range(9)]) for s in ('left','right')]+[
              group(['chest_pad']),group(['right_shoulder_roll_link','right_shoulder_yaw_link']),group(['back_guard'])],1)
        np.testing.assert_allclose(self.P.sum(1),self.load.sum(1),atol=1.e-6)
        self.feet=gaussian_filter1d(z['sole'][::10].mean(1),9.,axis=0,mode='nearest')
        self.feet[:,2]=.14
        self.b=gaussian_filter1d(self.q[:,:3],10.,axis=0,mode='nearest')
        self.s=gaussian_filter1d(self.q[:,36:39],10.,axis=0,mode='nearest')
        self.ground=None
        if 'sphere_ground' in proof:
            f=proof['sphere_ground']
            assert f['accepted'] and not f['below_10N'] and f['min_N']>=10.
            assert all(x['stl_contact_fraction']==1. for x in proof['loaded_stl_pairs'].values())
            g=np.load(path.with_name(path.stem+'_ground.npz'))
            assert len(g['ground'])==proof['steps'] and float(g['dt'])==.002
            np.testing.assert_allclose([g['ground'][:,0].min(),g['ground'][:,0].max()],[f['min_N'],f['max_N']])
            self.ground=g['ground'][::10,0]
        self.labels=['左掌','右掌','胸部','右肩','上背']
        self.graph=Image.new('RGB',(1832,123),INK)
        draw=ImageDraw.Draw(self.graph)
        for t in range(0,70,5):
            x=round(1830*t/69.5)
            draw.line((x,0,x,119),MIST,1)
        for y in (1,59,117):draw.line((0,y,1830,y),MIST,1)
        # Plot every displayed force sample. No interpolation of load values.
        self.ix=np.rint(self.t*1830/69.5).astype(int)
        for j,col in enumerate(PALETTE):
            load=self.load[:,j]
            pts=list(zip(self.ix,117.-.91*load))
            draw.line(pts,col,2)
    def frame(self,k):
        q,t,x=self.q[k],self.t[k],self.x[k]
        bg=Image.new('RGB',(1920,1080),INK);d=ImageDraw.Draw(bg)
        title=('双掌抵住，迈八个小步' if t<10.76 else '稳住球，准备换成左掌' if t<12.58 else '右手松开，左掌继续承重' if t<16.22
                else '双脚依次转向，左掌顶住球' if t<26.06 else '收近身体，左掌交给胸垫' if t<29.2
                else '胸部承重，躯干继续转动' if t<35.948 else '右肩接球，再转到上背' if t<39.18
                else '上背承重，稳住球' if t<43.62
                else '上背顶住，两脚先后转向下坡' if t<47.96 else '倒着蹬地，把球推上坡' if t<66.6
                else '在坡上停稳，保持背部承重')
        text(d,27,45,'西西弗斯',36,WHITE,True)
        text(d,234,45,title,33,WHITE,True)
        text(d,1895,45,f'12°     /     30 kg     /     Ø 1.44 m     /     1×     /     {t:05.2f} s',28,FAINT,True,'rm')
        focus=.49*self.b[k]+.51*self.s[k];focus[2]=.72
        left=(focus,4.45,-12.,8.,31.)
        if t<11.6 or 16.2<=t<26.3 or 43.7<=t<52.7 or t>61.2:
            right=(self.feet[k],1.30,-22.,24.,32.);label='双脚特写'
        elif t<43.7:
            upper=.79*self.b[k]+.21*self.s[k];upper[2]=.89
            right=(upper,2.17,-18.,65.,34.);label='肩部俯视'
        else:
            upper=.7*self.b[k]+.3*self.s[k];upper[2]=.86
            right=(upper,1.96,-22.,13.,32.);label='背部承重'
        for j,cam in enumerate((left,right)):
            ox=18+j*950
            bg.paste(self.st.draw(q,cam),(ox,90))
            d.rectangle((ox,90,ox+933,94),fill=(MINT,GOLD)[j])
            d.rectangle((ox+18,112,ox+181,164),fill=INK)
            text(d,ox+37,136,('全身侧视',label)[j],27,(MINT,GOLD)[j],True)
        for j,(name,col) in enumerate(zip(self.labels,PALETTE)):
            ox=38+376*j
            text(d,ox,739,name,30,WHITE,True)
            text(d,ox+310,739,f'{self.load[k,j]:.1f} N',34,col,True,'rm')
            d.rounded_rectangle((ox,775,ox+310,784),4,fill=MIST)
            wid=round(min(1.,self.load[k,j]/125.)*310)
            if wid>3:d.rounded_rectangle((ox,775,ox+wid,784),4,fill=col)
        bg.paste(self.graph,(44,810))
        d.line((44+self.ix[k],808,44+self.ix[k],935),WHITE,3)
        for j,col in enumerate(PALETTE):
            if self.load[k,j]<1.:continue
            xx=44+self.ix[k];y=927.-.91*self.load[k,j]
            d.ellipse((xx-6,y-6,xx+6,y+6),col,WHITE,2)
        for j,label in enumerate(['左脚朝向','右脚朝向']):
            ox=44+j*418
            text(d,ox,1004,label,29,FAINT)
            text(d,ox+160,1004,f'{self.foot[k,j]:.1f}°',41,PALETTE[j],True)
        text(d,904,1004,'沿坡推进',29,FAINT)
        text(d,1062,1004,f'{x:.3f} m',40,WHITE,True)
        if self.ground is None:
            text(d,1876,985,'上坡方向为 0°',25,FAINT,anchor='rm')
            text(d,1876,1028,'同一条连续轨迹  /  仿真法向力',25,FAINT,anchor='rm')
        else:
            text(d,1438,1004,'球地法向力',29,FAINT)
            text(d,1876,1004,f'{self.ground[k]:.1f} N',40,WHITE,True,'rm')
        return bg

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--frames',type=float,nargs='+')
    a=p.parse_args()
    movie=StepFilm(a.input)
    if a.frames:
        sheet=Image.new('RGB',(1280,360*((len(a.frames)+1)//2)))
        for i,t in enumerate(a.frames):
            shot=movie.frame(round(t*50))
            sheet.paste(shot.resize((640,360),Image.Resampling.LANCZOS),((i%2)*640,(i//2)*360))
        sheet.save(a.output)
    else:movie.export(a.output)
