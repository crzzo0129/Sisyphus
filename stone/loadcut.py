"""Synchronous side and inside-the-ball contact views for a summit relay."""
from pathlib import Path
import argparse,json,sys,hashlib,math
import numpy as np
import mujoco as mj
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter1d
from .crestfilm import text,INK,MINT,GOLD,WHITE,FAINT,MIST,encode
from .filming import Stage
from .movie import face

BLUE=(135,202,255)
C=[MINT,BLUE,GOLD]
TINT=[(.036,.840,.638),(.19,.50,.99),(.99,.44,.046)]
W,H=936,636

class Cut:
    def __init__(self,path,start=13.,end=32.,slow=2):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gait_seed'/'crest'))
        from summit import Summit,Hill
        z=np.load(path)
        meta=json.loads(str(z['meta']))
        self.learned='rollout' in meta
        if self.learned:
            from .model import build,Scene
            model=Scene(**{**meta['scene'],'visual':True})
            m=build(model)
            surf=Summit(Hill(**meta['grade']['hill']))
            dt=model.dt
            mass=model.mass
            p=path.parent/'checks'/path.name
            measured=np.load(p)
            assert max(json.loads(p.with_suffix('.json').read_text())['max_replay_error'])<1.e-7
            force=measured['pad']
            chest=measured['brace']
        else:
            assert hashlib.sha256(z['qpos'].tobytes()).hexdigest()==meta['qhash']
            surf=Summit(Hill(**meta['hill']))
            m=mj.MjModel.from_xml_path(str(path.with_name(path.stem+'_scene.xml')))
            dt=meta['scene']['dt']
            mass=meta['scene']['mass']
            force=z['pad_N']
            chest=z['chest_N']
        assert slow in (1,2,5,10) and dt==.002
        self.scale=1.
        self.slow=slow
        self.fps=50
        self.mass=mass
        self.name=path.stem
        stride=round(1./(slow*dt*self.fps))
        a,b=round(start/dt),round(end/dt)
        assert 0<=a<b<=len(chest)
        self.t=z['t'][a:b:stride]
        self.q=z['qpos'][a:b:stride]
        self.raw=force[a:b:stride]
        self.hands=force.sum(2)
        self.chest=chest.reshape(len(chest),-1).sum(1)
        allforce=np.column_stack((self.hands[:,0],self.chest,self.hands[:,1]))
        self.F=allforce[a:b:stride]
        self.soft=gaussian_filter1d(allforce,.04/dt,axis=0,mode='nearest')[a:b:stride]
        self.intervals=np.arange(a,b,stride)
        self.limits=start,end
        self.track=gaussian_filter1d(.51*self.q[:,36:39]+.49*self.q[:,:3],.28*slow*self.fps,axis=0,mode='nearest')
        self.v=Stage(m,surf.g.initial_deg,W,H,4,3072,profile=surf,dusk=False)
        self.parts=self.v.parts.copy()
        self.chip={}
        self.cid=m.geom('chest_pad').id
        for j,side in enumerate(['left','right']):
            for n in range(9):
                gid=m.geom(f'{side}_pad_{n}').id
                self.chip[gid]=j,n
        self.loadids=set(self.chip)|{self.cid}
        self.up=-m.opt.gravity/9.81
        self.lean=[]
        d=mj.MjData(m)
        self.centers=[]
        for q in self.q:
            d.qpos[:]=q
            mj.mj_fwdPosition(m,d)
            u=d.body('torso_link').xmat.reshape(3,3)[:,2]
            self.lean.append(math.degrees(math.atan2(u@surf.tangent,u@self.up)))
            self.centers.append(d.geom_xpos[self.cid].copy())
        # Keep the actual load-bearing region visible as the arms alternate.
        self.gaze=gaussian_filter1d(.47*np.array(self.centers)+.53*(self.q[:,36:39]+np.array([-.716,0.,.02])),
                                   slow*self.fps*.20,axis=0,mode='nearest')
        self.chart=Image.new('RGB',(1920,1080),INK)
        D=ImageDraw.Draw(self.chart)
        self.x=tuple(np.linspace(45,1875,len(self.q)))
        for level in (0,70,140):
            y=1012-round(.68*level)
            D.line((45,y,1875,y),fill=MIST,width=1)
        for n,c in enumerate(C):
            D.line([(x,1012-.68*height) for x,height in zip(self.x,self.soft[:,n])],fill=c,width=3)
        for t in np.arange(math.ceil(start/2.)*2.,end,2):
            x=45+1830*(t-start)/(end-start)
            text(D,x,1040,f'{t:g} s',22,FAINT,anchor='mm')
        for n,label in enumerate(('左掌','胸垫','右掌')):
            x=45+(2-n)*405
            text(D,x,816,label,32,WHITE,True)
            D.rounded_rectangle((x,855,x+340,869),radius=6,fill=MIST)
        text(D,1270,816,'躯干前倾',30,FAINT)
        text(D,1270,862,'曲线为平滑趋势，数字为该时刻的法向力',25,FAINT)
    def frame(self,i):
        v=self.v
        v.parts=self.parts
        q=self.q[i]
        left=v.draw(q,(self.track[i],4.20,-9.,3.,31.5))
        # Only the second view deliberately omits the sphere. This operates
        # on the renderer draw list only. Collision geometry is never edited.
        overlay=[]
        for va,dp,mode,col,g,M in self.parts:
            if mode==1:continue
            if g in self.loadids:
                if g==self.cid:
                    n=1;value=self.F[i,1]/6.
                else:
                    side,j=self.chip[g];n=2*side;value=self.raw[i,side,j]
                alpha=min(1.,np.sqrt(max(0.,value)/10.))
                col=tuple((1.-alpha)*x+alpha*y for x,y in zip((.04,.07,.10),TINT[n]))
            overlay.append((va,dp,mode,col,g,M))
        v.parts=overlay
        cam=(self.gaze[i],.94,90.,6.,37.5)
        right=v.draw(q,cam)
        # Tile faces are projected at their actual MuJoCo locations. The
        # colored area denotes the individual sensing cell, not a true CoP.
        vp=v.camera(*cam)
        front=ImageDraw.Draw(right,'RGBA')
        for g,(side,j) in self.chip.items():
            rot=v.d.geom_xmat[g].reshape(3,3)
            a,b,c=v.m.geom_size[g]
            face_points=np.array([[a,-b,-c],[a,-b,c],[a,b,c],[a,b,-c]])@rot.T+v.d.geom_xpos[g]
            ndc=np.c_[face_points,np.ones(4)]@vp.T
            xy=(ndc[:,:2]/ndc[:,3:4]+[1.,-1.])*[W*.5,-H*.5]
            polygon=list(map(tuple,xy.tolist()))
            value=max(0.,self.raw[i,side,j])
            hue=C[side*2]
            alpha=round(196.*min(1.,np.sqrt(value/11.)))
            front.polygon(polygon,fill=(*hue,alpha),outline=(10,24,35,184),width=2)
        v.parts=self.parts
        im=self.chart.copy()
        im.paste(left,(16,104))
        im.paste(right,(968,104))
        D=ImageDraw.Draw(im,'RGBA')
        for x,l,c in ((16,'全身侧视',MINT),(968,'从球内看接触面    /    隐去球壳',BLUE)):
            D.rectangle((x,104,x+W-1,108),fill=c)
            r=x+36+D.textlength(l,font=face(26,True,True))
            D.rectangle((x+14,123,r+18,173),fill=(*INK,234))
            text(D,x+28,149,l,26,WHITE,True)
        text(D,34,51,'西西弗斯',37,WHITE,True)
        D.line((217,26,217,75),fill=MIST,width=2)
        text(D,253,52,'交替手推，胸垫分担，再交还双掌',34,WHITE,True)
        t=self.t[i]
        text(D,1880,52,f'{self.mass:g} kg      /      Ø 1.44 m      /      {1./self.slow:g}×      /      {t:05.2f} s',29,FAINT,True,'rm')
        D.rounded_rectangle((988,667,1880,722),radius=5,fill=(*INK,226))
        text(D,1013,694,'右掌',26,GOLD,True)
        text(D,1434,694,'九格亮度表示各块载荷',24,WHITE,anchor='mm')
        text(D,1854,694,'左掌',26,MINT,True,'rm')
        for n,value in enumerate(self.F[i]):
            x=45+405*(2-n)
            text(D,x+340,814,f'{value:.1f} N',41,C[n],True,'rm')
            if value>.05:D.rounded_rectangle((x,855,x+max(6,round(340*min(1.,value/140.))),869),radius=6,fill=C[n])
        text(D,1867,813,f'{self.lean[i]:.1f}°',45,WHITE,True,'rm')
        x=self.x[i]
        D.line((x,895,x,1015),fill=WHITE,width=2)
        for c,value in zip(C,self.soft[i]):
            y=1012-.68*value
            D.ellipse((x-5,y-5,x+5,y+5),fill=c)
        return im

def main():
    a=argparse.ArgumentParser()
    a.add_argument('input',type=Path)
    a.add_argument('output',type=Path)
    a.add_argument('--start',type=float,default=13.)
    a.add_argument('--end',type=float,default=32.)
    a.add_argument('--slow',type=int,default=2)
    a.add_argument('--frames',type=float,nargs='+')
    opt=a.parse_args()
    film=Cut(opt.input,opt.start,opt.end,opt.slow)
    if opt.frames:
        for t in opt.frames:
            im=film.frame(int(np.argmin(abs(film.t-t))))
            im.resize((1152,648),Image.Resampling.LANCZOS).save(opt.output.with_name(opt.output.stem+f'_{t:g}.png'))
    else:encode(film,opt.output)
if __name__=='__main__':main()
