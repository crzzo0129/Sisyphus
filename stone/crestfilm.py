"""Single-take rendering of a measured climb and its rounded summit."""
import argparse,sys,hashlib
from .movie import face
from .filming import *
from scipy.interpolate import PchipInterpolator
from PIL import ImageDraw
from pathlib import Path

INK=(8,19,27)
WHITE=(248,249,244)
FAINT=(167,192,203)
GOLD=(255,181,65)
MINT=(84,224,192)
MIST=(47,72,85)

def text(d,x,y,s,pt,c=WHITE,bold=False,anchor='lm'):
    cn=any(ord(a)>255 for a in s)
    d.text((x,y),s,fill=c,font=face(pt,bold,cn),anchor=anchor)

class Climb:
    def __init__(self,filename,scale=1.,fps=50):
        sys.path.insert(0,str(BASE.parent/'gait_seed'/'crest'))
        from summit import Summit,Hill,Scene,make
        p=Path(filename)
        a=np.load(p)
        meta=self.meta=json.loads(str(a['meta']))
        q=a['qpos']
        self.learned='rollout' in meta
        self.finish=None
        self.relay=('chest_N' in a.files) or bool(self.learned and meta['scene'].get('vest'))
        if self.learned:
            from .model import build,Scene as StoneScene
            from types import SimpleNamespace
            self.finish=meta['rollout'].get('deck_control',{}).get('start')
            assert meta['grade']['kind']=='arc_crest' and meta['rollout']['horizon']
            surf=self.surf=Summit(Hill(**meta['grade']['hill']))
            model=StoneScene(**{**meta['scene'],'visual':True})
            self.scene=SimpleNamespace(slope=model.slope,R=model.radius,mass=model.mass,dt=model.dt)
            self.m=m=build(model)
            chk=p.parent/'checks'/p.name
            measured=np.load(chk)
            press=measured['pad']
            if self.relay:chest=measured['brace']
            verify=json.loads(chk.with_suffix('.json').read_text())
            assert len(q)==verify['n']==len(press) and max(verify['max_replay_error'])<1.e-7
        else:
            assert hashlib.sha256(q.tobytes()).hexdigest()==meta['qhash']
            surf=self.surf=Summit(Hill(**meta['hill']))
            self.scene=Scene(**meta['scene'])
            if self.relay:
                self.m=m=mj.MjModel.from_xml_path(str(p.with_name(p.stem+'_scene.xml')))
                assert m.geom('chest_pad').id>=0
                chest=a['chest_N']
            else:self.m=m=make(surf,self.scene)
            press=a['pad_N']
        assert m.nu==29 and m.neq==0
        dt=self.scene.dt
        stride=round(1./(fps*dt))
        assert np.isclose(fps*dt*stride,1.)
        indices=np.arange(0,len(q),stride)
        self.t=a['t'][indices]
        np.testing.assert_allclose(self.t,indices*dt,atol=1e-7)
        self.Q=q[indices]
        self.duration=dt*len(q)
        self.N=press[indices]
        if self.relay:
            self.chest=chest.reshape(len(q),-1).sum(1)[indices]
            hot=np.flatnonzero(self.chest>=10.)
            self.bounds=(int(hot.min()),int(hot.max())) if len(hot) else None
        self.V=a['qvel'][indices,35:38]
        self.h=840
        self.render=Stage(m,self.scene.slope,1920,self.h,4,profile=surf,dusk=self.learned)
        self.R=self.render.world
        self.sb=np.asarray([surf.project(v) for v in self.Q[:,36:39]])
        self.angle=np.asarray([surf.angle(s) for s in self.sb])
        self.grade=np.maximum(0.,np.degrees(self.angle)+self.scene.slope)
        self.progress=(self.sb-self.scene.R*self.angle)-self.sb[0]+self.scene.R*self.angle[0]
        self.height=(self.Q[:,36:39]-self.Q[0,36:39])@self.R[2,:]
        self.lp=np.empty((len(self.t),2))
        self.lean=np.empty(len(self.t))
        self.pts=np.empty((len(self.t),2,3))
        # The rear edge of either original foot box determines deck entry.
        d=mj.MjData(m)
        for j,pose in enumerate(self.Q):
            d.qpos[:]=pose
            mj.mj_kinematics(m,d)
            tb=d.body('torso_link').xmat.reshape(3,3)
            self.lean[j]=np.degrees(np.arctan2(self.R[0]@tb[:,2],self.R[2]@tb[:,2]))
            for k,side in enumerate(['left','right']):
                foot=m.geom(side+'_foot')
                z=foot.size
                b=d.body(int(foot.bodyid[0]))
                st=b.xmat.reshape(3,3)
                rot=np.zeros(9)
                mj.mju_quat2Mat(rot,foot.quat)
                v=st@rot.reshape(3,3)
                base=b.xpos+st@foot.pos-v[:,2]*z[2]
                self.pts[j,k]=base
                corner=base-np.sign(self.R[0]@v[:,0])*v[:,0]*z[0]-np.sign(self.R[0]@v[:,1])*v[:,1]*z[1]
                self.lp[j,k]=surf.project(corner)
        self.sm=gaussian_filter1d(self.Q[:,36:39]*.48+self.Q[:,:3]*.52,fps*.32,axis=0)
        self.cam=PchipInterpolator([0.,.115,.28,.39,.52,.65,.785,.885,1.],
            [[-26,14,5.3],[-10,5.,4.25],[-5,3.6,4.11],[-7,5,4.2],[-18,7,4.1],
             [-30,13,4.62],[-18,9,4.74],[-6,4.8,4.72],[-10,6,5.15]])
        self.centre=(surf.last@self.R[0],surf.last@self.R[2])
        self.nodes=np.array([surf.origin(s) for s in np.linspace(0.,surf.end+2.8,320)])@self.R[[0,2]].T
        self.sx=min(617./self.nodes[-1,0],107./self.nodes[-1,1])
        self.scale=scale
        self.fps=fps
        self.idxdeck=np.flatnonzero(self.sb>=surf.end)
        self.idxfoot=np.flatnonzero(self.lp.min(1)>=surf.end)
        print('crest',self.t[self.idxdeck[:1]],self.t[self.idxfoot[:1]],'rise',self.height[-1],'arc',self.progress[-1])
    def mappt(self,X,Z):
        return int(551+self.sx*X),int(1041-self.sx*Z)
    def road(self,draw,k):
        pts=[self.mappt(*p) for p in self.nodes]
        draw.line(pts,fill=MIST,width=6,joint='curve')
        last=self.surf.last
        edge=self.mappt(*self.centre)
        draw.line((edge[0],edge[1]-21,edge[0],edge[1]+18),fill=FAINT,width=3)
        text(draw,edge[0]+14,edge[1]+34,'平台',22,FAINT,True)
        end=self.surf.origin(self.sb[k])@self.R[[0,2]].T
        stop=self.mappt(*end)
        draw.line([p for p in pts if p[0]<stop[0]]+[stop],fill=GOLD,width=6,joint='curve')
        x,y=stop
        r=17.
        a=np.deg2rad(self.grade[k])
        u,v=round(x-r*np.sin(a)),round(y-r*np.cos(a))
        draw.ellipse((u-r,v-r,u+r,v+r),fill=INK,outline=GOLD,width=4)
        s=self.progress[k]/self.scene.R+.6
        draw.line((u-(r-6)*np.cos(s),v-(r-6)*np.sin(s),u+(r-6)*np.cos(s),v+(r-6)*np.sin(s)),fill=GOLD,width=3)
        for pos in self.pts[k]:
            i,j=self.mappt(*(pos@self.R[[0,2]].T))
            draw.rounded_rectangle((i-5,j-6,i+6,j+1),radius=2,fill=MINT)
    def frame(self,j):
        t=self.t[j]
        u=t/self.duration
        az,el,d=self.cam(u)
        focus=self.sm[j].copy()
        focus[2]-=.030
        sep=np.linalg.norm(self.Q[j,36:39]-self.Q[j,:3])
        d+=max(0.,(sep-1.2)*1.2)
        if self.sb[j]<self.surf.g.start:caption='双掌交替'
        elif self.sb[j]<self.surf.begin:caption='沿坡推行'
        elif self.sb[j]<self.surf.end:caption='越过圆弧'
        elif self.lp[j].min()<self.surf.end:caption='球先到达平台'
        elif self.N[j].sum()>2:caption='双脚登顶'
        else:caption='收手与停留'
        if self.relay and self.bounds:
            one,two=self.bounds
            if j<one:caption='交替手推' if j<one-50 else '靠近球面'
            elif j<=two:caption='掌胸接力'
            elif j<two+100:caption='交还双掌'
            elif self.sb[j]<self.surf.begin:caption='交替手推'
        c=self.render.draw(self.Q[j],(focus,d,az,el,32.))
        image=Image.new('RGB',(1920,1080),INK)
        image.paste(c,(0,0))
        D=ImageDraw.Draw(image,'RGBA')
        D.rectangle((40,36,515,155),fill=(*INK,232))
        D.rectangle((40,36,47,155),fill=GOLD)
        text(D,74,71,'西西弗斯',36,WHITE,True)
        text(D,257,71,caption,28,GOLD,True)
        text(D,74,121,f'G1    /    {self.scene.mass:g} kg    /    Ø {2*self.scene.R:.2f} m    /    1×',26,WHITE,True)
        D.rectangle((1503,36,1878,155),fill=(*INK,232))
        label='全身反馈控制'
        if self.learned:label='残差强化学习' if self.finish is None or t<self.finish else '终点平衡控制'
        if self.learned and self.meta['rollout'].get('reflex',{}).get('model_min_N'):
            label='残差策略 + 预测'
        elif self.learned and self.meta.get('task',{}).get('inputs')=='kinematic':
            label='本体残差策略'
        text(D,1533,68,label,24,FAINT)
        text(D,1846,68,f'{t:05.2f} s',26,WHITE,True,'rm')
        text(D,1533,118,'球心升高',26,WHITE,True)
        text(D,1846,118,f'{self.height[j]:.2f} m',42,GOLD,True,'rm')
        if self.relay:
            blue=(135,202,254)
            D.rectangle((40,690,434,793),fill=(*INK,232))
            text(D,67,729,'胸垫法向力',26,WHITE,True)
            value=float(self.chest[j])
            text(D,405,729,f'{value:.0f} N',36,blue,True,'rm')
            D.rounded_rectangle((67,763,406,775),radius=5,fill=MIST)
            if value>.2:D.rounded_rectangle((67,763,67+max(6,min(339,round(value/120.*339))),775),radius=5,fill=blue)
        D.rectangle((0,self.h,1919,self.h+2),fill=MIST)
        D.rectangle((0,self.h,round(u*1919),self.h+2),fill=MINT)
        self.road(D,j)
        text(D,550,877,'坡面剖面',26,WHITE,True)
        text(D,704,877,'足底',23,MINT)
        text(D,785,877,'球',23,GOLD)
        if self.learned:
            roll=1000.*self.meta['scene']['rolling']
            text(D,1184,877,f'滚阻长度   {roll:g} mm',23,FAINT,anchor='rm')
        a=self.grade[j]
        for z in [499,1214]:
            D.line((z,879,z,1042),fill=MIST,width=2)
        for k,(label,col) in enumerate([('左掌',MINT),('右掌',GOLD)]):
            x=45+226*k
            text(D,x,896,label,28,WHITE,True)
            text(D,x+186,896,f'{self.N[j,k].sum():.0f} N',32,col,True,'rm')
            for n,load in enumerate(self.N[j,k]):
                # Order 0,1,2 is increasing z on the lateral row at y < 0.
                px=x+37+(2-n//3)*56
                py=946+(2-n%3)*45
                r=16
                D.ellipse((px-r,py-r,px+r,py+r),fill=MIST)
                if load>.05:
                    r=min(16.,np.sqrt(max(0.,load))*4.)
                    D.ellipse((px-r,py-r,px+r,py+r),fill=col)
        for k,(title,value) in enumerate([('球下坡度',f'{a:.1f}°'),('躯干前倾',f'{self.lean[j]:.1f}°'),('沿坡推进',f'{self.progress[j]:.2f} m')]):
            x=1261+202*k
            text(D,x,907,title,27,FAINT)
            text(D,x,976,value,43,WHITE,True)
        text(D,1261,1038,'原速物理回放     /     固定重力     /     单次连续回合',23,FAINT)
        return image

def encode(run,out,count=None):
    size=round(1920*run.scale/2)*2,round(1080*run.scale/2)*2
    assert size==(1920,1080)
    out.parent.mkdir(exist_ok=True,parents=True)
    cmd=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r',str(run.fps),'-i','pipe:0','-an','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','h264_nvenc','-preset','p5','-rc','vbr','-cq','16','-b:v','0','-movflags','+faststart',str(out)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i in range(count or len(run.t)):
            proc.stdin.write(run.frame(i).tobytes())
            if i%500==0:print('frame',i,flush=True)
        proc.stdin.close()
        assert proc.wait()==0
    print(out,len(run.t))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('trajectory',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--frames',nargs='+',type=float)
    opt=parser.parse_args()
    run=Climb(opt.trajectory)
    opt.output.parent.mkdir(exist_ok=True,parents=True)
    if opt.frames:
        for t in opt.frames:
            p=opt.output
            run.frame(min(len(run.t)-1,round(t*run.fps))).resize((1152,648),Image.Resampling.LANCZOS).save(p.with_name(p.stem+f'_{t:g}.png'))
    else:encode(run,opt.output)
