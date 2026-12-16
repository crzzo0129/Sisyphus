"""Matched, gravity-aligned side views. All points come from the force replay."""
import argparse,json,hashlib,sys
import numpy as np
import mujoco as mj
from pathlib import Path
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from .force_axis import OUT,ROOT
from .crestfilm import text,encode,INK,WHITE,FAINT,MINT,GOLD,MIST
from .filming import Stage

def dot(d,x,y,r,c):
    d.ellipse((x-r,y-r,x+r,y+r),c,outline=INK,width=3)
def arrow(d,u,v,c):
    a,b=np.array(u),np.array(v)
    n=b-a
    if np.linalg.norm(n)<1:return
    n=n/np.linalg.norm(n)
    ort=np.array([-n[1],n[0]])
    d.line((tuple(a),tuple(b-9*n)),fill=INK,width=9)
    d.line((tuple(a),tuple(b-9*n)),fill=c,width=5)
    d.polygon([tuple(p) for p in [b,b-19*n+9*ort,b-19*n-9*ort]],fill=c,outline=INK,width=2)

class Moments:
    scale=1.
    fps=50
    def __init__(self,report,start=13.,stop=31.):
        sys.path.insert(0,str(ROOT))
        from summit import Summit,Hill
        f=np.load(OUT/(report+'_timed.npz'))
        meta=json.loads(str(f['meta']))
        self.i=np.arange(round(start*500),round(stop*500),5)
        self.t=self.i/500.
        self.q=[]
        self.series=[]
        self.smooth=[]
        xml=None
        for tag in ['control','relay']:
            info=meta['runs'][tag]
            name=info['name']
            data=np.load(OUT/(name+'.npz'))
            q=data['qpos']
            assert hashlib.sha256(q.tobytes()).hexdigest()==info['qhash']
            src=OUT/(name+'_scene.xml')
            if xml:assert src.read_bytes()==xml.read_bytes()
            else:xml=src
            self.q.append(q[self.i])
            val=f[tag]
            self.series.append(val[self.i])
            obs=np.column_stack((val[:,10]*1e3,val[:,10]*info['weight_N'],val[:,16]+val[:,17],val[:,22],val[:,12]*1e3))
            sm=np.lib.stride_tricks.sliding_window_view(obs,380,axis=0)[self.i-379].mean(2)
            assert np.isfinite(sm).all()
            self.smooth.append(sm)
        self.q=np.array(self.q)
        self.values=np.array(self.series)
        self.means=np.array(self.smooth)
        model=mj.MjModel.from_xml_path(str(xml))
        hill=Summit(Hill(**json.loads(str(data['meta']))['hill']))
        self.w,self.h=934,625
        self.stage=Stage(model,hill.g.initial_deg,self.w,self.h,4,3072,profile=hill,dusk=True)
        self.R=self.stage.world
        np.testing.assert_allclose(self.R,info['axes'],atol=1e-8)
        self.d=10.5
        self.fov=8.9
        self.px=.5*self.h/np.tan(np.deg2rad(self.fov*.5))
        center=self.q.mean(0)
        self.focus=gaussian_filter1d(.72*center[:,:3]+.28*center[:,36:39],36.,axis=0,mode='nearest')
        self.focus-=.312*self.R[2]+.087*self.R[0]
        self.base=Image.new('RGB',(1920,1080),INK)
        d=ImageDraw.Draw(self.base)
        text(d,34,45,'西西弗斯',35,WHITE,True)
        text(d,244,45,'推球时，为什么要把重心送到脚前？',36,WHITE,True)
        text(d,1490,45,'峰值 17°    /    30 kg    /    0.5×',29,FAINT,False,'rm')
        text(d,960,1050,'图中标记是当前帧的侧向投影。下方读数取过去 0.76 秒均值，两个力矩均绕脚底受力中心计算。',25,FAINT,anchor='mm')
        for origin in (18,968):
            for i,key in enumerate(['躯干前倾','重力力臂','重力矩','球反作用力矩']):
                text(d,origin+114+232*i,768,key,28,FAINT,anchor='mm')
            text(d,origin+16,906,'球',26,MINT,True)
            text(d,origin+918,906,'重力',26,GOLD,True,'rm')
            text(d,origin+467,960,'0',23,FAINT,anchor='mm')
            for j in [-1,1]:text(d,origin+467+375*j,960,f'{90*j:+d} N·m',23,FAINT,anchor='mm')
            d.line((origin+92,905,origin+842,905),MIST,width=3)
            d.line((origin+467,874,origin+467,931),WHITE,width=3)
        d.line((959,105,959,979),MIST,width=2)

    def frame(self,k):
        focus=self.focus[k];sec=self.t[k]
        mid=self.R@focus
        def point(v):
            r=(v-mid)*self.px/(self.d+v[1]-mid[1])
            return np.array([self.w*.5+r[0],self.h*.5-r[2]])
        image=self.base.copy()
        dr=ImageDraw.Draw(image)
        text(dr,1885,45,f'仿真  {sec:.2f} s',29,WHITE,True,'rm')
        for j,label in enumerate(('交替手推','掌胸接力')):
            x=18+950*j
            im=self.stage.draw(self.q[j,k],(focus,self.d,0.,0.,self.fov))
            draw=ImageDraw.Draw(im,'RGBA')
            draw.rectangle((18,18,249,75),fill=(*INK,235))
            text(draw,133,46,label,31,WHITE,True,'mm')
            v=self.values[j,k]
            # A common vertical plane through the COM removes relative
            # parallax from the length of the displayed pitch moment arm.
            c,p=v[:3].copy(),v[7:10].copy()
            p[1]=c[1]
            C=point(c)
            P=point(p)
            assert P[0]>=236 and P[1]<self.h-25 and C[0]>=126,(k,C,P)
            G=np.array([C[0],P[1]])
            for a in np.arange(0.,1.,.058):
                draw.line((tuple(C+a*(G-C)),tuple(C+min(a+.033,1.)*(G-C))),fill=(*INK,224),width=6)
                draw.line((tuple(C+a*(G-C)),tuple(C+min(a+.033,1.)*(G-C))),fill=(*GOLD,255),width=3)
            arrow(draw,C,C+[0,109],GOLD)
            draw.line((tuple(P),tuple(G)),INK,width=9)
            draw.line((tuple(P),tuple(G)),WHITE,width=4)
            draw.line((tuple(G-[0,10]),tuple(G+[0,10])),GOLD,width=4)
            dot(draw,*C,12,GOLD);dot(draw,*P,11,MINT)
            for a,words,c0,l in [(C,'质心',GOLD,80),(P,'足底受力中心',MINT,193)]:
                a0=a[0]-33-l
                a1=a[1]-21
                draw.rounded_rectangle((a0,a1,a0+l,a1+42),5,fill=(*INK,238))
                text(draw,a0+.5*l,a1+21,words,26,c0,True,'mm')
                draw.line((a[0]-33,a[1],a[0]-11,a[1]),c0,width=3)
            image.paste(im,(x,94))
            dist,grav,ball,lean,toe=self.means[j,k]
            for i,(u,color) in enumerate([(f'{lean:.1f}°',WHITE),(f'{dist/10.:.1f} cm',WHITE),
                    (f'{grav:+.1f} N·m',GOLD),(f'{ball:+.1f} N·m',MINT)]):
                text(dr,x+114+232*i,823,u,34,color,True,'mm')
            m=x+467
            for a,color in ((ball,MINT),(grav,GOLD)):
                end=m+int(np.clip(a/90,-1.,1.)*375)
                dr.line((m,905,end,905),color,width=18)
        return image

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report')
    p.add_argument('out',type=Path)
    p.add_argument('--frames',type=float,nargs='+')
    a=p.parse_args()
    film=Moments(a.report)
    if a.frames:
        for t in a.frames:
            film.frame(int(np.argmin(abs(film.t-t)))).resize((1152,648),Image.Resampling.LANCZOS).save(a.out.with_name(a.out.stem+'_'+str(t)+'.png'))
    else:encode(film,a.out)
