"""Encode true-speed or explicitly labelled slow-motion clinical replays."""
from .filming import *
from functools import lru_cache

def load(path):
    a=np.load(path)
    q,t=a['qpos'],a['t']
    if 'meta' in a.files:
        meta=json.loads(str(a['meta']))
    elif 'chest_ref' in a:
        meta=json.loads(Path(path).with_suffix('.json').read_text(encoding='utf8'))
        meta['task']={'mode':'transfer'}
    else:
        meta={}
    if 'scene' in meta:
        sc=meta['scene']
        if 'mu_sole' in sc:
            from gait_seed.scene import make,Scene
            if meta.get('transition'):
                m=mj.MjModel.from_xml_path(str(Path(path).with_suffix('.xml')))
            elif meta.get('plan',{}).get('tile9',False):
                import sys
                sys.path.insert(0,str(BASE.parent/'gait_seed'))
                from terrain import make_ramp,Surface,Grade
                m=make_ramp(Scene(**sc),Surface(Grade(**meta['grade'])),tile9=True)
            elif meta.get('pad',{}).get('family')=='tile':
                m=mj.MjModel.from_xml_path(str(Path(path).with_suffix('.xml')))
            else:
                m=make(Scene(**sc))
        else:
            from .model import build,Scene
            m=build(Scene(**{**sc,'visual':True}))
        mode=meta.get('task',{}).get('mode','hands')
        if mode=='transfer' and (meta.get('task',{}).get('branch')==1 or not sc.get('vest',True)):mode='hands'
    else:
        from brace.model import Case,build
        if 'case' in a.files:
            case=json.loads(str(a['case']))
        else:case=meta.get('case')
        if not case and 'report' in a.files and 'plan' in a.files:
            r=json.loads(str(a['report']))
            plan=json.loads(str(a['plan']))
            md='back' if plan.get('direction',1)<0 else 'chest'
            if 'shoulder' in plan.get('seed',''):md='shoulder'
            case=dict(mode=md,head=plan.get('head','no_head' not in r['model']),slope=r['theta_deg'],mass=r['mass_kg'],
                      vest=plan.get('vest',False),pads=plan.get('pads',False))
        if not case:raise ValueError(f'no metadata {a.files}')
        c=Case(**case)
        m=mj.MjModel.from_xml_string(build(c,physics=False)[0])
        sc=dict(slope=c.slope,mass=c.mass)
        mode=c.mode
    return m,sc,mode,a,q,t

@lru_cache(maxsize=128)
def face(size,bold=False,zh=False):
    loc=Path("C:/Windows/Fonts")
    if zh:f=loc/("msyhbd.ttc" if bold else "msyh.ttc")
    else:f=loc/("bahnschrift.ttf" if bold else "segoeui.ttf")
    user_font=os.environ.get('STONE_FONT_CN' if zh else 'STONE_FONT')
    if user_font:f=Path(user_font)
    if not f.is_file():
        if zh:
            f=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc')
        else:f=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf')
    return ImageFont.truetype(str(f),size)

def make_hud(w,h,scene,mode,speed,source,total,pads=None,brace_force=None):
    fac=w/1920
    def p(x):return round(fac*x)
    white=(246,247,245)
    muted=(185,202,212)
    orange=(255,180,70)
    ink=(13,26,38,229)
    mats={'hands':'双掌交替','both':'双掌推行','chest':'上胸顶推','shoulder':'侧肩顶推','back':'背顶倒行','free':'自由策略','transfer':'手推转胸推'}
    mode_name=mats.get(mode,mode)
    speed_tag='1×' if speed==1 else f'{speed:g}×'
    label={'wbc':'全身反馈控制','tvlqr':'轨迹跟踪控制','rl':'强化学习','ppo':'残差强化学习','test':'仿真复查'}.get(source,source)
    def text(d,x,y,s,size,b=False,zh=False,col=white,anchor='lm'):
        d.text((p(x),p(y)),s,font=face(max(9,p(size)),b,zh),fill=col,anchor=anchor)
    def rect(d,x,y,X,Y,c):
        d.rectangle((p(x),p(y),p(X),p(Y)),fill=c)
    def hud(im,stamp,travel,idx):
        d=ImageDraw.Draw(im,'RGBA')
        rect(d,52,48,502,168,ink)
        rect(d,52,48,59,168,orange)
        text(d,82,85,'西西弗斯',34,True,True)
        text(d,243,85,mode_name,29,True,True,orange)
        grade=scene['slope'] if 'angles' not in scene else float(scene['angles'][idx])
        angle=f'{grade:.1f}' if 'angles' in scene else f'{grade:g}'
        text(d,83,134,f"{angle}°  /  {scene['mass']:g} kg  /  Ø 1.44 m",26,True)
        text(d,480,133,speed_tag,25,True,False,muted,'rm')
        rect(d,1514,48,1868,168,ink)
        text(d,1542,80,label,23,False,True,muted)
        text(d,1840,80,f'{stamp:05.2f} s',24,True,False,muted,'rm')
        text(d,1542,129,'沿坡推进',25,True,True)
        text(d,1841,127,f'{travel:.2f} m',41,True,False,white,'rm')
        rect(d,1514,164,1514+354*min(1.,stamp/max(.001,total)),168,orange)
        if brace_force is not None:
            k0=min(idx,len(brace_force)-1)
            forces=brace_force[k0]
            rect(d,52,905,492,1032,ink)
            for k,title in enumerate(('上背' if mode=='back' else '胸垫','左掌','右掌')):
                x=132+141*k
                text(d,x,940,title,23,False,True,muted,'mm')
                text(d,x,990,f'{forces[k]:.0f} N',32,True,False,orange if k==0 else white,'mm')
            return im
        if pads is None:return im
        # Each disk is one simulated normal contact. Radius scales with force^(1/2).
        pts=pads[idx]
        n=pts.shape[1]
        coords=([(0.,0.),(-.04,-.027),(-.04,.027),(.04,-.027),(.04,.027),(0.,-.027),(0.,.027)] if n==7 else
                [(y,z) for y in (-.038,0,.038) for z in (-.027,0,.027)])
        rect(d,52,750,507,1032,ink)
        text(d,81,791,'掌垫法向载荷',26,True,True)
        text(d,482,791,'瞬时值',21,False,True,muted,'rm')
        for k,(x,c,name) in enumerate([(174,(58,224,193),'左掌'),(390,orange,'右掌')]):
            for (y,z),val in zip(coords,pts[k]):
                X,Y=x-y*1450,887-z*1520
                d.ellipse((p(X-17),p(Y-17),p(X+17),p(Y+17)),fill=(53,72,83),outline=(103,123,135),width=max(1,p(1.5)))
                if val>.05:
                    r=min(18,3.8*(val**.5))
                    d.ellipse((p(X-r),p(Y-r),p(X+r),p(Y+r)),fill=c)
            text(d,x-76,988,name,23,True,True)
            text(d,x+75,987,f'{pts[k].sum():.0f} N',29,True,False,c,'rm')
        return im
    return hud

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('trajectory')
    ap.add_argument('output')
    ap.add_argument('--source',default='wbc')
    ap.add_argument('--mode')
    ap.add_argument('--cam',default='side',choices=['side','angle','close','wide','orbit','behind','front','lead','chest','overhead','wrist'])
    ap.add_argument('--width',default=1920,type=int)
    ap.add_argument('--fps',default=50,type=int)
    ap.add_argument('--speed',default=1.,type=float)
    ap.add_argument('--start',default=0.,type=float)
    ap.add_argument('--end',default=None,type=float)
    ap.add_argument('--raw',action='store_true')
    ap.add_argument('--pads',action='store_true')
    ap.add_argument('--audit')
    ap.add_argument('--samples',type=int,default=4)
    ap.add_argument('--frames',nargs='+',type=float)
    ap.add_argument('--preset',default='veryfast')
    ap.add_argument('--codec',default='libx264')
    args=ap.parse_args()
    m,sc,mode,a,Q,t=load(args.trajectory)
    mode=args.mode or mode
    p=Path(args.output)
    p.parent.mkdir(exist_ok=True,parents=True)
    w=args.width
    h=2*round(w*9/32)
    dt=float(np.median(np.diff(t)))
    total=float(t[-1]+dt)
    end=min(args.end or total,total)
    T=end-args.start
    assert T>0 and args.speed>0
    profile=None
    if 'grade_ball' in a or 'reading' in a or sc.get('course'):
        import sys
        sys.path.insert(0,str(BASE.parent/'gait_seed'))
        from terrain import Grade,Surface
        header=(json.loads(str(a['meta'])) if 'meta' in a else
                json.loads(Path(args.trajectory).with_suffix('.json').read_text(encoding='utf8')))
        from .hill import profile_for
        profile=profile_for(header['grade'])
        stations=np.array([profile.project(q[36:39]) for q in Q])
        local_angles=np.array([profile.angle(s) for s in stations])
        stations-=.72*local_angles
        sc['angles']=sc['slope']+np.degrees(local_angles)
    ren=Stage(m,sc['slope'],w,h,args.samples,profile=profile)
    # Camera translation only. The robot is sampled directly without pose smoothing.
    x=gaussian_filter1d(Q[:,36].copy(),.22/dt)
    off=np.median(Q[:,36]-Q[:,0])*.5
    center=np.array([.5*(x[-1]+x[0])-off,0.,.69])
    def camera(i):
        ratio=(t[i]-args.start)/T
        ease=ratio**2*(3.-2.*ratio)
        marker=x[i]
        u=[marker-off,0.,.70]
        if args.cam=='side':return u,4.17,-7,4.,31.2
        if args.cam=='angle':return u,4.30,-27.,11.,31.
        if args.cam=='front':return u,4.16,21.,7.,32.
        if args.cam=='wide':return center,(x[-1]-x[0]+3.40)/.922,0.,4.,31.
        if args.cam=='orbit':return u,4.4-.25*ease,-40.+49.*ease,16.-12.*ease,31.5
        if args.cam=='overhead':return [marker-.675,.0,.84],1.49,-54.+9*ease,54.,33.5
        if args.cam=='wrist':return [marker-.708,-.097,.80],1.12,-12.,23.,27.
        if args.cam=='close':return [marker-.715,.01,.855],1.44,-41.+5*ease,33.,34.
        if args.cam=='behind':return [marker-.82,0.,.68],3.52,-65.,19.,34.
        if args.cam=='lead':return u,4.05,-18.+12.*ease,3.5+1.5*ease,32.5
        if args.cam=='chest':return [marker-.73,0.,.807],1.79,-6.,10.,31.
        raise ValueError(args.cam)
    pads=None
    if args.pads:
        pads=(np.load(args.audit)['pad'] if args.audit else a['pad_N'])
    brace_force=a['fn'] if 'fn' in a and mode in ('chest','back') else None
    if mode=='transfer' and 'N' in a:
        brace_force=a['N'][:,[2,0,1]]
    if mode in ('back','chest','transfer') and args.audit:
        saved=np.load(args.audit)
        brace_force=np.column_stack([saved['brace'],saved['pad'].sum(2)])
    hud=make_hud(w,h,sc,mode,args.speed,args.source,total,pads,brace_force)
    if profile is None:stations=Q[:,36]
    def frame(ts):
        i=max(0,min(len(t)-1,round((ts-t[0])/dt)))
        cam=camera(i)
        if profile is not None:
            c=np.array(cam[0],dtype='d')
            c[2]+=np.interp(c[0],profile.vertices[:,0],profile.vertices[:,2])
            cam=(c,*cam[1:])
        im=ren.draw(Q[i],cam)
        if not args.raw:hud(im,t[i],stations[i]-stations[0],i)
        return im
    if args.frames:
        for stamp in args.frames:
            frame(stamp).save(p.with_name(p.stem+f'_{stamp:.3f}.png'))
        return
    use_nv=args.codec=='h264_nvenc'
    enc=['-preset','p5','-rc','vbr','-cq','16','-b:v','0'] if use_nv else ['-preset',args.preset,'-crf','16','-threads','3']
    cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
         '-r',str(args.fps),'-i','pipe:0','-an','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
         '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v',args.codec,*enc,'-movflags','+faststart',str(p)]
    tic=time.perf_counter()
    n=round(T*args.fps/args.speed)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            for k in range(n):
                stamp=args.start+k*args.speed/args.fps
                proc.stdin.write(frame(stamp).tobytes())
                if k%100==0:print(k,n,round((k+1)/(time.perf_counter()-tic),1),'fps',flush=True)
        finally:
            proc.stdin.close()
    assert proc.returncode==0
    print('Saved',p,p.stat().st_size,round(time.perf_counter()-tic,2),flush=True)
if __name__=='__main__':main()
