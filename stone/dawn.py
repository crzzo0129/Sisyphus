"""A clean, continuous 50 fps rendering. Only the camera is smoothed."""
import numpy as np
import argparse,sys,hashlib,json,subprocess
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator
from .filming import Stage

def shot(t,seconds):
    # Physical time, world azimuth / elevation, lens distance, vertical FoV,
    # ball weight in the focus, and vertical offset in the gravity frame.
    keys=[
        [0, -41., 19., 7.89, 33.,.56, .041],
        [4, -27.,  9., 4.46, 31.,.54, .012],
        [10, -14., 2., 4.33, 30.,.55, -.025],
        [19, -7., -1.35, 4.06, 31.,.54, -.041],
        [26, -5., 1., 3.96, 32.,.55, -.052],
        [33, -21., 9., 4.27, 32.,.56, -.048],
        [40, -48., 18., 4.63, 31.,.52, -.064],
        [45, -52., 19., 4.81, 31.,.54, -.055],
        [52, -31., 8., 5.72, 30.,.57, -.018],
        [59, -10., 2., 4.58, 29.,.54, -.022],
        [66, -3., 1., 4.10, 30.,.55, -.041],
        [70, -5., 1., 4.32, 31.,.55, -.06],
        [74, -11., 2., 5.53, 31.,.52, -.005],
        [78, -13., 4., 8.05, 30.,.48, .145],
    ]
    a=np.asarray(keys)
    return PchipInterpolator(a[:,0],a[:,1:],axis=0)(78.*t/seconds)

class Peak:
    def __init__(self,path,width=1920,fps=50):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gait_seed'/'crest'))
        from summit import Hill,Summit,Scene,make
        z=np.load(path)
        meta=json.loads(str(z['meta']))
        scene=Scene(**meta['scene'])
        surf=Summit(Hill(**meta['hill']))
        q=z['qpos']
        assert hashlib.sha256(q.tobytes()).hexdigest()==meta['qhash']
        if 'chest_N' in z.files:
            import mujoco as mj
            model=mj.MjModel.from_xml_path(str(Path(path).with_name(Path(path).stem+'_scene.xml')))
            assert model.geom('chest_pad').id>=0
        else:model=make(surf,scene)
        assert model.neq==0 and model.nu==29
        self.fps=fps
        self.w,self.h=width,round(width*9/16)
        self.st=Stage(model,scene.slope,self.w,self.h,4,4096,profile=surf,dusk=True)
        stride=round(1./(fps*scene.dt))
        assert abs(stride*scene.dt*fps-1.)<1.e-8
        self.q=q[::stride]
        self.t=z['t'][::stride]
        self.cam=shot(self.t,len(q)*scene.dt)
        alpha=self.cam[:,4:5]
        pivot=self.q[:,:3]*(1.-alpha)+self.q[:,36:39]*alpha
        self.focus=gaussian_filter1d(pivot,.38*fps,axis=0,mode='nearest')+self.cam[:,5:6]*self.st.up
    def frame(self,k):
        a,e,d,f=self.cam[k,:4]
        return self.st.draw(self.q[k],(self.focus[k],d,a,e,f))
    def export(self,out):
        out.parent.mkdir(parents=True,exist_ok=True)
        cmd=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s',f'{self.w}x{self.h}','-r',str(self.fps),'-i','pipe:0','-an',
             '-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
             '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709',
             '-c:v','h264_nvenc','-preset','p6','-rc','vbr','-cq','15','-b:v','0',
             '-movflags','+faststart',str(out)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for k in range(len(self.q)):
                proc.stdin.write(self.frame(k).tobytes())
                if k%500==0:print(k,len(self.q),flush=True)
            proc.stdin.close()
            assert proc.wait()==0
        print(out,len(self.q))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trajectory',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--width',type=int,default=1920)
    p.add_argument('--frames',type=float,nargs='+')
    a=p.parse_args()
    run=Peak(a.trajectory,a.width)
    if a.frames:
        for t in a.frames:
            image=run.frame(min(len(run.q)-1,round(t*run.fps)))
            image.resize((896,504),Image.Resampling.LANCZOS).save(a.out.with_name(a.out.stem+f'_{t:g}.png'))
    else:run.export(a.out)
