"""Convert a high-rate closed-loop teacher trial to a 50 Hz training prior.

Only t=0 is used as the initial state at evaluation. No subsequent recorded
pose, ball location or controller command is written to the simulator state.
The actuator target prior is combined with 29 policy outputs in the controller.
"""
from pathlib import Path
import json,argparse,hashlib
import numpy as np

def extract(name,tag):
    path=Path(name)
    a=np.load(path)
    t=a['t']
    recipe=json.loads(path.with_suffix('.json').read_text())
    s=recipe['scene']
    assert not recipe.get('fast',False) and not recipe.get('short',False)
    stride=round(.02/(t[1]-t[0]))
    idx=np.arange(0,len(t)-stride+1,stride)
    assert abs(t[0])<1e-12 and np.allclose(np.diff(t),s['dt']) and abs(s['dt']*stride-.02)<1e-9
    assert np.max(abs(a['qvel'][0]))<1.e-8
    def mean(k):
        data=a[k]
        return data[:stride*len(idx)].reshape(len(idx),stride,-1).mean(1)
    def digest(k):return hashlib.sha256(a[k].tobytes()).hexdigest()
    q=a['qpos'][idx].copy()
    v=a['qvel'][idx].copy()
    q[:,39:43]=[1.,0.,0.,0.]
    meta=dict(mode='transfer',slope=s['slope'],mass=s['mass'],head=False,vest=True,period=.76,seconds=.02*len(idx),
              teacher_hz=round(1/s['dt']),ctrl_hz=50,
              digest={k:digest(k) for k in ('qpos','qvel','ctrl','N')})
    if recipe.get('grade'):
        meta['grade']=recipe['grade']
    obj=dict(meta=meta,q=q.round(8).tolist(),v=v.round(7).tolist(),u=mean('ctrl').round(7).tolist(),
             loads=mean('N')[:,:5].round(5).tolist())
    output=Path(__file__).with_name('cycle_'+tag+'.json')
    output.write_text(json.dumps(obj,separators=(',',':'))+'\n',encoding='utf8',newline='\n')
    print(output.name,len(idx),meta['seconds'],output.stat().st_size)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('path')
    parser.add_argument('--name',default='transfer12')
    a=parser.parse_args()
    extract(a.path,a.name)
