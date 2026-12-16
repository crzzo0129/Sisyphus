"""Raw mesh/ball gaps for native shell-model rollouts, on every saved pose."""
import sys, json, hashlib, argparse, os
from pathlib import Path
import numpy as np
import mujoco as mj
from .reintegrate import from_file
from .model import BASE,assets_path

def verify(fn,folder,names):
    os.environ.setdefault("SISYPHUS_ASSETS",str(assets_path()))
    sys.path.insert(0,str(BASE/'gait_seed'))
    import stl_check as st
    m,data,scene=from_file(fn)
    q=data['qpos']
    if 'qpos_final' in data:q=np.vstack((q,data['qpos_final']))
    pieces=st.source_pieces(m)
    history=st.History(m,q)
    ball=m.geom('stone').id
    hits={}
    for name in names or sorted(pieces):
        if name not in pieces: continue
        info=st.sphere(pieces[name],history,float(m.geom_size[ball,0]))
        info.update(time_s=info['frame']*m.opt.timestep,mesh_sha256=pieces[name].digest)
        hits[name]=info
    if not hits:raise ValueError('Only native shell-model trajectories are supported')
    closest=min(hits,key=lambda k:hits[k]['clearance_m'])
    out=dict(file=Path(fn).name,frames=len(q),dt=m.opt.timestep,
             qpos_sha256=hashlib.sha256(q.tobytes()).hexdigest(),closest=closest,links=hits)
    folder.mkdir(parents=True,exist_ok=True)
    (folder/(Path(fn).stem+'_mesh.json')).write_text(json.dumps(out,indent=2))
    print(Path(fn).stem,closest,round(hits[closest]['clearance_m']*1e3,4),'head',
          round(hits.get('head_link',{}).get('clearance_m',float('nan'))*1e3,4),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('files',nargs='+')
    p.add_argument('--links',nargs='+',default=[])
    p.add_argument('--folder',type=Path,default=Path('results/checks'))
    a=p.parse_args()
    for name in a.files:verify(name,a.folder,a.links)
