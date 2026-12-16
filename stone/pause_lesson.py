"""Use the verified 50 Hz pause/restart sequence as a time-indexed prior."""
from pathlib import Path
import hashlib,json,argparse
import numpy as np

def extract(path,tag):
    root=Path(path)
    seq=np.load(root.with_name(root.stem+'_pause_reference_50hz.npz'))
    log=np.load(path)
    s=json.loads(root.with_suffix('.json').read_text(encoding='utf8'))
    t=json.loads(str(seq['meta']))
    raw_q=hashlib.sha256(log['qpos'].tobytes()).hexdigest()
    assert s['qhash']==t['qhash']==raw_q
    assert t['reference_hz']==50 and t['stride']==10
    assert np.allclose(seq['phase'][np.isin(seq['stage_id'],[0,4,8])],0.)
    assert t['foot_phase_share_max_error']<1.e-7
    q=seq['qpos'].copy()
    q[:,39:43]=[1,0,0,0]
    v=seq['qvel']
    assert np.max(abs(v[0]))<1.e-8
    loads=np.c_[seq['pressure_N'].sum(2),np.zeros(len(q)),seq['ground_N'][:,:2]]
    cfg=s['scene']
    meta=dict(mode='transfer',task='pause',slope=cfg['slope'],mass=cfg['mass'],head=True,vest=False,period=t['period_s'],
              seconds=.02*len(q),teacher_hz=t['physics_hz'],ctrl_hz=t['reference_hz'],grade=s['grade'],
              starts_s=t['stage_boundaries_s'],phases=t['stage_labels'],qpos_sha256=raw_q)
    obj=dict(meta=meta,q=q.round(8).tolist(),v=v.round(7).tolist(),u=seq['ctrl_mean'].round(7).tolist(),
             loads=loads.round(5).tolist())
    output=Path(__file__).with_name('cycle_'+tag+'.json')
    output.write_text(json.dumps(obj,separators=(',',':'))+'\n',encoding='utf8',newline='\n')
    print(output.name,len(q),meta['seconds'],output.stat().st_size)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('trajectory')
    ap.add_argument('--name',default='pause18')
    a=ap.parse_args()
    extract(a.trajectory,a.name)
