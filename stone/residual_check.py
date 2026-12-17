"""Counterfactuals on exactly the same plant, task, reference and servo.

A hook after policy evaluation only changes the 29 pre-filter actions.
Neither the reference nor any state is injected into MuJoCo during rollout.
"""
import argparse,csv,hashlib
from pathlib import Path
from .summit_trials import trial,actor_for
import torch
import numpy as np

def digest(*data):
    h=hashlib.sha256()
    for part in data:h.update(np.ascontiguousarray(part).tobytes())
    return h.hexdigest()


def compare(weights,mass,branch,reserve,mode='closed',from_s=0.,rolling=15.,shoe_mu=.85):
    """Intercept only network output. Preserve state-dependent PD and clipping."""
    rec,_=actor_for(str(weights))
    task=rec['task']
    if task['mode']!='transfer' or not task['alternate'] or task['prior']!=1.:
        raise ValueError('requires paired complete reference')
    if task['balance_gain'] or task.get('servo_gain',0.):raise ValueError('unexpected auxiliary control')
    if mode not in ('zero','closed'):raise ValueError(mode)
    cut=round(50*from_s)
    assert 0<=cut<task['horizon'] and abs(cut*.02-from_s)<1e-6
    actions=[]
    summary={}
    def inspect(m,test,cfg,q,v,f,tau):
        # SHA-256 of q,v up to the intervention and f,tau strictly before it.
        prefix=10*cut
        valid=prefix<len(q)
        assert abs(test.dt-.002)<1e-12 and m.nu==29
        summary.update(start=digest(q[0],v[0]),prefix=digest(q[:prefix+1],v[:prefix+1],f[:prefix],tau[:prefix]) if valid else '',
                    scene=digest(m.opt.gravity,m.body_mass,m.body_inertia,m.dof_damping,m.actuator_gainprm,
                                 m.actuator_biasprm,m.geom_friction,m.geom_size,m.geom_pos,m.geom_quat),
                    distance_x=float(q[-1,36]-q[0,36]), final_speed=float(np.linalg.norm(v[-1,35:38])),
                    final_height=float(q[-1,2]), initial_robot_speed=float(abs(v[0,:35]).max()))
    def hook(i,cmd):
        assert i==len(actions)
        if i>=cut:
            if mode=='zero':cmd=torch.zeros_like(cmd)

        actions.append(cmd.detach().cpu().numpy().copy().ravel())
        return cmd
    row=trial((str(weights),mass,rolling,0,reserve,0,branch,.55,0.,0.,192,shoe_mu),
              inspect,action_hook=hook)
    z=np.asarray(actions)
    if mode=='zero':assert np.count_nonzero(z[cut:])==0

    out=dict(intervention=mode,from_s=from_s,steps_50hz=len(z),actions=digest(z),**summary,**row)
    return out,z

def verify(rows):
    assert len(rows)==4
    for index,(mass,branch) in enumerate(((29.,1),(31.,0))):
        a,b=rows[2*index:2*index+2]
        for k in ['start','scene','motion','mass','branch','reserve','hull_facets','rolling_mm','shoe_mu','steps']:
            assert a[k]==b[k],k
        assert float(a['mass'])==mass and int(a['branch'])==branch
        assert a['intervention']=='zero' and float(a['from_s'])==0.
        assert b['intervention']=='closed'
        assert float(a['seconds'])<15.2 and str(a['task_ok'])=='False'
        assert float(b['seconds'])==90.1 and str(b['task_ok'])=='True'
        print(mass, float(a['seconds']), round(float(a['distance_x']),4),
              float(b['seconds']), round(float(b['distance_x']),4))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path,nargs='?')
    p.add_argument('--out',type=Path,default=Path('results/ablation.csv'))
    a=p.parse_args()
    if not a.weights:
        saved=Path(__file__).parent/'experiments'/'choice'/'ablation.csv'
        with saved.open() as f:verify(list(csv.DictReader(f)))
        return
    rows=[]
    for mass,branch in ((29.,1),(31.,0)):
        for mode in ('zero','closed'):
            row,_=compare(a.weights,mass,branch,.025,mode,0. if mode=='zero' else 15.2)
            rows.append(row)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    verify(rows)

if __name__=='__main__':main()
