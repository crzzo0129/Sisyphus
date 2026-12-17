"""Transfer a measured loaded turn to a 29-output residual policy.

Physical task and actuator limits come from the published turning controller.
By default only the sampled trajectory is used. The explicitly named
--balance-gain hybrid also uses the controller's feedback matrices.
Neither configuration applies a force to the root or the ball.
"""
from pathlib import Path
from dataclasses import replace
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
import argparse,json,hashlib
from .model import Scene,dims

def export(path,name):
    a=np.load(path)
    cert=json.loads(path.with_name(path.stem+'_verified.json').read_text())
    for key,h in cert['sha256'].items():
        assert hashlib.sha256(a[key].tobytes()).hexdigest()==h
    assert max(cert['replay_max_'+k+'_err'] for k in ('q','v','force'))<1.e-8
    plan=json.loads(str(a['task']))
    assert plan['dt']==.002 and plan['tick']==.02 and plan['shield'] and not plan['shoulder']
    n=len(a['ctrl'])
    assert n%10==0 and n+1==len(a['qpos'])
    np.testing.assert_array_equal(a['ctrl'],a['ctrl'][::10].repeat(10,0))
    assert np.max(abs(a['qvel'][0]))==0.
    q=a['qpos'][:-1:10].copy()
    v=a['qvel'][:-1:10].copy()
    control=a['ctrl'][::10]
    assert np.min((q[1:,3:7]*q[:-1,3:7]).sum(1))>.98
    # The sphere's absolute orientation has no effect on the task or control.
    # Keep the original to permit a trajectory-level diagnostic.
    names=list(a['names'])
    def force(keys):return a['pressure'][:,[names.index(k) for k in keys]].sum(1)
    palms=[force([side+'_pad_'+str(j) for j in range(9)]) for side in ('left','right')]
    chest=force(['chest_pad'])
    shoulders=force(['right_shoulder_roll_link','right_shoulder_yaw_link'])
    back=force(['back_guard'])
    np.testing.assert_allclose(a['pressure'].sum(1),sum(palms)+chest+shoulders+back,atol=1.e-7)
    loads=np.column_stack((*palms,chest+shoulders+back,a['foot'][:,:,2],chest,shoulders,back))
    assert loads[:,:3].sum(1).min()>10. and loads[:,3:5].sum(1).min()>10.
    loads=loads.reshape(-1,10,8).mean(1)
    meta=dict(mode='transfer',task='pivot',slope=plan['slope'],mass=plan['mass'],head=False,vest=True,
              period=.96,seconds=n*.002,teacher_hz=50,ctrl_hz=50,plant=plan,source=cert['sha256'])
    o=dict(meta=meta,q=q.tolist(),v=v.tolist(),u=control.tolist(),loads=loads.round(6).tolist())
    p=Path(__file__).with_name('cycle_'+name+'.json')
    p.write_text(json.dumps(o,separators=(',',':'))+'\n',encoding='utf8',newline='\n')
    print('Wrote',p.name,len(q),meta['seconds'],p.stat().st_size)

def task_for(cfg,cls):
    # Old public plants have no ball_tau parameter. The original 6 ms pair
    # remains unchanged when running the historical turn30 and long30 actors.
    params={k:v for k,v in cfg.pivot.items() if k not in ('ball_tau','ball_impedance') or k in cls.__dataclass_fields__}
    return replace(cls(**params),slope=cfg.slope,mass=cfg.mass)

def floor_parameters(m,sc,ball):
    tau=sc.pivot.get('ball_tau',.006)
    assert .004<=tau<=.05
    j,k=m.geom('floor').id,m.geom(ball).id
    idx=np.flatnonzero(((m.pair_geom1==j)&(m.pair_geom2==k))|((m.pair_geom1==k)&(m.pair_geom2==j)))
    assert len(idx)==1
    m.pair_solref[idx[0],0]=tau
    if 'ball_impedance' in sc.pivot:
        low,high,width=sc.pivot['ball_impedance']
        assert 0.<low<high<1. and 0.<width<=.01
        m.pair_solimp[idx[0],:3]=[low,high,width]

def build(cfg):
    """Keep the exact turning plant. Only rename the ball for common tools."""
    from brace.pivot.scene import Task,build_turn
    plant=cfg.pivot
    assert cfg.course is None and cfg.vest and not cfg.head and cfg.dt==.002
    assert cfg.radius==.72 and cfg.kappa==.4 and cfg.shoe_mu==.85 and cfg.ball_mu==.8
    assert cfg.hand_mu==plant['hand_mu'] and cfg.body_mu==plant['mu']
    ref=task_for(cfg,Task)
    xml,_=build_turn(ref)
    root=ET.fromstring(xml)
    root.find(".//body[@name='ball']").set('name','boulder')
    root.find(".//freejoint[@name='ball_joint']").set('name','boulder_free')
    root.find(".//geom[@name='ball']").set('name','stone')
    for p in root.findall('./contact/pair'):
        for k in ('geom1','geom2'):
            if p.get(k)=='ball':p.set(k,'stone')
        if {p.get('geom1'),p.get('geom2')}=={'floor','stone'} and cfg.rolling!=.015:
            values=np.fromstring(p.get('friction'),sep=' ')
            assert len(values)==5
            values[3:]=cfg.rolling
            p.set('friction',' '.join(map(str,values)))
    m=dims(mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode')))
    floor_parameters(m,cfg,'stone')
    assert m.neq==0 and not any(m.body_mocapid>=0) and m.opt.timestep==.002
    assert abs(m.body('boulder').mass[0]-cfg.mass)<1.e-6
    return m

def contact_score(env,i):
    """Match continuous support across palms, chest, shoulder and back."""
    import torch
    f=env.eng.gauge.force.clamp(0.,2000.)
    palms=f[:,:,:18].view(env.n,-1,2,9).sum(-1)
    measured=torch.cat((palms,f[:,:,19:21],f[:,:,18:19]),dim=2)
    mean=measured.mean(1)
    ref=env.loads[i]
    expected=torch.cat((ref[:,:2],ref[:,5:]),dim=1)
    load=measured.sum(2)
    err=(mean-expected)/52.
    share=(mean/(mean.sum(1,keepdim=True)+1.)-expected/(expected.sum(1,keepdim=True)+1.)).abs().sum(1)
    track=torch.exp(-err.square().sum(1))
    foot=f[:,:,22:24].sum(2)
    foot_match=((f[:,:,22:24].mean(1)-ref[:,3:5])/170.).square().sum(1)
    maintain=((23.-load.amin(1))/23.).clamp_min(0.)
    lost=((75.-foot.amin(1))/75.).clamp_min(0.)
    shock=(load.amax(1)/155.-1.).clamp(0.,3.)+(foot.amax(1)/685.-1.).clamp(0.,3.)
    slide=f[:,:,24:26].sum(2).mean(1)/(foot.mean(1)+1.)
    forbidden=f[:,:,21].amax(1).clamp(max=90.)
    return (1.3*track+.8*torch.exp(-1.9*share)+.58*torch.exp(-foot_match)
            -2.4*maintain-1.8*lost-.86*shock-.083*forbidden-env.cfg.contact_slip*slide.clamp(0.,.45))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('trajectory',type=Path)
    p.add_argument('--name',default='march30')
    args=p.parse_args()
    export(args.trajectory,args.name)
