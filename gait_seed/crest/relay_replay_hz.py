"""What can be replayed from the exported labels without any feedback?"""
from relay_verify import open_case,OUT,mj,make
import argparse,json
import numpy as np

def evaluate(name):
    m,s,sc,meta,trace=open_case(name)
    old=make(s,sc)
    ref=np.load(OUT/(name+'_reference_50hz.npz'))
    header=json.loads(ref['meta'].item())
    assert header['qhash']==meta['qhash']
    h=header['stride']
    compare={key:bool(np.array_equal(getattr(m,key),getattr(old,key))) for key in (
        'body_ipos','body_iquat','body_inertia','body_mass','jnt_actfrcrange','jnt_range',
        'actuator_gainprm','actuator_ctrlrange','dof_damping','dof_armature','dof_frictionloss')}
    assert all(compare.values())
    def geoms(model):
        idx=model.body('torso_link').id
        return [model.geom(i).name for i in np.flatnonzero(model.geom_bodyid==idx)]
    torso=m.body('torso_link')
    ablation=dict(equal_to_headed=compare,headless_torso_geoms=geoms(m),headed_torso_geoms=geoms(old),
          robot_mass_kg=float(m.body_mass.sum()-m.body_mass[m.geom('ball').bodyid[0]]),
          torso_mass_kg=float(torso.mass[0]),torso_principal_inertia_kg_m2=torso.inertia.tolist(),
          torso_body_frame_com_m=torso.ipos.tolist())
    q=trace['qpos'];v=trace['qvel']
    assert np.array_equal(ref['qpos'],q[::h]) and np.array_equal(ref['qvel'],v[::h])
    seq=ref['ctrl_substeps'].reshape((-1,m.nu))
    assert np.array_equal(seq,trace['ctrl'])
    cases={'ctrl_substeps':seq,
           'ctrl_first':np.repeat(ref['ctrl_first'],h,axis=0),
           'ctrl_mean':np.repeat(ref['ctrl_mean'],h,axis=0)}
    rows={}
    for label,u in cases.items():
        d=mj.MjData(m)
        d.qpos[:]=ref['qpos'][0];d.qvel[:]=ref['qvel'][0]
        d.ctrl[:]=d.qpos[7:36]
        mj.mj_forward(m,d)
        result=dict(first_base_error_1cm_s=None,first_base_error_5cm_s=None,
             first_base_error_20cm_s=None,peak_qpos_difference=0.,peak_qvel_difference=0.)
        for i,action in enumerate(u):
            result['peak_qpos_difference']=max(result['peak_qpos_difference'],float(np.max(abs(d.qpos-q[i]))))
            result['peak_qvel_difference']=max(result['peak_qvel_difference'],float(np.max(abs(d.qvel-v[i]))))
            base=np.linalg.norm(d.qpos[:3]-q[i,:3])
            for dist in (1,5,20):
                k=f'first_base_error_{dist}cm_s'
                if base>.01*dist and result[k] is None:result[k]=i*sc.dt
            if base>.2:break
            mj.mj_forward(m,d);d.ctrl[:]=action
            mj.mj_forward(m,d);mj.mj_step(m,d)
        result['states_compared']=i+1
        rows[label]=result
        print(name,label,result,flush=True)
    assert rows['ctrl_substeps']['peak_qpos_difference']<1.e-7 and rows['ctrl_substeps']['peak_qvel_difference']<1.e-7
    assert rows['ctrl_substeps']['states_compared']==len(q)
    report=dict(qhash=meta['qhash'],model_ablation=ablation,open_loop=rows,description=(
        'No feedback and no state restoration. Replay from the exact initial state. '
        'Terminate when pelvis position error exceeds 20 cm. This tests command compression, '
        'not whether a closed-loop 50 Hz policy could learn the task.'))
    out=OUT/(name+'_hz.json')
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');a=p.parse_args()
    evaluate(a.name)
