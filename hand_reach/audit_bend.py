"""Record the ACTUAL applied joint torque next to the raw actuator signal.

A MuJoCo position servo produces actuator_force. A joint's aggregate torque
can then be clipped by actuatorfrcrange. The original early-angle exporter
logged the former. Preserve the original, replay from zero without reading
any later states, and add the actual DOF actuation for independent checks.
"""
from transfer_check import *
from transfer_clearance import inspect

def actual_torque(name):
    where=folder/name
    target=folder/(name+'_actual')
    a=dict(np.load(where.with_suffix('.npz')))
    raw=where.with_suffix('.xml').read_bytes()
    source=json.loads(where.with_suffix('.json').read_text(encoding='utf8'))
    m=mj.MjModel.from_xml_string(raw.decode('utf8'))
    d=mj.MjData(m)
    d.qpos[:]=a['qpos'][0];d.qvel[:]=a['qvel'][0];d.ctrl[:]=a['qpos'][0,7:36]
    mj.mj_forward(m,d)
    actual=np.empty_like(a['tau'])
    for i,u in enumerate(a['ctrl']):
        if not np.array_equal(d.qpos,a['qpos'][i]) or not np.array_equal(d.qvel,a['qvel'][i]):
            raise RuntimeError(f'State mismatch at step {i}')
        mj.mj_forward(m,d)
        d.ctrl[:]=u
        mj.mj_step(m,d)
        if not np.array_equal(d.actuator_force,a['tau'][i]):
            raise RuntimeError(f'Raw actuator mismatch at step {i}')
        actual[i]=d.qfrc_actuator[6:35]
    delta=abs(a['tau']-actual)
    affected=np.argwhere(delta>0.)
    lo,hi=m.jnt_actfrcrange[1:30].T
    assert np.all(actual<=hi) and np.all(actual>=lo)
    assert np.array_equal(np.clip(a['tau'],lo,hi),actual)
    a['tau_unclipped']=a['tau']
    a['tau']=actual
    note=dict(raw=name,raw_quantity='d.actuator_force',recorded_quantity='d.qfrc_actuator[6:35]',
        clipped_axis_frames=int(len(affected)),peak_Nm=float(delta.max()),
        joints=sorted(set(m.joint(j+1).name for i,j in affected)),
        times=sorted(set(float(a['t'][i]) for i,j in affected)),
        states_and_raw_torques_bitwise_equal=True)
    source['torque_replay']=note
    target.with_suffix('.xml').write_bytes(raw)
    target.with_suffix('.json').write_text(json.dumps(source,indent=2),encoding='utf8')
    np.savez_compressed(target.with_suffix('.npz'),**a)
    print(name,note,flush=True)
    return target.name

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--paired')
    ap.add_argument('--clearance',action='store_true')
    args=ap.parse_args()
    target=actual_torque(args.name)
    anchor=None
    if args.paired:
        anchor=json.loads((folder/(args.paired+'.json')).read_text(encoding='utf8'))['summary']['touch']
    check_motion(target,anchor=anchor)
    if args.clearance:inspect(target)
