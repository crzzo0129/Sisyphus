"""Match prefixes and record instability without comparing censored endpoints."""
from relay_verify import open_case,OUT,mj,np
from relay_full import get
import json,hashlib,argparse

def evaluate(tag,relay,controls):
    path=OUT/(tag+'.json')
    if path.exists():raise FileExistsError(path)
    reference=get(relay);cfg=reference['relay'];rb=reference['gait'][0]
    dt=reference['scene']['dt']
    begin=rb['start']+.5*rb['ramp']+2.*rb['step_t']*cfg['first']-.50
    k=round(begin/dt)
    assert abs(begin-k*dt)<1.e-7
    xml=(OUT/(relay+'_scene.xml')).read_bytes()
    cases={}
    arrays=['qpos','qvel','ctrl','tau','pad_N','sole_metrics','chest_N','w_foot',
            'w_hand','moment_cost','heel_toe_gap_m','pad_delta','sole_cap_N']
    prefix={}
    for name in [relay,*controls]:
        m,s,sc,meta,x=open_case(name)
        audit=get(name,'_audit')
        assert meta.get('palms_only',False)==(name!=relay)
        assert xml==(OUT/(name+'_scene.xml')).read_bytes()
        for key in ('relay','support','offsets','initial','preload','late_balance','gravity','scene','hill','gains'):
            if reference.get(key)!=meta.get(key):raise ValueError((name,key))
        assert meta['qhash']==audit['qpos_sha256']==hashlib.sha256(x['qpos'].tobytes()).hexdigest()
        assert audit['checks']['actual_replay'] and audit['checks']['no_external_support']
        test={key:hashlib.sha256(x[key][:k].tobytes()).hexdigest() for key in arrays}
        if not prefix:prefix=test
        assert prefix==test
        t=x['t'];q=x['qpos']
        assert t[k]>=begin-1.e-7 and t[k-1]<begin-1.e-7
        flags={}
        def first(label,mask):
            ix=np.flatnonzero(mask)
            if not len(ix):return
            i=int(ix[0])
            flags[label]=dict(time_s=float(t[i]),ball_x_m=float(q[i,36]),lateral_base_mm=float(1000.*q[i,1]))
        margin=np.minimum(q[:,7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-q[:,7:36])
        y=np.load(OUT/(name+'_audit.npz'))
        actual=y['hand_N'].sum(axis=1)+y['chest_N']
        first('other_contact',y['unplanned_N']>1.e-5)
        first('joint_limit',margin.min(axis=1)<=0.)
        first('base_over_80mm',abs(q[:,1])>.08)
        first('sphere_over_100mm',abs(q[:,37])>.10)
        first('below_10N_while_loaded',(y['grade_ball']>=5.)&(actual<10.))
        cases[name]=dict(reason=meta['reason'],audit_passed=audit['passed'],audit_failed=[k for k,b in audit['checks'].items() if not b],
            endpoint_s=audit['duration_s'],path_m=audit['progress_m'],peak_unintended_N=audit['unintended_N'],
            collision_pairs=meta['events'],min_joint_rad=audit['min_joint_rad'],max_gear_fraction=audit['maximum_torque_fraction'],
            terminal_angle_deg=audit['grade_terminal_deg'],peak_chest_N=audit['max_chest_measured_N'],
            palm_capture=meta.get('palm_capture',False),palms_only=meta.get('palms_only',False),qhash=meta['qhash'],flags=flags)
    report=dict(approach_interval=[0.,begin],shared_steps=k,same_scene=True,same_prefix_hashes=prefix,
        cases=cases,caveats=[
        'The exchange changes upper-body posture, motion and load allocation. The palm comparator keeps the hardware and stops using the chest control mode.',
        'The added lateral-capture comparator mirrors the exchange landing correction schedule while keeping its own palm targets.',
        'An unstable endpoint is censored. Endpoint times and path lengths are not matched speed or efficiency comparisons.',
        'Audit fields refer to the physics replay. Only completed trajectories with separate full validation count as successes.'])
    path.write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Identical approach',k,'steps',len(prefix),'arrays.',flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('relay');p.add_argument('controls',nargs='+')
    evaluate(**vars(p.parse_args()))
