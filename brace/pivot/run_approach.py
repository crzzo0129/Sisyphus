"""Approach, step and turn against a 14 degree downslope load.

Static kinematic offsets and wrench-based torque estimates change only the
29 nominal joint commands. No explicit load appears in the forward plant.
"""
from run_steep_turn import *
from turn_control import curve, smooth
from scene import Scene
import mujoco as mj

def stride(a,xy=(.019,-.005),t=(5.75,7.10,7.78,9.55),gain=1.,ff=1.,rot=0.,side=1):
    m=a.m;d=mj.MjData(m)
    delta=np.zeros((a.N,6))
    slot=slice(side*6+6,side*6+12)
    idx=a.feet[side]
    jp,jr=np.empty((3,41)),np.empty((3,41))
    profile=smooth((a.tim-t[0])/(t[1]-t[0]))*smooth((t[3]-a.tim)/(t[3]-t[2]))
    for i in np.flatnonzero(profile):
        d.qpos[:]=a.q[i];mj.mj_fwdPosition(m,d)
        loc=d.geom_xpos[idx]-.008*d.geom_xmat[idx].reshape(3,3)[:,2]
        mj.mj_jac(m,d,jp,jr,loc,m.geom_bodyid[idx])
        J=np.vstack([jp[:,slot],jr[:,slot]])
        delta[i]=profile[i]*np.linalg.solve(J,np.r_[xy,0.,0.,0.,rot])
    du=gain*np.einsum('ijk,ik->ij',a.K[:,:,slot],delta)
    du+=gain*np.einsum('ijk,ik->ij',a.K[:,:,slice(slot.start+41,slot.stop+41)],np.gradient(delta,a.step,axis=0))
    du[:,side*6:side*6+6]+=ff*delta
    return du

def desired(a,foot=1,window=(4.35,1.55),f=(0.,0.,-.1),both=0.):
    m=a.m;d=mj.MjData(m)
    du=np.zeros_like(a.u)
    jp,jr=np.empty((3,41)),np.empty((3,41))
    profile=pulse(a.tim,*window)
    for i in np.flatnonzero(profile):
        d.qpos[:]=a.q[i];mj.mj_fwdPosition(m,d)
        for leg,scale in [(foot,1.),(1-foot,both)]:
            if scale==0.:continue
            slot=slice(leg*6+6,leg*6+12)
            idx=a.feet[leg]
            loc=d.geom_xpos[idx]-.008*d.geom_xmat[idx].reshape(3,3)[:,2]
            mj.mj_jac(m,d,jp,jr,loc,m.geom_bodyid[idx])
            J=np.vstack([jp[:,slot],jr[:,slot]])
            tau=J.T@(np.r_[f,np.zeros(6-len(f))])
            du[i,leg*6:leg*6+6]=scale*profile[i]*tau/m.actuator_gainprm[leg*6:leg*6+6,0]
    return du
def curves_low(p,t,mo,initial=-.009,finish=-.011,lower=.00068,upper=.001,flex=.0):
    tm,q,u=curve(p,t,mo)
    h=(tm-mo.start)/mo.move
    q[:,37]=initial+(finish-initial)*smooth((h-.15)/.74)
    s=Scene(t,False)
    m=s.m;d=s.d
    g=m.geom('chest_pad').id
    half=m.geom('left_pad_4').id
    for k,z in enumerate(q):
        for it in range(3):
            s.forward(z)
            chest=s.gap(g);palm=s.gap(half)
            part=half if palm<chest else g
            depth=(lower if part==half else upper)
            if max(chest,palm)<.0009:depth*=.91
            gap,cp,n=s.closest(part)
            diff=(gap+depth)/max(n[0],.75)
            if it==0 and flex and part==g:
                mj.mj_jac(m,d,s.jp,None,cp,m.geom_bodyid[part])
                hh=n@s.jp[:,19:21]
                change=flex*diff*hh/(.007+hh@hh)
                z[20:22]+=change;u[k,13:15]+=change
            else:
                z[36]-=diff
                if abs(diff)<1e-7:break
    return tm,q,u

def steep_controller(case):
    t=Task(**case['task'])
    controllers=[]
    for stage in case['stages']:
        mo=Motion(**stage['motion'])
        mode=stage['mode']
        if mode=='rotation':
            gen=lambda p,task,motion:shell_curve(p,task,motion,**stage['projection'])
            a=StepControl(t,stage['knots'],mo,gen=gen).fit()
        elif mode=='exchange':
            gen=lambda p,task,motion:curves_low(p,task,motion,**stage['projection'])
            a=StepControl(t,stage['knots'],mo,gen=gen)
            a.v[:,39]=a.v[:,35]/R
            a.v[:,38]=-a.v[:,36]/R
            a.setkeys()
            a.fit()
        elif mode in ('palm','walk'):
            nodes=stage['ref']
            tm,q,u=(np.asarray(nodes[key]) for key in ['t','q','u'])
            if mode=='walk':
                a=control_from_nodes(t,tm,q,u,mo)
            else:
                gen=lambda p,task,motion:curves(tm,q,u,motion,task)
                a=StepControl(t,None,mo,gen=gen).fit()
        else:
            raise ValueError(mode)
        controllers.append(a)
    s=join(controllers)
    pos,vel=s.x0
    if np.any(vel):raise ValueError('Starting velocities must be zero')
    q=pos.copy()
    q[37]=case['initial_ball_y_m']
    s.x0=q,vel
    def apply(index,time,width,j,delta):
        start=s.cuts[index-1]*s.step if index else 0.
        s.u[:,j:j+len(delta)]+=pulse(s.tim-start,time,width)[:,None]*np.asarray(delta)
    changes=case['target_adjustments']
    # Arm targets at the torso turn, then a landing bias and waist target.
    for entry in changes[:2]:apply(*entry)
    cfg=case['stance']
    s.u+=stride(s,xy=cfg['right_swing_m'],gain=cfg['tracking'])
    apply(*changes[2])
    offset=s.cuts[1]*s.step
    pair=(cfg['center_s']+offset,cfg['half_width_s'])
    s.u+=desired(s,window=pair,f=(cfg['bias_N'],0.,0.),both=-1.)
    s.u+=stride(s,xy=cfg['left_swing_m'],t=(2.40,3.47,4.05,5.88),side=0,gain=cfg['tracking'])
    for entry in changes[3:]:apply(*entry)
    # The posture has stopped changing. Retain the same full-state feedback
    # for the last 1.4 s, including the final command of the hold.
    stop=s.cuts[2]
    begin=stop-cfg['hold_ticks']
    assert np.max(np.abs(s.q[begin:stop]-s.q[stop-1]))<1e-9
    assert np.max(np.abs(s.v[begin:stop]))<1e-9
    s.K[begin:stop]=s.K[begin]
    s.feed[begin:stop]=s.feed[begin]
    return s,[Servo(**case['landing'])]*len(controllers)

def reproduce_steep(key='approach14',geometry=True):
    case=load_case(key)
    name='run_'+key
    s,servo=steep_controller(case)
    r=s.trial(servo,name)
    report=certify(name,geometry=geometry)
    report['support']=summarize(name)
    report['torso_contacts']=torso_contacts(r)
    print('Contact transfer',report['torso_contacts'])
    roles=[stage['mode'] for stage in case['stages']]
    turn_end=s.cuts[roles.index('rotation')]*s.step
    if 'palm' in roles:
        report['transfer']=transfer_report(name,s.cuts[0]*s.step,turn_end)
    if 'walk' in roles:
        report['back_segment']=back_report(name,start=turn_end)
    if geometry:report['loaded_stl_pairs']=check(name)
    report['digest_match']={k:report['sha256'][k]==v for k,v in case['reference_sha256'].items()}
    print('Exact trajectory digests:',report['digest_match'])
    dump(OUT/(name+'_verified.json'),report)
    if report['external'] or report['replay_max_q_err']>1e-9 or report['replay_max_v_err']>1e-8 or report['replay_max_force_err']>1e-6:
        raise RuntimeError('External load or inconsistent replay')
    if r.rep['steps']!=r.rep['target'] or r.rep['low_load_fraction']>0. or r.rep['other_impulses_Ns']:
        raise RuntimeError('Incomplete motion, contact loss or extra impulse')
    permitted={'chest_pad','back_guard','right_shoulder_roll_link','right_shoulder_yaw_link'}
    if 'palm' in roles:permitted.update('left_pad_'+str(i) for i in range(9))
    if set(r.rep['impulses_Ns'])-permitted:
        raise RuntimeError('Unplanned load path')
    if r.rep['tau_ratio']>1.00001 or r.rep['min_joint_margin']<0. or report['torso_contacts']['minimum_support_N']<20.:
        raise RuntimeError('Torque, joint or support test failed')
    if r.rep['end_speed']>.005 or abs(r.rep['torso_deg'][-1]-180.)>6.:
        raise RuntimeError('Did not finish the turn and stop')
    if geometry:
        minimum=min([v[0] for v in report['self_gaps_mm']]+[14.])
        if minimum<case['clearance_threshold_mm'] or any(row['stl_contact_fraction']<1. for row in report['loaded_stl_pairs'].values()):
            raise RuntimeError('Self-clearance or original mesh check failed')
    if 'target_distance_mm' in case and r.rep['sphere_mm'][0]<case['target_distance_mm']:
        raise RuntimeError('Insufficient progress')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('case',nargs='?',default='approach14')
    parser.add_argument('--fast',action='store_true',help='omit mesh and separation probes')
    args=parser.parse_args()
    reproduce_steep(args.case,geometry=not args.fast)
