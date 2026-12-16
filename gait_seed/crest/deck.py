"""Check low-load full-body pose and walking candidates on a real flat floor."""
from summit import *
import argparse
from steep import designs,build
from walk import Walk,Gains,Walker,Controller
from scene import make as control_model

def flat_options():
    p=designs('waist17')[1]
    b=replace(p,grade=0.,cycles=10,px=-.018,pz=.698,pitch=.09,waist=.08,bx=1.16,hand_z=.82,
              speed=.17,fy=.078,feet_sway=1.4,sphere_sway=.001,foot_height=.018,finger_follow=.9,
              force_N=18.,low_force=-1.,x_wn=5.,y_wn=4.,y_weight=2.,lift=0.,traction=.7,
              diagonal=.58,yaw_mix=10.,phase_delay=.025,hand_ds=.15)
    return [b,replace(b,px=-.04),replace(b,px=.005),
            replace(b,pitch=.02,waist=.04,bx=1.13,px=-.01),
            replace(b,feet_sway=1.8),replace(b,feet_sway=1.),
            replace(b,hand_z=.75),replace(b,pitch=.17,waist=.14,bx=1.2,px=-.05),
            replace(b,px=-.076),replace(b,px=-.10),
            replace(b,px=-.076,feet_sway=1.05),replace(b,px=-.076,feet_sway=1.75),
            replace(b,pitch=.035,waist=.04,px=-.065,bx=1.15,feet_sway=1.1)]

def static():
    m=control_model(configuration(Hill(initial_deg=0.)))
    sc=configuration(Hill(initial_deg=0.))
    for i,p in enumerate(flat_options()):
        g=Walk(px=p.px,pz=p.pz,ang=p.pitch,waist=p.waist,bx=p.bx,hz=p.hand_z,hy=p.hand_y,fy=p.fy)
        ctl=Controller(m,sc,g,Gains(),Walker(g,sc))
        d=ctl.init()
        margin=np.minimum(d.qpos[7:36]-m.jnt_range[1:30,0],m.jnt_range[1:30,1]-d.qpos[7:36])
        print(i,'err',round(ctl.init_err,6),'com',np.round(d.subtree_com[m.body('pelvis').id],5),
              'min',round(margin.min(),4),m.joint(1+margin.argmin()).name, np.round(d.qpos[22:29],3))

def dynamic(tag,ids,time):
    with (OUT/(tag+'.jsonl')).open('x',encoding='utf8') as f:
        for i in ids:
            p=flat_options()[i]
            s=build(p,flat=True)
            s.ref.a.px=s.ref.b.px=s.ref.g.px=p.px
            s.est=s.ctl.init()
            s.qref0=s.qref1=s.ctl.qref.copy()
            s.d.qpos[:]=s.est.qpos;s.d.ctrl[:]=s.est.ctrl
            mj.mj_forward(s.m,s.d)
            trace=s.run(time if time>0 else None)
            r=s.save(None,trace)['results']
            q=trace['qpos']
            fz=trace['sole_metrics'][:,:,0].sum(axis=1)
            r.update(index=i,end_error_x=float(q[-1,36]-trace['bref'][-1,0]),
                    min_foot=float(fz.min()),root_y=float(abs(q[:,1]).max()),foot_peak=float(fz.max()))
            f.write(json.dumps(r)+'\n');f.flush()
            print(i,*[round(r[k],5) for k in ('duration_s','delta_x_m','end_error_x','min_foot','max_extra_N','limit_margin_rad','root_y','end_speed')],flush=True)
            np.savez_compressed(OUT/(tag+f'_{i}.npz'),**trace)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag');p.add_argument('--indices',nargs='+',type=int)
    p.add_argument('--time',type=float,default=0.)
    a=p.parse_args()
    if not a.tag:static()
    else:dynamic(a.tag,a.indices or range(len(flat_options())),a.time)
