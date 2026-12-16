"""Certify the sign of rolling effort at the measured planar hand contacts.

A three-dimensional contact transmits only a force. In the horizontal rolling
coordinate its effect is Q = F dot w with w = T + y cross r / R. For a unit
normal n directed into the sphere, the lower bound is
  Q/N >= n dot w - mu * || w - (n dot w) n ||.
This bound is exact for the isotropic circular cone. An inscribed pyramidal
approximation also lies inside it. It concerns only the observed contacts.
"""
from verify import open_case
from summit import *
import argparse

def analyze(tag):
    m,s,cfg,meta,x=open_case(tag)
    a=np.load(OUT/(tag+'_audit.npz'))
    log=json.loads((OUT/(tag+'_audit.json')).read_text(encoding='utf8'))
    if log['qpos_sha256']!=meta['qhash']:raise ValueError('Audit mismatch.')
    T=s.tangent;up=-m.opt.gravity/np.linalg.norm(m.opt.gravity)
    axle=np.cross(up,T);R=cfg.R
    assert abs(T@up)<1.e-8 and np.linalg.norm(axle-[0.,1.,0.])<1.e-8
    stone=m.geom('ball').id
    ids={m.geom(f'{side}_pad_{i}').id:(j,i) for j,side in enumerate(('left','right')) for i in range(9)}
    q=x['qpos'];t=x['t'];pad=x['pad_N'];W=a['sphere_wrench'][:,:2].sum(axis=1)
    actual=np.empty(len(t))
    b,c,d,e=q[:,39:43].T
    y=np.column_stack([2.*(c*d+b*e),1.-2.*(c*c+e*e),2.*(d*e-b*c)])
    actual=W[:,:3]@T+np.einsum('nk,nk->n',W[:,3:],y)/R
    active=(a['ball_station']>=s.end)&(pad.sum(axis=(1,2))>1.e-6)
    res=[];basis=[];measured=[];detail=[]
    state=mj.MjData(m)
    for i in np.flatnonzero(active):
        state.qpos[:]=q[i]
        mj.mj_fwdPosition(m,state)
        weights=np.zeros((2,9));counts=np.zeros((2,9))
        for point in state.contact:
            g,h=point.geom1,point.geom2
            if g==stone and h in ids:other=h;sign=-1.
            elif h==stone and g in ids:other=g;sign=1.
            else:continue
            if point.dim!=3:raise ValueError('Expected force-only hand contacts.')
            j,k=ids[other]
            counts[j,k]+=1
            N=pad[i,j,k]
            if N<=0.:continue
            n=point.frame[:3]*sign;mu=float(max(point.friction[0:2]))
            r=point.pos-q[i,36:39]
            w=T+np.cross(axle,r)/R
            normal=float(w@n);tangent=float(np.linalg.norm(w-normal*n))
            floor=normal-mu*tangent
            weights[j,k]=floor
            detail.append((t[i],float(j),float(k),N,float(T@r),float(up@r),normal,tangent,
                           floor,normal/max(1.e-12,tangent)))
        if np.any(counts[pad[i]>0.]!=1):raise ValueError('Ambiguous tile assignment.')
        act=float(actual[i]);pred=float(np.sum(pad[i]*weights))
        res.append(act-pred);basis.append(pred);measured.append(act)
    z=np.asarray(detail)
    info=dict(name=tag,qhash=meta['qhash'],measured_samples=int(active.sum()),measured_tile_contacts=len(z),
              start_s=float(z[0,0]),last_s=float(z[-1,0]),mu=cfg.mu_palm,
              min_Q_per_N=float(z[:,8].min()),mean_Q_bound_per_N=float(np.average(z[:,8],weights=z[:,3])),
              min_mu_needed_for_braking=float(z[:,9].min()),
              closest_fore_aft_to_center_m=float((-z[:,4]).min()),
              highest_contact_above_center_m=float(z[:,5].max()),
              observed_negative_Q_frames=int(np.sum(np.asarray(measured)<-1.e-7)),
              peak_violation_N=max(0.,-float(np.min(res))),
              min_effort_per_N_at_inward_radial_normal=float((-z[:,4]/R-cfg.mu_palm*(1.+z[:,5]/R)).min()),
              clean_2d_side_view_min_contact_angle_deg=90.-2.*math.degrees(math.atan(cfg.mu_palm)),
              actual_total_impulse_Ns=float(np.sum(measured)*cfg.dt),
              lower_bound_total_impulse_Ns=float(np.sum(basis)*cfg.dt),
              scope='All loaded palm tiles after the measured sphere reaches the level deck. Rolling effort sign does not by itself determine translational deceleration. No claim about other contact positions or other hands.')
    info['certified']=bool(info['min_Q_per_N']>0. and info['peak_violation_N']<1.e-6)
    (OUT/(tag+'_cone.json')).write_text(json.dumps(info,indent=2),encoding='utf8')
    np.savez_compressed(OUT/(tag+'_cone.npz'),samples=z,minimum_drive_N=np.asarray(basis),actual_drive_N=np.asarray(measured),
        columns=['time_s','hand','tile','normal_N','relative_forward_m','relative_up_m','normal_gain',
                 'tangential_gain','min_Q_per_N','min_mu_for_brake'])
    print(tag,info)
    return info

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+')
    for tag in p.parse_args().tags:analyze(tag)
