"""Measure COM projection and sagittal moment balance in the matched pair.

Axes use a horizontal X toward the plateau, Y to the robot's left, and Z
opposite gravity. A forward trunk lean is positive. P is the centroid of
the true contact points weighted by vertical force. Finite differences
check the external moment about P, even when the feet are on different
facets. P is recomputed at each time and held fixed for that instant.
"""
from relay_verify import open_case,mj,OUT
from relay_full import get
import numpy as np
import hashlib,json,argparse
from pathlib import Path

def describe(a):
    x=np.asarray(a)
    return dict(mean=float(np.mean(x)),p05=float(np.percentile(x,5)),
                median=float(np.median(x)),p95=float(np.percentile(x,95)),
                rms=float(np.sqrt(np.mean(x*x))),min=float(np.min(x)),max=float(np.max(x)))

def replay(name,windows,callback=None):
    m,s,sc,cfg,x=open_case(name)
    check=get(name,'_validated')
    assert check['passed'] and check['hashes']['qpos']==cfg['qhash']
    q=x['qpos'];v=x['qvel'];u=x['ctrl'];t=x['t'];dt=sc.dt
    assert hashlib.sha256(q.tobytes()).hexdigest()==check['hashes']['qpos']
    assert hashlib.sha256(u.tobytes()).hexdigest()==check['hashes']['ctrl']
    last=len(q);dt=sc.dt
    bands={label:(round(a/dt),round(b/dt)) for label,(a,b) in windows.items()}
    use=np.zeros(last+1,dtype=bool)
    for i,j in bands.values():
        assert 0<=i<j<=last
        use[i:j+1]=True
    rb=m.body('pelvis').id
    torso=m.body('torso_link').id
    weight=float(m.body_subtreemass[rb]*np.linalg.norm(m.opt.gravity))
    mass=float(m.body_subtreemass[rb])
    assert abs(mass+m.body('boulder').mass[0]-m.body_mass.sum())<1.e-7
    ez=-m.opt.gravity/np.linalg.norm(m.opt.gravity);ex=s.tangent;ey=np.cross(ez,ex)
    A=np.array([ex,ey,ez]);assert np.allclose(A@A.T,np.eye(3),atol=1.e-9)
    ball=m.geom('ball').id
    chest=m.geom('chest_pad').id
    pads={m.geom(f'{side}_pad_{i}').id for side in ('left','right') for i in range(9)}
    floor={m.geom(surface).id for surface in s.faces}
    feet=[m.geom(k+'_foot').id for k in ('left','right')]
    footN=x['sole_metrics'][:,:,0];upperN=x['pad_N'].sum(axis=(1,2))+x['chest_N']
    d=mj.MjData(m);w=np.zeros(6)
    d.qpos[:]=q[0];d.qvel[:]=v[0];d.ctrl[:]=q[0,7:36];mj.mj_forward(m,d)
    values=np.full((last+1,25),np.nan)
    mismatch=0.
    for i in range(last+1):
        if i<last:
            if not (np.array_equal(q[i],d.qpos) and np.array_equal(v[i],d.qvel)):
                raise AssertionError('State mismatch at '+str(i))
            mj.mj_forward(m,d);d.ctrl[:]=u[i];mj.mj_forward(m,d)
        else:mj.mj_forward(m,d)
        if use[i]:
            mj.mj_subtreeVel(m,d)
            c=A@d.subtree_com[rb];vc=A@d.subtree_linvel[rb];h=float(ey@d.subtree_angmom[rb])
            pp=np.zeros(3);foot=np.zeros(2);upper=0.;over=0.
            sys=[]
            for j,contact in enumerate(d.contact):
                a,b=contact.geom1,contact.geom2
                if a in floor and b in feet:part=0;sign=1.;k=feet.index(b)
                elif b in floor and a in feet:part=0;sign=-1.;k=feet.index(a)
                elif a==ball and b not in floor:part=2 if b==chest else 1;sign=1.;k=-1
                elif b==ball and a not in floor:part=2 if a==chest else 1;sign=-1.;k=-1
                else:continue
                mj.mj_contactForce(m,d,j,w)
                if w[0]<1.e-8:continue
                if part==1:assert (b if a==ball else a) in pads
                rot=A@contact.frame.reshape(3,3).T
                F=sign*(rot@w[:3]);tau_y=sign*(rot[1]@w[3:]);point=A@contact.pos
                if part==0:
                    assert F[2]>-1.e-6
                    foot[k]+=w[0];pp+=point*F[2];over+=F[2]
                else:upper+=w[0]
                sys.append((part,point,F,tau_y))
            assert over>1.
            p=pp/over
            if i<last:
                mismatch=max(mismatch,float(np.max(abs(foot-footN[i]))),float(abs(upper-upperN[i])))
            mom=np.zeros(3);force=np.zeros(3);robot_push=0.
            for part,pt,F,tau_y in sys:
                r=pt-p
                mom[part]+=r[2]*F[0]-r[0]*F[2]+tau_y
                force+=F
                if part:robot_push-=F[0]
            toe=[];heel=[];center=[]
            for k in range(2):
                if foot[k]<=5.:continue
                g=feet[k]
                u0=ex@d.geom_xpos[g];ax=ex@d.geom_xmat[g].reshape(3,3)
                bottom=u0-m.geom_size[g,2]*ax[2]
                half=abs(ax[:2])@m.geom_size[g,:2]
                toe.append(bottom+half);heel.append(bottom-half);center.append((bottom,foot[k]))
            assert len(toe)>0
            center_x=sum(a*b for a,b in center)/sum(b for a,b in center)
            upper_z=A@d.xmat[torso].reshape(3,3)[:,2]
            ang=float(np.degrees(np.arctan2(upper_z[0],upper_z[2])))
            dx=c[0]-p[0];dz=c[2]-p[2];lean=float(np.degrees(np.arctan2(dx,dz)))
            values[i]=np.r_[c,vc,h,p,dx,dz,c[0]-max(toe),c[0]-min(heel),c[0]-center_x,
                           mom,force,robot_push,ang,lean,over]
        if i<last:mj.mj_step(m,d)
    assert mismatch<1.e-4
    # Optional rendering hook. Rows include both endpoints of each requested
    # interval; the final row is one integration step after the last command.
    # Outside the requested intervals the measurement rows remain NaN.
    if callback is not None:callback(values)
    result={}
    for label,(i,j) in bands.items():
        z=values[i:j];zp=values[i+1:j+1];dt=sc.dt
        assert np.all(np.isfinite(z)) and np.all(np.isfinite(zp))
        dx=z[:,10];dz=z[:,11]
        mom=z[:,15:18];gravity=weight*dx
        f=z[:,18:21];force=f+np.array([0.,0.,-weight])
        ext=mom.sum(axis=1)+gravity
        dv=(zp[:,3:6]-z[:,3:6])/dt
        dH=(zp[:,6]-z[:,6])/dt
        rate=dH+mass*(dz*dv[:,0]-dx*dv[:,2])
        err=ext-rate
        a=dict(start_s=i*dt,stop_exclusive_s=j*dt,frames=j-i,
            body_pitch_deg=describe(z[:,22]),com_pitch_deg=describe(z[:,23]),
            ahead_of_vertical_center_mm=describe(1.e3*dx),ahead_of_leading_sole_mm=describe(1.e3*z[:,12]),
            ahead_of_weighted_sole_center_mm=describe(1.e3*z[:,14]),
            anterior_to_sole_fraction=float(np.mean(z[:,12]>0.)),
            posterior_to_sole_fraction=float(np.mean(z[:,13]<0.)),
            anterior_to_vertical_center_fraction=float(np.mean(dx>0.)),
            weight_moment_Nm=describe(gravity),ground_about_center_Nm=describe(mom[:,0]),
            hand_reaction_Nm=describe(mom[:,1]),chest_reaction_Nm=describe(mom[:,2]),
            ball_reaction_Nm=describe(mom[:,1]+mom[:,2]),
            equivalent_static_lead_from_ball_mm=describe(-1.e3*(mom[:,1]+mom[:,2])/weight),
            push_horizontal_N=describe(z[:,21]),ground_vertical_N=describe(z[:,24]),
            moment_sum_Nm=describe(ext),moment_rate_fd_Nm=describe(rate),moment_residual_Nm=describe(err),
            force_residual_N=describe(np.linalg.norm(force-mass*dv,axis=1)))
        result[label]=a
        print(name,label,'dx mm %.1f toe mm %.1f fwd %.2f M %.1f ball %.1f foot %.1f err %.3f'%(
            1000.*dx.mean(),1000.*z[:,12].mean(),np.mean(z[:,12]>0.),gravity.mean(),
            np.mean(mom[:,1]+mom[:,2]),mom[:,0].mean(),np.sqrt(np.mean(err*err))),flush=True)
    return dict(name=name,qhash=cfg['qhash'],mass_kg=mass,weight_N=weight,axes=A.tolist(),state_steps=last,
                contact_replay_peak_error_N=mismatch,windows=result)

def examine(tag,pair):
    out=OUT/(tag+'.json')
    if out.exists():raise FileExistsError(out.name)
    ref=get(pair)
    assert ref['cycles']==7 and all(ref['same_history'].values())
    window=(ref['relay']['start_s'],ref['relay']['stop_exclusive_s'])
    results={}
    for k in ('control','relay'):
        source=ref[k]['trace'];total=get(source,'_validated')['elapsed']
        windows=dict(approach=(3.06,8.38),grade=window,terminal=(total-2.,total))
        info=replay(source,windows)
        assert info['qhash']==ref[k]['qhash']
        results[k]=info
    assert results['relay']['windows']['approach']==results['control']['windows']['approach']
    data=dict(pair=pair,runs=results,description=(
        'Horizontal X points toward the plateau. Z is opposite gravity. P is the force-vertical weighted '
        'centroid of physical foot contacts. Gravity contributes +W*(Cx-Px) to the sagittal moment. '
        'The leading edge is the largest X among sole box bottom corners of feet with >5 N normal force. '
        'Positive COM offset means the gravity projection is ahead. Forward finite differences of body '
        'COM velocity and subtree angular momentum provide an independent numerical dynamic check. '
        'Moments include both contact force and contact couples. The finite-difference residual is retained.'))
    out.write_text(json.dumps(data,indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('pair')
    examine(**vars(p.parse_args()))
