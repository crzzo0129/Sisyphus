"""Independent STL, head-clearance and self-collision audit of saved trajectories.

A negative head gap on a headless trial is a paired geometric counterfactual:
retain the same body and sphere transforms and restore the original head STL.
Never simulate with an initial overlap. The sphere translation needed for first
head contact is solved by Newton iteration along the incline normal-to-person X.
"""
from drive import *
from surface import mesh_query,mesh_source

def onset(m,d,geom='head_link'):
    center=d.qpos[36:39].copy()
    for _ in range(8):
        gap,p,local=mesh_query(m,d,geom,center)
        if abs(gap)<1.e-8:break
        center[0]-=gap*max(R+gap,.1)/max(center[0]-p[0],.1)
    return center[0]-d.qpos[36],p,local

def inspect(name,step=.04,self_dt=.20):
    a=np.load(DYNAMIC/(name+'.npz'))
    plan=Plan(**json.loads(str(a['plan'])))
    active='chest_pad' if plan.vest else plan.contact_geom
    m,d,geometry=make(Case('back' if plan.direction<0 else 'chest',plan.angle,plan.mass,
                       plan.head,plan.vest,plan.pads,plan.contact_geom=='back_guard'),False)
    if 'head_link' not in mesh_source():raise ValueError('Missing original head STL')
    b=m.geom('ball').id
    query=['torso_link','logo_link','left_shoulder_roll_link','right_shoulder_roll_link']
    if plan.head:query.append('head_link')
    q,t=a['qpos'],a['t']
    dt=t[1]-t[0]
    stride=max(1,round(step/dt))
    selfstride=max(1,round(self_dt/(stride*dt)))
    values=[]
    smallest=(np.inf,'','',None)
    named=[]
    if plan.pads:
        for s in ('left','right'):
            named.extend([s+'_'+k for k in ('wrist_pitch_link','wrist_yaw_link','stem','palm')])
    for step_id,i in enumerate(range(0,len(q),stride)):
        d.qpos[:]=q[i]
        mj.mj_fwdPosition(m,d)
        if step_id%selfstride==0:
            r=self_clearance(m,d,geometry)[0]
            if r[0]<smallest[0]:smallest=(*r,float(t[i]))
        head,p,loc=mesh_query(m,d,'head_link')
        xyz=float(t[i])
        if step_id%8==0:
            on,_,hit=onset(m,d)
        else:
            on,hit=np.nan,np.full(3,np.nan)
        cf=np.zeros(6)
        g=mj.mj_geomDistance(m,d,m.geom(active).id,b,.5,cf)
        if active in mesh_source():
            actual,world,local=mesh_query(m,d,active)
        else:
            actual=g;world=cf[:3].copy()
            link=m.geom_bodyid[m.geom(active).id]
            local=d.xmat[link].reshape(3,3).T@(world-d.xpos[link])
        extra=[mj.mj_geomDistance(m,d,m.geom(n).id,b,.25,None) for n in query+named if n!=active]
        record=dict(t=xyz,mesh_gap=actual,hull_gap=g,mesh_lag=actual-g,head_gap=head,
                    first_dx=on,head_x=hit[0],head_y=hit[1],head_z=hit[2],adjacent=min(extra),
                    local_x=local[0],local_y=local[1],local_z=local[2])
        values.append(record)
    x={k:np.asarray([r[k] for r in values]) for k in values[0]}
    summary=dict(name=name,model_head=plan.head,active=active,samples=len(values),step_s=stride*dt,
                 min_other_gap_mm=1e3*x['adjacent'].min(),max_hull_error_mm=1e3*np.max(abs(x['mesh_lag'])),
                 active_mesh_gap_min_mm=1e3*x['mesh_gap'].min(),active_mesh_gap_max_mm=1e3*x['mesh_gap'].max(),
                 active_local_z_min_mm=1e3*x['local_z'].min(),active_local_z_max_mm=1e3*x['local_z'].max(),
                 head_gap_min_mm=1e3*x['head_gap'].min(),head_gap_max_mm=1e3*x['head_gap'].max(),
                 first_dx_median_mm=1e3*np.nanmedian(x['first_dx']),
                 first_head_point_local_mm=[1e3*np.nanmedian(x['head_'+i]) for i in ('x','y','z')],
                 self_sample_s=selfstride*stride*dt,min_self_mm=1e3*smallest[0],
                 closest_pair=list(smallest[1:3]),closest_time=smallest[3])
    (DYNAMIC/(name+'_geometry.json')).write_text(json.dumps(summary,indent=2))
    print(name,'self %.2f mm on %s, mesh lag %.2f mm, actual z %.1f to %.1f mm, head %.1f to %.1f mm' %(
        summary['min_self_mm'],smallest[1:3],summary['max_hull_error_mm'],summary['active_local_z_min_mm'],
        summary['active_local_z_max_mm'],summary['head_gap_min_mm'],summary['head_gap_max_mm']),flush=True)
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('names',nargs='+')
    ap.add_argument('--step',type=float,default=.04)
    ap.add_argument('--self',type=float,default=.20)
    args=ap.parse_args()
    for name in args.names:inspect(name,args.step,args.self)
