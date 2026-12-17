"""Measure push force, rolling drive and body support in a fixed slope frame.

The window is prescribed in elapsed seconds. No samples are removed. It
must lie on the upper straight for the *sphere*; the soles can be on a
different local grade. Report the ratio of mean components in a common
frame, not an inferred coefficient of available foot friction.
"""
from relay_verify import open_case,OUT,mj,np
from relay_full import get
import json,hashlib,argparse,math

def measure(name,start=19.78,stop=25.10):
    m,s,sc,meta,x=open_case(name)
    proof=get(name,'_validated')
    y=np.load(OUT/(name+'_audit.npz'))
    dt=float(m.opt.timestep)
    i=round(start/dt);j=round(stop/dt)
    t=x['t']
    assert abs(t[i]-start)<1.e-8 and abs(t[j]-stop)<1.e-8
    assert np.array_equal(t,y['t']) and proof['passed']
    assert proof['hashes']['qpos']==meta['qhash']==hashlib.sha256(x['qpos'].tobytes()).hexdigest()
    grade=s.g.high_deg
    assert np.max(abs(y['grade_ball'][i:j+1]-grade))<1.e-7
    T=s.tangents[s.pre];N=s.normals[s.pre]
    frame=np.column_stack([T,[0.,1.,0.],N])
    assert abs(T@m.opt.gravity+9.81*math.sin(math.radians(grade)))<1.e-8
    q=x['qpos'][i:j+1];v=x['qvel'][i:j+1];wrench=y['sphere_wrench'][i:j]
    w,b,c,d=q[:,39:43].T
    axis=np.column_stack([2.*(b*c+w*d),1.-2.*(b*b+d*d),2.*(c*d-w*b)])
    omega=np.sum(axis*v[:,38:41],axis=1)
    F=wrench[:,:,:3]@frame
    M=np.einsum('nki,ni->nk',wrench[:,:,3:],axis[:-1])
    Q=F[:,:,0]+M/sc.R
    push=F[:,[0,1,4]].sum(axis=1)
    f=x['F'][i:j];body=f[:,:2].sum(axis=1)@frame
    reaction=(f[:,2:].sum(axis=1)+x['F_chest_world'][i:j])@frame
    mismatch=float(np.max(abs(push+reaction)))
    assert mismatch<1.e-5
    g=m.opt.gravity@frame;duration=(j-i)*dt
    Mball=float(m.body('boulder').mass[0]);I=Mball*sc.kappa*sc.R**2
    owner=m.body('pelvis').id;Mrobot=float(m.body_subtreemass[owner])
    def comvel(k):
        st=mj.MjData(m);st.qpos[:]=q[k];st.qvel[:]=v[k]
        mj.mj_forward(m,st);mj.mj_subtreeVel(m,st)
        return st.subtree_linvel[owner]@frame
    ma=Mrobot*(comvel(-1)-comvel(0))/duration
    vball=v[:,35:38]@frame
    mom=Mball*vball[:,0]+I*omega/sc.R
    qerr=(mom[-1]-mom[0])/duration-Q.sum(axis=1).mean()-Mball*g[0]
    err=body.mean(axis=0)-push.mean(axis=0)+Mrobot*g-ma
    pads=x['pad_N'][i:j]
    totals=pads.sum(axis=2);active=totals>=15.
    den=np.maximum(1.e-12,np.sum(pads**2,axis=2))
    count=(totals**2/den)[active]
    sigma=y['pad_sigma'][i:j]
    fractions=pads/np.maximum(1.e-12,totals[:,:,None])
    strict=((fractions>=.10).sum(axis=2)>=3)&(sigma[:,:,0]>=.008)&(sigma[:,:,1]>=.010)
    assert count.size>0
    ground=body.mean(axis=0)
    normal=y['ground_N'][i:j,:2]
    a=y['contact_grade_deg'][i:j,:2]
    loaded=normal>5.
    return dict(name=name,qhash=meta['qhash'],interval_s=[start,stop],n=j-i,ball_mass_kg=Mball,
        robot_mass_kg=Mrobot,reference_grade_deg=grade,loaded_sole_grade_deg=[float(a[loaded].min()),float(a[loaded].max())],
        gravity_demand_N=float(-Mball*g[0]),mean_hand_drive_N=float(Q[:,:2].sum(axis=1).mean()),
        mean_chest_drive_N=float(Q[:,4].mean()),mean_ball_ground_drive_N=float(Q[:,2].mean()),
        mean_drive_N=float(Q[:,[0,1,4]].sum(axis=1).mean()),
        mean_direct_N=float(push[:,0].mean()),mean_moment_over_R_N=float(M[:,[0,1,4]].sum(axis=1).mean()/sc.R),
        mean_robot_on_sphere_slope_N=push.mean(axis=0).tolist(),mean_foot_reaction_slope_N=ground.tolist(),
        rate_of_sphere_rolling_momentum_N=float((mom[-1]-mom[0])/duration),
        rate_of_robot_linear_momentum_N=ma.tolist(),mean_robot_force_closure_error_N=err.tolist(),
        mean_ball_rolling_error_N=float(qerr),max_force_reciprocity_error_N=mismatch,
        simple_central_force_ratio=float((1.+Mball/Mrobot)*math.tan(math.radians(grade))),
        measured_uphill_over_normal=float(ground[0]/ground[2]),mean_speed_m_s=float(vball[:-1,0].mean()),
        pressure_tile_support_p05_p50_p95=np.percentile(count,[5.,50.,95.]).tolist(),
        single_tile_above_80pct_fraction=float(np.mean((pads.max(axis=2)[active]/totals[active])>.8)),
        loaded_palm_frames=int(count.size),broad_palm_fraction=float(y['broad'][i:j][active].mean()),
        strict_palm_fraction=float(strict[active].mean()),
        peak_foot_sum_N=float(normal.sum(axis=1).max()))

def evaluate(tag,names,start=19.78,stop=25.10):
    out=OUT/(tag+'.json')
    if out.exists():raise FileExistsError(out)
    rows=[measure(name,start,stop) for name in names]
    result=dict(notes=[
        'Vectors use the tangent, lateral and normal axes of the upper straight.',
        'All component means include the complete specified half-open interval.',
        'The simple ratio assumes a central push parallel to the incline, no acceleration or drag, and the same grade at the feet.',
        'The measured ratio is a ratio of mean force components, not a bound on instantaneous friction.',
        'Tile count is the reciprocal sum of squared fractions of that palm normal load on its nine tiles. Threshold 15 N per palm. It is not an area measurement.',
        'Both coverage fractions count loaded palm frames, not force. At least three tiles must each carry at least 10 percent of the load. Broad requires a minor-axis pressure spread of at least 6 mm. Strict requires minor/major spreads of at least 8/10 mm.',
        'Comparisons across payloads and different control recipes are descriptive.'],rows=rows)
    for row in rows:
        print(row['name'],row['mean_drive_N'],row['mean_robot_force_closure_error_N'],row['mean_ball_rolling_error_N'])
    out.write_text(json.dumps(result,indent=2),encoding='utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('names',nargs='+')
    p.add_argument('--start',type=float,default=19.78);p.add_argument('--stop',type=float,default=25.10)
    evaluate(**vars(p.parse_args()))
