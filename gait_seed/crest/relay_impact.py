"""Force pulse statistics and a contact-by-contact reconstruction at the peak."""
import numpy as np
import argparse,json
from relay_verify import open_case,mj,OUT

def quantiles(a):
    p=(0,1,25,50,75,90,95,99,99.5,99.9,100)
    return {str(q):float(r) for q,r in zip(p,np.percentile(a,p))}

def segments(x):
    dif=np.diff(np.r_[0,x,0].astype(int))
    return np.stack((np.flatnonzero(dif>0),np.flatnonzero(dif<0)),axis=1)

def pulses(y,dt):
    out={}
    for cutoff in (500,600,700,800,900,1000):
        spans=segments(y>cutoff)
        widths=np.diff(spans,axis=1).ravel()
        out[str(cutoff)]=dict(frames=int(widths.sum()),events=len(widths),
            max_width_ms=float(1000*dt*widths.max(initial=0)),
            excess_impulse_Ns=float(np.maximum(y-cutoff,0.).sum()*dt))
    return out

def details(m,s,sc,x,a,events):
    d=mj.MjData(m)
    q,v,u=x['qpos'],x['qvel'],x['ctrl']
    d.qpos[:]=q[0];d.qvel[:]=v[0];d.ctrl[:]=q[0,7:36];mj.mj_forward(m,d)
    ids={m.geom(k+'_foot').id:k for k in ('left','right')}
    floor={m.geom(k).id:k for k in s.faces}
    quantities={};cf=np.empty(6);J=np.empty((3,m.nv))
    obs=a['ground_N'][:,:2];times=a['t']
    for i in range(max(events)+1):
        mj.mj_forward(m,d);d.ctrl[:]=u[i];mj.mj_forward(m,d)
        if i in events:
            assert np.array_equal(q[i],d.qpos) and np.array_equal(v[i],d.qvel)
            row=dict(frame=i,t=float(times[i]),points=[],left_N=float(obs[i,0]),right_N=float(obs[i,1]))
            agg=np.zeros(2)
            for z,c in enumerate(d.contact):
                if c.geom1 in ids and c.geom2 in floor:foot,base,sign=c.geom1,c.geom2,-1.
                elif c.geom2 in ids and c.geom1 in floor:foot,base,sign=c.geom2,c.geom1,1.
                else:continue
                mj.mj_contactForce(m,d,z,cf)
                if cf[0]<1.e-8:continue
                mj.mj_jac(m,d,J,None,c.pos,m.geom_bodyid[foot])
                F=d.geom_xmat[foot].reshape(3,3)
                vel=J@d.qvel
                xyz=F.T@(c.pos-d.geom_xpos[foot])
                vn=float(vel@c.frame[:3]*sign)
                row['points'].append(dict(side=ids[foot],geometry=floor[base],xyz_foot_mm=(xyz*1.e3).tolist(),
                    normal_N=float(cf[0]),normal_velocity_m_s=vn,depth_mm=float(-1000.*c.dist)))
                agg[0 if ids[foot]=='left' else 1]+=cf[0]
            assert np.max(abs(agg-obs[i]))<1.e-8
            quantities[str(i)]=row
        mj.mj_step(m,d)
    return quantities

def evaluate(name):
    m,s,sc,meta,x=open_case(name)
    a=np.load(OUT/(name+'_audit.npz'))
    f=a['ground_N'][:,:2];t=a['t'];dt=sc.dt
    assert np.array_equal(f,x['sole_metrics'][:,:,0])
    active=a['grade_ball']>=5.
    assert active[0] and not active[-1] and np.all(np.diff(active.astype(int))<=0)
    n=int(active.sum())
    y=f[:n].sum(axis=1);tot=f.sum(axis=1);k=int(y.argmax())
    t0=meta['gait'][0]['start']+.5*meta['gait'][0]['ramp']
    st=meta['gait'][0]['step_t']
    phase=(t-t0)/(2.*st)
    peaks=[]
    stride=np.rint(2.*phase).astype(int)
    # Report one peak per nominal half-cycle using intervals centered on support exchange.
    for j in np.unique(stride[:n]):
        if j<1:continue
        z=np.flatnonzero(stride[:n]==j)
        i=int(z[y[z].argmax()])
        peaks.append(i)
    ranking=sorted(peaks,key=lambda i:-y[i])
    state={k1:x[k1] for k1 in ('w_foot','w_hand','chest_N','pad_N')}
    grades=a['contact_grade_deg']
    def event(i):
        return dict(frame=int(i),t=float(t[i]),pair_N=float(tot[i]),per_foot_N=f[i].tolist(),
             grade_ball=float(a['grade_ball'][i]),stance_grade=grades[i,:2].tolist(),
             phase=float(phase[i]%1.),foot_plan=state['w_foot'][i].tolist(),
             palm_N=state['pad_N'][i].sum(axis=1).tolist(),chest_N=float(state['chest_N'][i]))
    summary=dict(source=name,qhash=meta['qhash'],frames=n,dt=dt,
        loaded_pair_N=quantiles(y),loaded_single_max_N=quantiles(f[:n].max(axis=1)),
        loaded_half_cycle_peak_N=quantiles(y[peaks]),all_pair_N=quantiles(tot),steps=len(peaks),
        half_cycle_peaks=[event(i) for i in ranking],whole_peak=event(int(tot.argmax())),
        loaded_pair_thresholds_N=pulses(y,dt),loaded_single_max_thresholds_N=pulses(f[:n].max(axis=1),dt),
        maximum_mean_N_for_ms={str(ms):float(np.max(np.convolve(y,np.ones(l)/l,mode='valid')))
            for ms in (2,4,6,10,20,40,80,100) for l in [round(ms*.001/dt)]},
        loaded_frame_peak=event(k),peak_profile=[event(i) for i in range(max(0,k-10),min(len(t),k+11))],
        physical_details=details(m,s,sc,x,a,set(range(max(0,k-3),k+3))|set(ranking[:3])),
        description='Sum of local contact normals on both soles, not resultant magnitude or vertical force. '
            'Ball grade at least 5 deg. The last nominal half-cycle can be truncated. Width counts consecutive 2 ms samples. '
            'Peak profile includes both feet. Half-cycle peaks are centered on the planned exchange, not fitted to the actual landing time.')
    out=OUT/(name+'_impact.json')
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(name,summary['loaded_frame_peak'],summary['loaded_pair_N'],summary['loaded_half_cycle_peak_N'],flush=True)
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('names',nargs='+')
    for name in ap.parse_args().names:evaluate(name)
