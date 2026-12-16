"""Per-physics-step pressure, point location, contacts and actuator saturation audit."""
from drive import *
from collections import defaultdict

def events(a):
    x=np.diff(np.r_[0,a,0].astype(np.int8))
    return list(zip(np.flatnonzero(x==1),np.flatnonzero(x==-1)))

def audit_contacts(name,save=True):
    m,d,a=replay(name,False)
    xb=m.geom('ball').id
    floor=m.geom('floor').id
    torso=m.body('torso_link').id
    nstep=len(a['t'])-1
    dt=m.opt.timestep
    cf=np.zeros(6)
    data=defaultdict(list)
    max_err=np.zeros(2)
    q=a['qpos'];v=a['qvel'];t=a['t']
    worst_power=0.;energy=0.
    for k,u in enumerate(a['ctrl'][:-1]):
        d.ctrl[:]=u
        mj.mj_step(m,d)
        max_err=np.maximum(max_err,[abs(d.qpos-q[k+1]).max(),abs(d.qvel-v[k+1]).max()])
        force=d.qfrc_actuator[6:35]
        power=force@v[k,6:35]
        worst_power=max(worst_power,power)
        energy+=power*dt
        for i,c in enumerate(d.contact):
            if c.efc_address<0:continue
            if xb not in (c.geom1,c.geom2):continue
            other=c.geom1 if c.geom2==xb else c.geom2
            if other==floor:continue
            key=m.geom(other).name
            if '_pad_' in key:key=key.split('_pad_')[0]+'_pads'
            mj.mj_contactForce(m,d,i,cf)
            loc=(c.pos-d.xpos[torso])@d.xmat[torso].reshape(3,3)
            data[key].append((k,cf[0],*loc,c.dist))
    result=dict(name=name,steps=nstep,dt=dt,max_q_err=max_err[0],max_v_err=max_err[1],
                peak_joint_power_sum_W=float(worst_power),net_joint_work_J=float(energy),contacts={})
    for key,group in data.items():
        z=np.asarray(group)
        ii=z[:,0].astype(int);f=np.zeros(nstep)
        np.add.at(f,ii,z[:,1])
        kept=z[z[:,1]>.03]
        if not len(kept):continue
        spans=events(f<=10.)
        result['contacts'][key]=dict(impulse_Ns=f.sum()*dt,mean_N=f.mean(),std_N=f.std(),pk_N=f.max(),p99_N=float(np.quantile(f,.99)),
            mean_delta_f_N=float(np.mean(abs(np.diff(f)))),above_10N=np.mean(f>10.),unload_events=len(spans),
            off_max_ms=max((j-i for i,j in spans),default=0)*1e3*dt,
            first_s=kept[0,0]*dt,last_s=kept[-1,0]*dt,local_min_mm=(kept[:,2:5].min(0)*1000.).tolist(),
            local_max_mm=(kept[:,2:5].max(0)*1000.).tolist(),mm_max_depth=-kept[:,-1].min()*1000.)
    rat=abs(a['torque'])/m.jnt_actfrcrange[1:30,1]
    longest=0.
    saturated={}
    for j,active in enumerate(rat.T>.999999):
        spans=events(active)
        if not spans:continue
        dur=max(j-i for i,j in spans)*dt
        longest=max(longest,dur)
        saturated[m.joint(j+1).name]={'steps':int(active.sum()),'longest_ms':1e3*dur,'first_s':spans[0][0]*dt,'last_s':spans[-1][1]*dt}
    result['torque_saturation']=saturated
    if save:(DYNAMIC/(name+'_contacts.json')).write_text(json.dumps(result,indent=2))
    print(name,'replay',max_err,'saturated',saturated,'net work J',round(energy,2))
    for key,r in result['contacts'].items():
        print(' ',key,'%.1fNs mean %.1f+/-%.1fN peak %.1fN above10 %.1f%% z[%.1f,%.1f]mm'%(r['impulse_Ns'],r['mean_N'],r['std_N'],r['pk_N'],100*r['above_10N'],r['local_min_mm'][2],r['local_max_mm'][2]),flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('names',nargs='+')
    for name in ap.parse_args().names:audit_contacts(name)
