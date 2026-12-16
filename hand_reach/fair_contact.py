"""Pressure footprint, contact velocity and force for the extended hill trials.

Repeated MuJoCo integration from the shared decision state. Contact points and
normal loads come directly from mj_contactForce and d.contact. Loaded areas
are a count of force-distribution zones, not pressure in physical pascals.
"""
import argparse,json
from pathlib import Path
import numpy as np
import fair_push as F
from fair_summary import write_csv
from height_contact import Test,combine,zones
C=F.C
mj=C.mj
DEST=F.ROOT/'pressure'
def inspect(test,file,mode):
    meta=F.read(file);z=meta['branches'][mode];ca=meta['cap_Nm']
    assert meta['shared_state_sha256']==F.SHARED==C.digest(test.state)
    m=test.m;d=mj.MjData(m)
    C.physical_cap(m,25);C.verify_state(m,d,test.state)
    with np.load(F.trace(file,mode)) as src:a={k:src[k] for k in C.FIELDS}
    t=a['t'];n=len(t);event=meta['lead_ms']//2
    assert np.allclose(t,F.GATE+np.arange(n)*F.DT,rtol=0.,atol=1.e-9)
    normal=np.zeros((n,5))
    drive=np.zeros((n,3));transfer=np.zeros_like(drive);loss=np.zeros_like(drive)
    x_axis=np.array([test.dir[2],0.,-test.dir[0]])
    vel=np.zeros_like(normal)
    pn=np.zeros((n,2,9))
    points=np.zeros((n,2,9,2))
    align=np.zeros((n,2))
    pheight=np.zeros((n,2))
    lever=np.zeros((n,2))
    jac=np.zeros((3,m.nv));cf=np.empty(6)
    err=np.zeros(4)
    for i in range(n):
        if i==event:C.physical_cap(m,ca)
        err[0]=max(err[0],float(abs(d.qpos-a['qpos'][i]).max()))
        err[1]=max(err[1],float(abs(d.qvel-a['qvel'][i]).max()))
        mj.mj_forward(m,d)
        d.ctrl[:]=a['ctrl'][i]
        ball=d.qpos[36:39].copy()
        for h,site in enumerate(test.sites):
            dy=ball-d.site_xpos[site]
            sim=dy@d.site_xmat[site].reshape(3,3)[:,0]/np.linalg.norm(dy)
            align[i,h]=np.rad2deg(np.arccos(np.clip(sim,-1.,1.)))
        mj.mj_step(m,d)
        err[2]=max(err[2],float(abs(d.qfrc_actuator[6:35]-a['tau'][i]).max()))
        for j,hit in enumerate(d.contact):
            l,r=int(hit.geom1),int(hit.geom2)
            if test.ball in (l,r):
                other=l if r==test.ball else r
                if other in test.palm:h,k=test.palm[other]
                elif other==test.chest:h=2
                else:continue
            elif l in test.foot or r in test.foot:
                other=l if l in test.foot else r
                h=3+test.foot[other]
            else:continue
            mj.mj_contactForce(m,d,j,cf)
            if cf[0]<=1.e-9:continue
            normal[i,h]+=cf[0]
            frame=hit.frame.reshape(3,3)
            dv=np.zeros(3);ball_speed=None
            for geom,sgn in ((l,1.),(r,-1.)):
                body=m.geom_bodyid[geom]
                if body==0:continue
                mj.mj_jac(m,d,jac,None,hit.pos,body)
                point_vel=jac@a['qvel'][i]
                dv+=sgn*point_vel
                if geom==test.ball:ball_speed=point_vel
            vel[i,h]+=cf[0]*np.linalg.norm(frame[1:]@dv)
            if h<3:
                # Wrench on the ball. x + pitch/R is the generalized force
                # for an ideal uphill rolling displacement. For physical
                # power use the actual velocity of the ball material point.
                factor=1. if r==test.ball else -1.
                ball_force=(factor*cf[:3])@frame
                dr=hit.pos-ball
                moment_y=dr[2]*ball_force[0]-dr[0]*ball_force[2]+factor*(cf[3:]@frame[:,1])
                drive[i,h]+=ball_force@x_axis+moment_y/test.radius
                assert np.max(np.abs(cf[3:]))<1.e-8
                transfer[i,h]+=ball_force@ball_speed
                loss[i,h]+=cf[1:3]@(frame[1:]@dv)
            if h<2:
                site=test.sites[h]
                loc=(hit.pos-d.site_xpos[site])@d.site_xmat[site].reshape(3,3)[:,1:]
                pn[i,h,k]+=cf[0]
                points[i,h,k]+=loc*cf[0]
                pheight[i,h]+=cf[0]*(test.radius+(hit.pos-ball)@test.dir)
                jnt=test.shoulder[h];sgn=1. if r==other else -1.
                fr=(sgn*cf[:3])@frame
                x,y,zz=hit.pos-d.xanchor[jnt]
                tx,ty,tz=fr
                torque=sgn*(cf[3:]@frame)+np.array([y*tz-zz*ty,zz*tx-x*tz,x*ty-y*tx])
                lever[i,h]+=torque@d.xaxis[jnt]
    err[3]=float(np.max(abs(normal-a['N'][:,:5])))
    assert max(err)<1.e-7,err
    points/=np.maximum(pn[:,:,:,None],1.e-12)
    frac=pn/np.maximum(normal[:,:2,None],1.e-12)
    delta=points-(points*frac[:,:,:,None]).sum(axis=2,keepdims=True)
    cov=(delta*frac[:,:,:,None]).swapaxes(-1,-2)@delta
    spread=1000.*np.sqrt(np.maximum(0.,np.linalg.eigvalsh(cov)))
    pooled,pp,_=combine(pn,points)
    assert abs(normal[:,:2]-pooled.sum(axis=2)).max()<1.e-7
    frac=zones(pooled,pp)/np.maximum(normal[:,:2,None],1.e-12)
    spatial=(spread[:,:,0]>=8.)&(spread[:,:,1]>=10.)
    broad=spatial&((frac>=.1).sum(axis=2)>=3)
    single=frac.max(axis=2)>.8
    def measure(start,end):
        take=(t>=start-1.e-9)&(t<end-1.e-9)
        if not take.any():return None
        palms=normal[take,:2];power=palms.sum();chest=normal[take,2]
        avg=lambda x:float((x[take]*palms).sum()/max(power,1.e-12))
        total=drive[take].sum()
        result=dict(start_s=start,end_s=end,
            effective_uphill_force_N=float(total/take.sum()),
            effective_chest_pct=float(100.*drive[take,2].sum()/total) if total>1.e-6 else None,
            palm_work_on_ball_J=float(F.DT*transfer[take,:2].sum()),chest_work_on_ball_J=float(F.DT*transfer[take,2].sum()),
            friction_loss_palm_J=float(F.DT*loss[take,:2].sum()),friction_loss_chest_J=float(F.DT*loss[take,2].sum()),
            mean_palm_N=float(palms.sum(axis=1).mean()),
            mean_chest_N=float(chest.mean()),chest_impulse_pct=float(100.*chest.sum()/(power+chest.sum())),
            paired_palm_pct=100.*float((palms.min(axis=1)>=10.).mean()),
            max_palm_N=float(palms.max()),max_chest_N=float(chest.max()),
            max_individual_zone_N=float(pn[take].max()),min_upper_N=float(normal[take,:3].sum(axis=1).min()),
            palm_z_mm=1000.*float(pheight[take].sum()/max(power,1.e-12)),
            shoulder_pitch_lever_mm=1000.*float(abs(lever[take]).sum()/max(power,1.e-12)),
            angle_deg=avg(align),angle_gt_3deg_pct=100.*avg(align>3.),
            broad_impulse_pct=100.*avg(broad),single_zone_pct=100.*avg(single),
            short_axis_mm=avg(spread[:,:,0]),long_axis_mm=avg(spread[:,:,1]),
            palm_slip_mps=float(vel[take,:2].sum()/max(power,1.e-12)),
            chest_slip_mps=float(vel[take,2].sum()/chest.sum()) if chest.sum()>1.e-6 else None,
            foot_slip_mps=float(vel[take,3:].sum()/normal[take,3:].sum()),
            peak_wrist_py_Nm=float(abs(a['tau'][take][:,[20,21,27,28]]).max()),
            peak_shoulder_Nm=float(abs(a['tau'][take][:,C.IDX]).max()),
            peak_elbow_Nm=float(abs(a['tau'][take][:,[18,25]]).max()))
        return result
    when=lambda mm:z['heights'][mm]['energy']['end_s']
    key={'pre':(F.GATE,28.52),'cruise':(28.52,41.44),'first8':(28.52,34.60),
         'to50':(F.GATE,when('500')),'rise35to50':(when('350'),when('500')),'tail':(F.DURATION-F.HOLD,F.DURATION)}
    return dict(trial=file.stem,mode=mode,cap_Nm=ca,lead_ms=meta['lead_ms'],policy=meta['policy'],
        replay_errors=err.tolist(),state_hash=z['state_hash'],status=z['status'],strict=z['strict'],phases={k:measure(*v) for k,v in key.items()})

def chosen(ledger):
    take=set()
    for r in ledger['rows']:
        if r['lead_ms']!=4324:continue
        if ((r['cap_Nm']==7 and r['policy'] in ('gentle_hi','late_hold','lean')) or
            (r['cap_Nm']==6 and r['policy'] in ('clip','late_hold'))):
            take.add((r['trial'],r['mode']))
    for item in ledger['choices']:
        if item['height_mm']!=500 or item['subset'] not in ('all','physical_planner'):continue
        for m in F.MODES:
            for key in ('least_work','least_shoulder'):
                winner=item[m][key]
                if winner:take.add((winner['trial'],m))
    return take

def run(all_pass,partial,skip,cache_shard=None):
    suffix='fair_partial' if partial else 'fair_summary'
    ledger=F.read(F.ROOT/(suffix+'.json'))
    selected=chosen(ledger);test=Test();DEST.mkdir(exist_ok=True)
    items=[];table=[]
    if cache_shard is not None:
        i,count=cache_shard
        assert 0<=i<count
    pending=-1
    for r in ledger['rows']:
        key=r['trial'],r['mode']
        # Preserve two clean-arrival, failed-hold controls at the main
        # warning interval. Their status is explicit in both result files.
        diagnostic=(r['mode']=='hands' and r['cap_Nm']==7 and r['lead_ms']==4324
                    and r['policy'] in ('warn','warn_last') and r['clean_500']
                    and abs(r['duration_s']-F.DURATION)<1.e-7)
        if not diagnostic and (not r['passed_500'] or (not all_pass and key not in selected)):continue
        pending+=1
        if cache_shard is not None and pending%count!=i:continue
        file=F.ROOT/(key[0]+'.json')
        path=DEST/('_'.join(key)+'.json')
        if skip and path.is_file() and F.read(path)['state_hash']==r['qhash']:packet=F.read(path)
        else:
            packet=inspect(test,file,key[1])
            F.dump(path,packet)
        items.append(packet)
        for phase,fields in packet['phases'].items():
            row={k:v for k,v in packet.items() if k not in ('phases','replay_errors')}
            row.update(phase=phase,**fields);table.append(row)
        e=packet['phases']['rise35to50']
        print(*key,'broad %.2f %% slip %.3f m/s lever %.1f mm chest %.1f %%'%(
            e['broad_impulse_pct'],e['palm_slip_mps'],e['shoulder_pitch_lever_mm'],e['chest_impulse_pct']),flush=True)
    if table and cache_shard is None:
        tag='pressure_partial' if partial else 'pressure'
        F.dump(F.ROOT/(tag+'.json'),items);write_csv(F.ROOT/(tag+'.csv'),table)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--all-pass',action='store_true')
    ap.add_argument('--partial',action='store_true')
    ap.add_argument('--skip-existing',action='store_true')
    ap.add_argument('--cache-shard',nargs=2,type=int,metavar=('INDEX','COUNT'),
        help='Cache a disjoint part only. Reassemble with --skip-existing after all parts finish.')
    args=ap.parse_args();run(args.all_pass,args.partial,args.skip_existing,args.cache_shard)
