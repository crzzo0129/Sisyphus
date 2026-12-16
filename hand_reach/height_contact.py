"""Physical contact audit for arm posture alternatives on the upper slope.

Repeat the post-branch physics from the verified solver state. The measured
pitch lever is the time integral of absolute stone-on-hand moment about each
shoulder pitch axis divided by palm normal impulse. It includes shear, and
is not the total internal motor moment. Contact spread uses the independent
palm-coordinate area bins, not the number of collision pairs.
"""
from pathlib import Path
import numpy as np,json,csv,argparse
import shoulder_caps as C
import palm_alt as P
from tile_quality import combine,zones
from caps_metrics import one_window
from dataclasses import dataclass

mj=C.mj
UN=C.OUTCAP.parent/'caps_unaware'

def audits():
    for h in P.HEIGHTS:
        for mode,cap in [('at_gate',25)]+[(s,c) for s in P.MODES for c in P.LEVELS]:
            file=P.nominal(cap,mode) if h==735 else P.name(h,cap,mode)
            yield 'hands',file,h
    for s,c in [('at_gate',25)]+[(s,c) for s in P.MODES for c in P.LEVELS]:
        yield 'hybrid',P.nominal(c,s),None
        if c==25:continue
        for k in ('hands','hybrid'):yield k,UN/P.nominal(c,s).name,735 if k=='hands' else None

def read(file):
    return json.loads(file.read_text(encoding='utf8'))

class Test:
    def __init__(self):
        self.m=m=mj.MjModel.from_xml_path(str(C.ROOT_OUT/(C.DEFAULTS[1]+'.xml')))
        nominal=C.load_prefix(C.OUTCAP/'common25.npz')
        self.state=nominal[3]
        self.start=len(nominal[0]['t'])
        self.first=nominal[1]['trigger_s']
        config=read(C.ROOT_OUT/(C.DEFAULTS[1]+'.json'))
        self.radius=config['scene']['R']
        self.dir=C.terrain.Surface(C.terrain.Grade(**config['grade'])).last_R[:,2]
        self.foot={m.geom(side+'_foot').id:i for i,side in enumerate(C.SIDES)}
        self.ball=m.geom('ball').id
        self.palm={m.geom(side+'_pad_'+str(j)).id:(i,j) for i,side in enumerate(C.SIDES) for j in range(9)}
        self.shoulder=[m.joint(side+'_shoulder_pitch_joint').id for side in C.SIDES]
        self.chest=m.geom('chest_pad').id
        self.sites=[m.site(side+'_palm').id for side in C.SIDES]

    def simulate(self,kind,file,height):
        meta=read(file)
        assert meta['shared_state_sha256']==C.digest(self.state)
        ca=meta['cap_Nm']
        entry=meta['branches'][kind]
        if not entry['task']:return None
        path=file.with_name(file.stem+'_'+kind+'.npz')
        with np.load(path) as data:A={k:data[k] for k in C.FIELDS}
        m=self.m;C.physical_cap(m,25)
        d=mj.MjData(m)
        C.verify_state(m,d,self.state)
        t=A['t'];n=len(t);dt=m.opt.timestep
        Pn=np.zeros((n,2,9));point=np.zeros((n,2,9,2))
        N=np.zeros((n,5));slip=np.zeros_like(N)
        moment=np.zeros((n,2,3));pitch=np.zeros((n,2))
        z=np.zeros((n,2));pose=np.zeros_like(z)
        cf=np.zeros(6);jac=np.empty((3,m.nv))
        err=np.zeros(4)
        onset=0 if meta['schedule']=='at_gate' else C.EVENT_INDEX-self.start
        for i in range(n):
            if i==onset:C.physical_cap(m,ca)
            if abs(t[i]-self.first-i*dt)>1.e-8:raise ValueError('Invalid branch offset')
            err[0]=max(err[0],float(abs(d.qpos-A['qpos'][i]).max()))
            err[1]=max(err[1],float(abs(d.qvel-A['qvel'][i]).max()))
            mj.mj_forward(m,d)
            d.ctrl[:]=A['ctrl'][i]
            center=A['qpos'][i,36:39];v=A['qvel'][i]
            pose[i]=self.radius+(d.site_xpos[self.sites]-center)@self.dir
            mj.mj_step(m,d)
            err[2]=max(err[2],float(abs(d.qfrc_actuator[6:35]-A['tau'][i]).max()))
            for j,c in enumerate(d.contact):
                a,b=int(c.geom1),int(c.geom2)
                if a==self.ball or b==self.ball:
                    other=b if a==self.ball else a
                    if other in self.palm:
                        h,index=self.palm[other]
                    elif other==self.chest:h=2
                    else:continue
                elif a in self.foot or b in self.foot:
                    other=a if a in self.foot else b
                    h=3+self.foot[other]
                else:continue
                mj.mj_contactForce(m,d,j,cf)
                if cf[0]<1.e-6:continue
                frame=c.frame.reshape(3,3)
                N[i,h]+=cf[0]
                if h<2:
                    site=self.sites[h]
                    Pn[i,h,index]+=cf[0]
                    point[i,h,index]=(c.pos-d.site_xpos[site])@d.site_xmat[site].reshape(3,3)[:,1:]
                    z[i,h]+=cf[0]*(self.radius+(c.pos-center)@self.dir)
                    jnt=self.shoulder[h]
                    sign=1. if b==other else -1.
                    force=(sign*cf[:3])@frame
                    torque=(sign*cf[3:])@frame
                    r=c.pos-d.xanchor[jnt]
                    torque+=np.array([r[1]*force[2]-r[2]*force[1],
                        r[2]*force[0]-r[0]*force[2],r[0]*force[1]-r[1]*force[0]])
                    moment[i,h]+=torque
                    pitch[i,h]+=torque@d.xaxis[jnt]
                vel=np.zeros(3)
                for g,sign in ((a,1.),(b,-1.)):
                    body=m.geom_bodyid[g]
                    if body==0:continue
                    mj.mj_jac(m,d,jac,None,c.pos,body)
                    vel+=sign*jac@v
                slip[i,h]+=cf[0]*np.linalg.norm(frame[1:]@vel)
        err[3]=float(abs(N-A['N'][:,:5]).max())
        assert max(err)<1.e-7,err
        frac=Pn/np.maximum(1.e-12,N[:,:2,None])
        delta=point-(frac[:,:,:,None]*point).sum(axis=2,keepdims=True)
        cov=(frac[:,:,:,None]*delta).swapaxes(-1,-2)@delta
        spread=1000.*np.sqrt(np.maximum(0.,np.linalg.eigvalsh(cov)))
        pooled,points,_=combine(Pn,point)
        frac=zones(pooled,points)/np.maximum(1.e-12,N[:,:2,None])
        broad=((frac>=.1).sum(axis=-1)>=3)&(spread[:,:,0]>=8.)&(spread[:,:,1]>=10.)
        single=frac.max(axis=-1)>.8
        def measure(a,b):
            w=(t>=a-1.e-9)&(t<b-1.e-9)
            hand=N[w,:2];wgt=hand.sum()
            avg=lambda x:float(np.sum(x[w]*hand)/max(1.e-12,wgt))
            bundle=one_window(A,a,b)
            return dict(t0=a,t1=b,actual_contact_z_mm=1000.*float(z[w].sum()/wgt),
                mean_pose_z_mm=1000.*avg(pose),pitch_lever_mm=1000.*float(abs(pitch[w]).sum()/wgt),
                pitch_contact_peak_Nm=float(abs(pitch[w]).max()),
                moment_lever_mm=1000.*float(np.linalg.norm(moment[w],axis=-1).sum()/wgt),
                wide_impulse_pct=100.*avg(broad),one_zone_pct=100.*avg(single),
                minor_spread_mm=avg(spread[:,:,0]),major_spread_mm=avg(spread[:,:,1]),
                peak_palm_N=float(hand.max()),mean_upper_N=float(N[w,:3].sum(axis=1).mean()),
                slip_foot_mps=float(slip[w,3:5].sum()/N[w,3:5].sum()),
                slip_hand_mps=float(slip[w,:2].sum()/wgt),peak_chest_N=float(N[w,2].max()),
                peak_wristpy_Nm=float(abs(A['tau'][w][:,[20,21,27,28]]).max()),
                peak_shoulder_Nm=bundle['groups']['shoulder']['peak_Nm'],
                peak_arm_Nm=bundle['groups']['arms']['peak_Nm'],
                rms_shoulder_Nm=bundle['groups']['shoulder']['norm_rms_Nm'],
                speed_mps=bundle['cruise_mps'],positive_J_m=bundle['groups']['all']['positive_J_m'])
        return dict(name=file.stem,kind=kind,hz_mm=height,information='unaware' if file.parent==UN else 'aware',
            schedule=meta['schedule'],cap_Nm=ca,status='pass' if entry['strict'] else 'quality',
            replay_errors=err.tolist(),approach=measure(self.first,28.52),cruise=measure(28.52,34.60))

def main(skip,where):
    tester=Test()
    out=P.ROOT/'contacts';out.mkdir(exist_ok=True,parents=True)
    results=[];table=[]
    for kind,file,h in audits():
        if not file.is_file():continue
        y=file.parent.name+'_'+file.stem+'_'+kind
        packet=out/(y+'.json')
        if packet.is_file() and skip:
            obj=read(packet)
        elif where and where not in y:continue
        else:
            obj=tester.simulate(kind,file,h)
            if not obj:continue
            packet.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
        results.append(obj)
        for s in ('approach','cruise'):
            r={k:v for k,v in obj.items() if k not in ('approach','cruise','replay_errors')}
            r.update(phase=s,**obj[s]);table.append(r)
        z=obj['cruise']
        print(y,'pitch lever %.1f mm shoulder RMS %.2f wide %.2f%% positive %.1f J/m'%(
            z['pitch_lever_mm'],z['rms_shoulder_Nm'],z['wide_impulse_pct'],z['positive_J_m']),flush=True)
    if results:
        tag='contacts' if not where else 'contacts_'+where
        (P.ROOT/(tag+'.json')).write_text(json.dumps(results,indent=2,allow_nan=False),encoding='utf8')
        with (P.ROOT/(tag+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
            tab=csv.DictWriter(f,fieldnames=table[0].keys());tab.writeheader();tab.writerows(table)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--skip-existing',action='store_true')
    ap.add_argument('--filter')
    o=ap.parse_args()
    main(o.skip_existing,o.filter)
