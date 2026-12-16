"""Work and loading for hand-only versus shared chest support on the same hill.

Use raw servo torques and a midpoint joint-velocity estimate. Rectify EACH
joint before summing positive work. Report end-point velocity quadratures
separately. These are mechanical measurements, not electrical cost.
"""
from walk_pad import *
from bridge_stats import folder
import hashlib

GROUPS={
    'shoulder':[15,16,17,22,23,24],'elbow':[18,25],
    'shoulder_elbow':[15,16,17,18,22,23,24,25],
    'wrist':[19,20,21,26,27,28],'wrist_pitch_yaw':[20,21,27,28],
    'arms':list(range(15,29)),'waist':[12,13,14],
    'hip':[0,1,2,6,7,8],'knee':[3,9],'ankle':[4,5,10,11],
    'legs':list(range(12)),'all':list(range(29))}
def read(name):
    return json.loads((folder/(name+'.json')).read_text(encoding='utf8'))
def arr(name):
    return dict(np.load(folder/(name+'.npz')))

class Trace:
    def __init__(self,name):
        self.name=name
        self.meta=read(name)
        self.sc=self.meta['scene'];g=self.meta['grade']
        self.axis=np.array([math.cos(math.radians(g['final_deg']-g['initial_deg'])),0.,
                            math.sin(math.radians(g['final_deg']-g['initial_deg']))])
        self.xml=(folder/(name+'.xml')).read_bytes()
        self.xml_hash=hashlib.sha256(self.xml).hexdigest()
        self.m=mj.MjModel.from_xml_string(self.xml.decode('utf8'))
        self.joints=[self.m.joint(i+1).name for i in range(29)]
        self.a=arr(name)
        self.t=self.a['t'];self.dt=self.sc['dt']
        self.s=self.a['qpos'][:,36:39]@self.axis
        self.check=read(name+'_check')
        self.extra=arr(name+'_check')
        self.clear=None
        if (folder/(name+'_clearance.npz')).is_file():self.clear=arr(name+'_clearance')
        if self.meta['short'] or self.t[0]!=0.:raise ValueError('Incomplete prefix in '+name)

    def when(self,start,length):
        initial=np.interp(start,self.t,self.s)
        idx=np.flatnonzero((self.t>start)&(self.s>=initial+length))
        if not idx.size:raise ValueError(f'{self.name} never traversed {length:.3f} m after {start:.3f}s')
        j=idx[0]
        return float(self.t[j-1]+self.dt*(initial+length-self.s[j-1])/(self.s[j]-self.s[j-1]))

    def window(self,begin,end,full=False):
        w=np.clip(np.minimum(self.t[:-1]+self.dt,end)-np.maximum(self.t[:-1],begin),0.,self.dt)
        i=np.flatnonzero(w>1.e-10);w=w[i];dur=w.sum()
        m=self.m;a=self.a;n=a['N'][i,:6];x=self.extra
        delta=np.interp(end,self.t,self.s)-np.interp(begin,self.t,self.s)
        if full:delta=a['qpos'][-1,36]-a['qpos'][0,36]
        theta=a['qpos'][i,7:36]
        velocity=a['qvel'][i,6:35]
        velocity_next=a['qvel'][i+1,6:35]
        tau=a['tau'][i]
        ctrl=a['ctrl'][i]
        qmin,qmax=m.jnt_range[1:30].T
        capneg,cappos=m.jnt_actfrcrange[1:30].T
        umin,umax=m.actuator_ctrlrange.T
        torque_ratio=np.maximum(tau/capneg,tau/cappos)
        midpower=tau*(velocity+velocity_next)*.5
        dwork=w[:,None]*midpower
        positive=np.maximum(0.,dwork).sum(0)
        negative=np.minimum(0.,dwork).sum(0)
        left=np.maximum(tau*velocity,0.).T@w
        right=np.maximum(tau*velocity_next,0.).T@w
        qmargin=np.minimum(theta-qmin,qmax-theta)
        umargin=np.minimum(ctrl-umin,umax-ctrl)
        def one(group):
            cols=np.asarray(group)
            row,col=np.unravel_index(abs(tau[:,cols]).argmax(),(len(i),len(cols)))
            j=cols[col]
            r,c=np.unravel_index(qmargin[:,cols].argmin(),(len(i),len(cols)))
            near=(qmargin[:,cols]<.05).any(axis=1)
            near_tau=(torque_ratio[:,cols]>.90).any(axis=1)
            near_cmd=(umargin[:,cols]<1.e-6).any(axis=1)
            peak=abs(tau[row,j])
            pos=positive[cols].sum();neg=negative[cols].sum()
            return dict(peak_Nm=float(peak),peak_joint=self.joints[j],peak_t=float(self.t[i[row]]),
                max_torque_use_pct=float(100*torque_ratio[:,cols].max()),
                over_90pct_torque_time_pct=float(100*(near_tau@w)/dur),
                norm_rms_Nm=float(np.sqrt(np.sum((tau[:,cols]**2).T@w)/dur)),
                mean_L1_Nm=float(np.sum(abs(tau[:,cols]).T@w)/dur),
                integral_sq_Nm2s=float(np.sum((tau[:,cols]**2).T@w)),
                min_margin_rad=float(qmargin[r,cols[c]]),margin_joint=self.joints[cols[c]],
                margin_t=float(self.t[i[r]]),within_50mrad_pct=float(100*(near@w)/dur),
                near_cmd_edge_pct=float(100*(near_cmd@w)/dur),
                positive_J=float(pos),negative_J=float(neg),net_J=float(pos+neg),
                absolute_J=float(pos-neg),positive_W=float(pos/dur),
                positive_J_m=float(pos/delta),absolute_J_m=float((pos-neg)/delta),
                positive_J_left=float(left[cols].sum()),positive_J_right=float(right[cols].sum()))
        def touch(ids):
            z=n[:,ids];u=z.sum(axis=1)
            force_time=float(u@w)
            return dict(mean_N=float(force_time/dur),peak_N=float(u.max()),min_N=float(u.min()),
                weighted_slip_mps=float((x['slip'][i][:,ids].sum(axis=1)@w)/max(1.e-12,force_time)),
                active_pct=float(100*(w@(u>=10.))/dur))
        upper=touch([0,1]);load=n[:,0]+n[:,1]
        upper.update(peak_each_N=float(n[:,:2].max()),
            wide_impulse_pct=float(100*np.sum(x['broad'][i]*n[:,:2]*w[:,None])/max(1.e-12,load@w)))
        forward=x['local'][i,:3,0]+x['local'][i,:3,4]/self.sc['R']
        net=forward.T@w/dur
        clearance={}
        if self.clear is not None:
            mask=(self.clear['t']>=begin)&(self.clear['t']<end)
            for col,label in enumerate(self.clear['labels']):
                value=self.clear['values_mm'][mask,col]
                clearance[str(label)]=dict(min_mm=float(value.min()),
                    overlap_pct=float(100*np.mean(value<0.)))
        return dict(start_s=float(begin),end_s=float(end),duration_s=float(dur),displacement_m=float(delta),
            speed_mps=float(delta/dur),lean_deg=float(x['tilt'][i]@w/dur),
            arm=upper,chest=touch([2]),feet=touch([3,4]),sphere_floor=touch([5]),
            net_drive_N=net.tolist(),chest_drive_pct=float(100*net[2]/net.sum()),
            chest_normal_pct=float(100*(n[:,2]@w)/(n[:,:3].sum(axis=1)@w)),
            groups={key:one(cols) for key,cols in GROUPS.items()},
            joints={label:one([j]) for j,label in enumerate(self.joints)},clearance=clearance)

def compare(hybrid='ramp_chest_15b',hands='grade_hands_15',tag='shared_work_15'):
    H,B=Trace(hands),Trace(hybrid)
    if H.xml!=B.xml:raise AssertionError('XMLs differ')
    trigger=B.meta['summary']['trigger']['trigger_s']
    j=round(trigger/B.dt)
    delta={key:float(np.max(abs(H.a[key][:j]-B.a[key][:j]))) for key in ('qpos','qvel','ctrl','N')}
    if max(delta.values())>1e-7:raise AssertionError('Unmatched prefix')
    # A whole number of cycles, starting on the same double-support phase.
    stop=B.meta['transition']['stop']
    period=.76
    begin=.78+period*(stop-8.5)
    end=begin+period*8.
    assert H.t[-1]>end and B.t[-1]>end
    assert begin>B.check['touch_s']+.50
    windows={
        'eight_cycles':((begin,end),(begin,end)),
        'equal_080m':((begin,H.when(begin,.80)),(begin,B.when(begin,.80))),
        'from_gate_140m':((trigger,H.when(trigger,1.40)),(trigger,B.when(trigger,1.40))),
        'full_x':((0.,H.t[-1]),(0.,B.t[-1]))}
    out=dict(hybrid=hybrid,hands=hands,xml_hash=B.xml_hash,prefix_errors=delta,
        trigger_s=float(trigger),measured_world=H.meta['grade'],scene=H.sc,
        convention='P+_j = sum dt*max(0,tau_j*(qd_j[i]+qd_j[i+1])/2), separately for each servo. '
          'Torque norm RMS is sqrt(mean(sum_j tau_j^2)). Negative work is signed. No electrical model. '
          'Distance along upper tangent for matched windows. Full run uses lower-frame x for total displacement. '
          'Clearances with the virtual head come from a disabled original mesh evaluated on recorded states.',
        gates_identical=(H.meta['summary']['trigger']==B.meta['summary']['trigger']),windows={})
    for label,(hr,br) in windows.items():
        h,b=H.window(*hr,full=label=='full_x'),B.window(*br,full=label=='full_x')
        change={}
        for group in GROUPS:
            change[group]={key:100.*(b['groups'][group][key]/max(h['groups'][group][key],1e-9)-1.)
                for key in ('peak_Nm','norm_rms_Nm','positive_J','positive_J_m','absolute_J_m','positive_J_left','positive_J_right')}
        out['windows'][label]=dict(hands=h,hybrid=b,change_pct=change)
        print(label,'v',round(h['speed_mps'],4),round(b['speed_mps'],4),
            'peak arm %',round(change['arms']['peak_Nm'],2),
            'arm J+/m %',round(change['arms']['positive_J_m'],2),
            'total J+/m %',round(change['all']['positive_J_m'],2))
    path=folder/(tag+'.json')
    path.write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    with (folder/(tag+'_joints.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        keys=['peak_Nm','max_torque_use_pct','norm_rms_Nm','min_margin_rad','near_cmd_edge_pct','positive_J','negative_J',
            'positive_J_m','absolute_J_m','positive_J_left','positive_J_right']
        writer.writerow(['window','mode','type','joint_or_group']+keys)
        for w,z in out['windows'].items():
            for mode in ('hands','hybrid'):
                for kind in ('groups','joints'):
                    for group,q in z[mode][kind].items():writer.writerow([w,mode,kind,group]+[q[k] for k in keys])
    return out
if __name__=='__main__':
    compare(*sys.argv[1:])
