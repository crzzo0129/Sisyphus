"""Unforced rolling checks at every polyline junction of the long ramp."""
from dataclasses import replace,asdict
import json,argparse
from terrain import *


def one_case(grade,scene,*,v0=.41,offset=-.025,duration=.155,retain=False):
    surface=Surface(grade)
    m=make_ramp(scene,surface,probe=True)
    dt=scene.dt
    trials=[]; records=[]
    for station in surface.knots[1:-1]:
        d=mj.MjData(m)
        c,R=surface.frame(station+offset)
        d.qpos[:3]=c+(scene.R-.00030)*R[:,2]
        d.qvel[:3]=v0*R[:,0]
        d.qvel[4]=v0/scene.R
        d.qpos[3]=1.
        cf=np.zeros(6);store=[]
        for i in range(round(duration/dt)):
            mj.mj_forward(m,d)
            force=0.;slip=0.;pairs=0
            for j,a in enumerate(d.contact):
                mj.mj_contactForce(m,d,j,cf)
                if cf[0]<=0:continue
                pairs+=1
                force+=cf[0]
                J=np.empty((3,m.nv))
                mj.mj_jac(m,d,J,None,a.pos,1)
                slip+=cf[0]*np.linalg.norm((a.frame.reshape(3,3)@(J@d.qvel))[1:])
            xyz=d.qpos[:3].copy()
            s=surface.project(xyz)
            t=surface.frame(s)[1][:,0]
            energy=scene.mass*(.5*d.qvel[:3]@d.qvel[:3]+.5*scene.kappa*scene.R**2*(d.qvel[3:]@d.qvel[3:])-m.opt.gravity@xyz)
            store.append([i*dt,s-station,*xyz,force,slip/max(force,1.e-6),pairs,d.qvel[:3]@t,energy])
            mj.mj_step(m,d)
        a=np.array(store)
        gap=surface.gap(a[:,2:5],scene.R)
        test=a[:,0]>=.04
        window=a[test]
        crossings=window[:,1]>=0.
        ma=float(np.max(window[:,5]));mi=float(np.min(window[:,5]))
        i=int(np.where(a[:,1]>=.0)[0][0]) if crossings.any() else 0
        fall=window[0,-1]-window[-1,-1]
        trials.append(dict(station_m=float(station),crossed=bool(crossings.any()),seam_speed_mps=float(a[i,8]),
                           min_load_N=mi,max_load_N=ma,peak_gap_um=float(max(0.,np.max(gap)*1.e6)),
                           peak_depth_mm=float(-gap.min()*1000),max_simultaneous_contacts=int(window[:,7].max()),
                           slip_mean_mps=float(np.average(window[:,6],weights=window[:,5])),
                           max_single_timestep_energy_gain_J=float(max(0.,np.diff(window[:,9]).max())),
                           net_mechanical_energy_loss_J=float(fall)))
        if retain:records.append(a)
    aggregate=dict(geometry=surface.quality(),n=len(trials),crossed=sum(j['crossed'] for j in trials),
                   min_load_N=min(j['min_load_N'] for j in trials),
                   max_load_N=max(j['max_load_N'] for j in trials),
                   max_gap_um=max(j['peak_gap_um'] for j in trials),
                   max_depth_mm=max(j['peak_depth_mm'] for j in trials),
                   peak_slip_mean_mps=max(j['slip_mean_mps'] for j in trials),
                   min_energy_loss_J=min(j['net_mechanical_energy_loss_J'] for j in trials),
                   max_timestep_gain_J=max(j['max_single_timestep_energy_gain_J'] for j in trials))
    return dict(grade=asdict(grade),scene=asdict(scene),offset_m=offset,initial_speed_mps=v0,
                duration_s=duration,first_force_sample_s=.04,aggregate=aggregate,trials=trials),np.array(records)


def run_probe(tag,choices,kind='boxes'):
    reports=[];data={}
    for n in choices:
        result,series=one_case(Grade(chords=n,kind=kind),Scene(self_collision=True,pad_tau=.018,ball_imp=.90,ball_tau=.016),retain=True)
        reports.append(result)
        print(n,result['aggregate'],flush=True)
        data[f'n{n}']=series
    OUT.mkdir(exist_ok=True)
    (OUT/f'{tag}.json').write_text(json.dumps(reports,indent=2),encoding='utf8')
    np.savez_compressed(OUT/f'{tag}.npz',
        columns=np.array(['t','relative_station','x','y','z','normal_N','slip_mps','pairs','speed_mps','energy_J']),**data)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='terrain_probe')
    p.add_argument('--chords',type=int,nargs='+',default=[8,12,16,24,32,48])
    p.add_argument('--kind',choices=['boxes','planes'],default='boxes')
    a=p.parse_args()
    run_probe(a.tag,a.chords,a.kind)
