"""Recover the final gait choice without any contact or physical parameter.

Only scalar ball-center progress through the declared decision instant and
the published rule are passed to the reconstruction function. Optional
baseline comparison checks the two full histories through 55.0 s.
"""
from summit import *
import argparse,hashlib

def decision(position,step,period,target):
    if not target['position_only']:raise ValueError('Expected finite differences from positions.')
    u=np.diff(position)/step
    valid=(position[1:]>target['warmup'])&(u>target['floor_velocity'])
    both=valid[1:]&valid[:-1]&(u[:-1]>u[1:])
    rates=np.log(u[:-1][both]/u[1:][both])/step
    beta=float(np.percentile(rates,target['percentile'])) if len(rates)>=target['min_samples'] else None
    k=round(period/step)
    if abs(k*step-period)>1.e-8:raise ValueError('Non-integral sampling.')
    first=-1-target['mean_cycles']*k
    x=position[first::k]
    v=u[first+k::k]
    distance=float(np.median(np.diff(x)))
    speed=float(np.median(v))
    ok=beta is not None and beta>target['gain_floor'] and distance>.035 and speed>target['floor_velocity']
    counted=round(target['observe_cycle']+(target['station']-position[-1]-speed/beta)/distance) if ok else target['first']
    result=target['fixed'] or int(np.clip(counted,target['first'],target['limit']))
    pred=float(position[-1]+speed/beta+distance*(result-target['observe_cycle'])) if ok else None
    return dict(samples=len(position),rates=len(rates),rate_s_inv=beta,chosen_cycles=result,
            dx_m=distance,v_m_s=speed,prediction_m=pred,positions_sha256=hashlib.sha256(position.tobytes()).hexdigest())

def audit(name,baseline=None):
    read=lambda s:json.loads((OUT/(name+s+'.json')).read_text(encoding='utf8'))
    meta=read('');p=meta['adaptive'];method=p['target'];choice=p['choice']
    x=np.load(OUT/(name+'.npz'));g=meta['gait'][0]
    dt=meta['scene']['dt']
    period=g['step_t']*2.
    stride=round(method['sampling']/dt)
    n=round((g['start']+period*method['observe_cycle']-method['phase_advance'])/dt)+1
    surface=Summit(Hill(**meta['hill']))
    q=x['qpos']
    X=(q[:,36:39]-surface.last)@surface.tangent
    data=decision(X[:n:stride],stride*dt,period,method)
    check=dict(samples_match=choice['observations']==data['samples'],selected_same=choice['final_cycles']==data['chosen_cycles']==g['stop_cycle'],
               estimate_matches=abs(choice['estimated_rate_s_inv']-data['rate_s_inv'])<1.e-7,
               predicted_same=abs(choice['predicted_endpoint_m']-data['prediction_m'])<1.e-7,
               nominal_parameters_unchanged=(meta['nominal_controller']['mass']==30. and meta['nominal_controller']['rolling']==.015))
    report=dict(name=name,qhash=meta['qhash'],decision_s=float(x['t'][n-1]),reconstruction=data,
                final_m=float(X[-1]),prediction_error_mm=1000.*float(data['prediction_m']-X[-1]),
                target_error_mm=1000.*float(X[-1]-method['station']),checks=check)
    if baseline:
        y=np.load(OUT/(baseline+'.npz'));h=round(55./dt)+1
        if len(y['t'])<h:raise ValueError('Baseline did not reach t=55.')
        report['common_prefix_s']=55.
        report['baseline']=baseline
        report['prefix_checks']={k:bool(np.array_equal(x[k][:h],y[k][:h])) for k in ('qpos','qvel','ctrl','pad_N','sole_metrics')}
        check['same_history_through_55s']=all(report['prefix_checks'].values())
    if (OUT/(name+'_outcome.json')).exists():
        outcome=read('_outcome')
        if outcome['qhash']!=meta['qhash']:raise ValueError('Outcome mismatch.')
        k=round(outcome['first_full_release_s']/dt)
        v=float(x['qvel'][k,35:38]@surface.tangent)
        coast=float(X[-1]-X[k])
        report.update(release_position_m=float(X[k]),release_speed_along_m_s=v,actual_coast_m=coast,
            effective_decay_over_coast_s_inv=v/coast,release_endpoint_m=float(X[k])+v/data['rate_s_inv'],
            release_prediction_error_mm=1000.*(v/data['rate_s_inv']-coast))
    report['checks']={key:bool(value) for key,value in check.items()}
    report['passed']=all(check.values())
    (OUT/(name+'_observer.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    print(name,'recovered',data,'checks',check)
    if not report['passed']:raise ValueError('Independent observer verification failed.')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('--baseline')
    a=p.parse_args();audit(a.name,a.baseline)
