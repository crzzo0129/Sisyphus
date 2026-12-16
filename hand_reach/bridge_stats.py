"""Summaries for real or shortened contact transfer runs."""
from pathlib import Path
import numpy as np
import json
import sys
folder=Path(__file__).resolve().parent/'outputs'/'transfer'

def longest(mask):
    d=np.diff(np.r_[False,mask,False].astype(int))
    return np.max(np.flatnonzero(d==-1)-np.flatnonzero(d==1),initial=0)

def summary(name,debug=False):
    r=json.loads((folder/(name+'.json')).read_text(encoding='utf8'))
    meta=r['summary'];p=r['transition'];g=r['gait']
    a=np.load(folder/(name+'.npz'))
    return compact_metrics(name,a,meta,p,g,debug)

def compact_metrics(name,a,meta,p,g,debug=False,show=True):
    q=a['qpos'];v=a['qvel'];n=a['N'];t=a['t'];dt=t[1]-t[0];chest=n[:,2];hands=n[:,:2].sum(axis=1);tot=chest+hands
    s=np.flatnonzero(chest>2)
    touch=t[s[0]] if s.size else t[-1]
    finish=g['start']+.5*g['ramp']+2*g['step_t']*p['stop']
    steady=(t>touch+.55)&(t<finish-.25)
    if not steady.any():steady=t>=min(t[-1]-.5,touch+.6)
    w=steady
    c=chest[w]
    if debug:
        start=max((s[0] if s.size else len(t)-200)-20,1)
        for i in range(start,min(start+debug,len(t))):
            print(f"{t[i]:.3f} gap={1000*a['gap'][i]:+.3f} v={(a['gap'][i]-a['gap'][i-1])/dt:+.3f} "
                  f"H={hands[i]:5.1f} C={chest[i]:5.1f} CR={a['chest_ref'][i]:5.1f} "
                  f"F={n[i,3:5].sum():4.0f} body={q[i,0]-a['base'][i,0]:+.3f} V={v[i,35]:+.3f}")
    pct=100*c.sum()/max(1.,tot[w].sum())
    loss=np.mean(c<5)*100
    coverage=100*(tot[w]>10).mean()
    if show:print(f"{name:15s} {t[-1]:5.2f}s +{meta['after']:5.3f}m y{meta['y_max']:.3f} rb{1000*meta['retreat']:5.1f} "
        f"end{meta['v_end']:5.2f} q{meta['qmin']:+.3f} peak C{meta['peak_chest']:4.0f}/all{meta['peak_total']:4.0f} "
        f"min{meta['min_contact']:4.1f} f{meta['min_feet']:4.0f} d<10N={longest(tot<10)*dt*1000:3.0f}ms "
        f"tx{touch:.2f} C%{pct:4.1f} C<5N%{loss:4.1f} Cσ{c.std():4.1f} Cmax{c.max():4.0f} "
        f"μCh{c.mean():4.1f} E%{coverage:4.1f} qpv{meta['max_viol']:.3f} other{meta['other']:.1f}")

    return dict(**meta,chest_pct=float(pct),chest_idle_pct=float(loss),chest_sigma=float(c.std()),
        chest_peak_steady=float(c.max()),chest_mean=float(c.mean()),coverage=float(coverage),
        longest_gap_ms=float(longest(tot<10)*dt*1000),idle_ms=float(np.sum(tot<10)*dt*1000),
        chest_active_ms=float(np.sum(c>=10.)*dt*1000),min_steady=float(c.min()),peak_drift=float(abs(v[w,36]).max()))

if __name__=='__main__':
    debug=0
    for arg in sys.argv[1:]:
        if arg.isnumeric():debug=int(arg);continue
        if '*' in arg:
            for x in sorted(folder.glob(arg+'.json')):summary(x.stem,debug)
        else:summary(arg,debug)
