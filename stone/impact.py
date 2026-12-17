"""Time-resolved foot loading in independently re-integrated summit trials.

Use the sum of per-foot contact normal magnitudes. This scalar is neither an
individual contact's reaction nor a vertical resultant. Smoothing is reporting
only and never replaces the unfiltered acceptance test.
"""
from pathlib import Path
import argparse,json
import numpy as np

def spans(mask):
    return np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)

def windows(v,n):
    assert 1<=n<=len(v)
    c=np.cumsum(np.r_[0.,v])
    return (c[n:]-c[:-n])/n

def sample(path,limit=700.):
    path=Path(path)
    audit=json.loads(path.with_suffix('.audit.json').read_text(encoding='utf8'))
    detail=np.load(path.with_suffix('.audit.npz'))
    track=np.load(path.parent/'checks'/path.name)
    dt=audit['dt']
    time_ms=dt*1000.
    n=audit['frames']
    F=track['sole'].astype(float)
    assert F.shape==(n,2) and np.all(F>=0.)
    total=F.sum(1)
    peak=int(total.argmax())
    assert abs(total[peak]-audit['sole_peak_N'])<.02
    assert abs(audit['replay_peak'][0])<1.e-7
    p={}
    for msec in (2,6,10,20,40,100):
        length=round(msec/time_ms)
        assert abs(length*time_ms-msec)<1e-7
        y=windows(total,length)
        start=int(y.argmax())
        p[msec]=dict(max_N=float(y[start]),start_s=dt*start,end_s=dt*(start+length))
    hits=spans(total>limit)
    bouts=[dict(start_s=float(i*dt),end_s=float(j*dt),duration_ms=float((j-i)*time_ms),
                peak_N=float(max(total[i:j])),excess_Ns=dt*float(sum(total[i:j]-limit)))
           for i,j in hits]
    grade=detail['grade']
    chest=detail['chest_N']
    loc='deck' if peak*dt>=audit['foot_crossing_s'] else ('after_ball' if peak*dt>=audit['deck_crossing_s'] else 'on_slope')
    prior=round(.032/dt)
    table=[]
    for k in range(max(0,peak-prior),min(n,peak+prior+1)):
        table.append([round(k*dt,6),*F[k].tolist(),float(chest[k])])
    push=grade[:n]>=5.
    return dict(trial=path.stem,passed=audit['passed'],hash=audit['qhash'],n=n,dt=dt,
        threshold_N=limit,peak_t_s=peak*dt,idx=peak,peak_N=float(total[peak]),feet_N=F[peak].tolist(),
        ball_incline_deg=float(grade[peak]),chest_N=float(chest[peak]),stage=loc,threshold_intervals=bouts,
        threshold_ms=float(time_ms*np.count_nonzero(total>limit)),excess_Ns=dt*float(np.maximum(total-limit,0.).sum()),
        windows_ms=p,loaded_median_N=float(np.median(total[push])),p999_N=float(np.percentile(total,99.9)),
        trace_columns=['time_s','left_N','right_N','chest_N'],trace=table)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files',type=Path,nargs='+')
    parser.add_argument('--threshold',type=float,default=700.)
    parser.add_argument('--out',type=Path,default=Path('results/impacts.json'))
    a=parser.parse_args()
    rows=[sample(p,a.threshold) for p in a.files]
    for r in rows:
        print(r['trial'],r['passed'],r['stage'],round(r['peak_t_s'],3),round(r['ball_incline_deg'],2),
              [round(v) for v in r['feet_N']],round(r['chest_N']),[round(p['max_N'])for p in r['windows_ms'].values()],
              len(r['threshold_intervals']),r['threshold_ms'],round(r['excess_Ns'],3))
    a.out.write_text(json.dumps(rows,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':main()
