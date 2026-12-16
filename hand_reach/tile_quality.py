"""Compare equal physical areas, independently of the number of contacts.

First combine very close simultaneous contacts, then assign their measured
wrist-local locations to a common 3 x 3 grid over the 110 x 85 mm face.
The covariance check always uses actual positions before binning.
"""
from walk_pad import *

def combine(n,p,tol=.002):
    n=n.copy()
    p=p.copy()
    merged=np.zeros(n.shape[:-1])
    for i in range(n.shape[-1]-1):
        for j in range(i+1,n.shape[-1]):
            close=(n[...,i]>1.e-8)&(n[...,j]>1.e-8)
            close&=((p[...,i,0]-p[...,j,0])**2+(p[...,i,1]-p[...,j,1])**2 < tol**2)
            if not close.any():continue
            a=n[...,i][close];b=n[...,j][close]
            p[...,i,:][close]=(p[...,i,:][close]*a[:,None]+p[...,j,:][close]*b[:,None])/(a+b)[:,None]
            n[...,i][close]=a+b
            n[...,j][close]=0.
            merged[close]+=np.minimum(a,b)
    return n,p,merged
def zones(n,p,dx=0.,dz=0.):
    i=(1+np.floor((p[...,0]-dx)/(.110/3)+.5)).astype(int).clip(0,2)
    j=(1+np.floor((p[...,1]-dz)/(.085/3)+.5)).astype(int).clip(0,2)
    t=np.zeros((*n.shape[:2],9))
    idx=np.arange(t.shape[0]*2)[:,None]*9
    np.add.at(t.ravel(),idx+(3*i+j).reshape(-1,n.shape[-1]),n.reshape(-1,n.shape[-1]))
    return t
def evaluate(tag):
    raw=dict(np.load(OUT/(tag+'.npz')))
    spec=json.loads(str(raw['meta']))
    audit=json.loads((OUT/(tag+'_audit.json')).read_text(encoding='utf8'))
    score=dict(np.load(OUT/(tag+'_audit.npz')))
    n=score['N']
    assert np.max(abs(n-raw['pad_N']))<1.e-6
    p=raw['pad_pos']
    pooled,pp,merged=combine(n,p)
    S=score['steady'][:,None]
    N=n.sum(axis=-1)
    SW=N*S
    def pct(v):return float(np.sum(SW*v)*100./SW.sum())
    def weighted(v):return pct(v)/100.
    def metrics(grid):
        m=grid/np.maximum(N[:,:,None],1.e-9)
        return ((m>=.10).sum(axis=-1)>=3)&spatial,m.max(axis=-1)>.8
    sigma=score['std']
    spatial=(sigma[:,:,0]>=8)&(sigma[:,:,1]>=10)
    grid=zones(pooled,pp)
    assert np.max(abs(grid.sum(axis=-1)-N))<1e-6
    wide,single=metrics(grid)
    variants=[]
    for dy,dz in itertools.product((-.002,0.,.002),repeat=2):
        h=zones(pooled,pp,dy,dz)
        variants.append(pct(metrics(h)[0]))
    center=score['center']
    center_ok=(abs(center[...,0])<=.019)&(abs(center[...,1])<=.0135)
    swing=raw['w_hand']<=1e-6
    major=(raw['w_hand']>=.5)
    mask=SW>15.
    physical_count=(pooled>.5).sum(axis=-1)
    single_cell=(grid.max(axis=-1)>.8*N)
    name=spec['pad'].get('family','round')+str(n.shape[2])
    runinfo=dict(tag=tag,shape=name,angle=spec['scene']['slope'],mass=spec['scene']['mass'],
        motion_zone_wide_pct=pct(wide),motion_zone_only_spread_pct=pct(spatial),
        zone_shift_worst_pct=min(variants),zone_shift_best_pct=max(variants),
        motion_zone_single_pct=pct(single),motion_raw_wide_pct=audit['motion_wide8_pct'],
        motion_zone_time_pct=100.*float(np.mean(wide[mask])),motion_centered_pct=pct(center_ok),
        merged_impulse_pct=100.*float(np.sum(merged*S)/SW.sum()),
        motion_sigma_minor_mm=weighted(sigma[:,:,0]),motion_sigma_major_mm=weighted(sigma[:,:,1]),
        motion_ge3_halfN_pct=pct(physical_count>=3),motion_swing_impulse_pct=pct(swing),
        max_planned_swing_N=float(np.max(N[swing],initial=0.)),motion_swing_N=float(np.max(N[S&swing],initial=0.)),
        peak_steady_N=float(np.max(SW)),motion_total_N_p5=float(np.percentile(N[score['steady']].sum(axis=-1),5)),
        peak_per_site_N=float(n.max()),max_minor_lost_ms=1000.*spec['scene']['dt']*float(longest(((~wide)&mask).any(axis=1))),
        max_single_zone_ms=1000.*spec['scene']['dt']*float(longest((single_cell&mask).any(axis=1))),
        all_zone_wide_pct=100.*float(np.sum(N*wide)/np.sum(N)),all_single_zone_pct=100.*float(np.sum(N*single)/np.sum(N)))
    for key in ('duration_s','progress_m','peak_back_mm','peak_y_mm','motion_handoffs','hand_peak_N','min_total_hand_N',
                'gap_max_ms','foot_floor_min_N','ball_floor_min_N','motion_palm_slip_mps','total_slip_mps','foot_slip_mps',
                'arm_peak_Nm','wrist_peak_Nm','arm_saturated_pct','joint_limit_margin_rad','motion_angle_deg',
                'v_end_max_mps','peak_other_N','external_peak'):
        runinfo[key]=audit[key]
    runinfo['checks_passed']=bool(all(audit['checks'].values()))
    np.savez_compressed(OUT/(tag+'_zones.npz'),grid=grid,wide=wide,single=single,merged=merged,spatial=spatial)
    (OUT/(tag+'_zones.json')).write_text(json.dumps(runinfo,indent=2),encoding='utf8')
    return runinfo
def summarize(tags,label='tiles12'):
    rows=[evaluate(tag) for tag in tags]
    with (OUT/(label+'_comparison.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    for row in rows:
        print(row['tag'],*[round(row[k],3) for k in ('motion_zone_wide_pct','motion_zone_only_spread_pct',
            'zone_shift_worst_pct','motion_zone_single_pct','motion_centered_pct','merged_impulse_pct',
            'motion_sigma_minor_mm','motion_sigma_major_mm','motion_swing_impulse_pct','min_total_hand_N')])
    return rows
if __name__=='__main__':
    summarize(sys.argv[1:] or ['walk_axis_n7w65a100','tile9_matched','tile12_matched','tile20_matched'],
              'comparison' if len(sys.argv)>1 else 'tiles12')
