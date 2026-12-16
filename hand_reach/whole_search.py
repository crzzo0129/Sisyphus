"""Screen rolling-contact handoff parameters in the original free gait."""
from walk_pad import *

def presets(test):
    sc,g,k,opt=baseline()
    g=replace(g,phase_delay=.025,hand_clear=.018,hand_ds=.15)
    if hasattr(sc,'ball_imp'):sc=replace(sc,ball_tau=.016,ball_imp=.90)
    if test=='ball':
        for count in (7,9):
            for wn,follow in itertools.product((5.,8.,11.),(.0,.4,.75)):
                yield f'b{count}_{int(wn)}_{int(100*follow)}',sc,g,replace(k,ball_wn=wn,follow_pos=follow),Pad(count=count)
    elif test=='delay':
        for count in (9,7):
            for d,h in itertools.product((.16,.18,.20),(.018,.026)):
                for delay in (.025,.045):
                    yield f'd{count}_{int(100*d)}_{int(1000*h)}_{int(delay*1e3)}',sc,replace(g,phase_delay=delay,hand_ds=d,hand_clear=h),k,Pad(count=count)
    elif test=='return':
        for count in (7,9):
            for phase,ret in itertools.product((.015,.025,.035),(.68,.78,.89,.99)):
                yield f'r{count}_{int(1000*phase)}_{int(ret*100)}',sc,replace(g,phase_delay=phase,recover=ret),k,Pad(count=count)

def save(rows,tag):
    with (OUT/f'whole_{tag}.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def pool(tag,plans,duration=4.2,record=False,ctlcls=Controller,reference=Hands):
    rows=[]
    t0=time.perf_counter()
    last=None
    for name,sc,g,k,opt in plans:
        key=(sc,opt.count,opt.exact,opt.solimp,opt.gap_bias,opt.radius,opt.y,opt.z,opt.family,opt.tile_width,opt.tile_height,opt.tile_gap,opt.tile_thickness,opt.damp_ratio)
        if key!=last:m=model(sc,opt);last=key
        try:r=run(sc,g,k,opt,duration,name=name if record else None,m=m,ctlcls=ctlcls,reference=reference)
        except Exception as e:
            print('failed',name,repr(e),flush=True)
            continue
        print(f'[{time.perf_counter()-t0:.1f}] '+describe(name,r),flush=True)
        row=dict(name=name,**r,cfg=json.dumps(config(sc,g,k,opt)))
        rows.append(row)
        save(rows,tag)
    return rows

def read(tag,name):
    row=next(r for r in csv.DictReader((OUT/f'whole_{tag}.csv').open(encoding='utf8')) if r['name']==name)
    h=json.loads(row['cfg'])
    return Scene(**h['scene']),Walk(**h['gait']),Gains(**h['gains']),Pad(**h['pad'])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--duration',type=float,default=4.2)
    ap.add_argument('--save',action='store_true')
    args=ap.parse_args()
    pool(args.name,presets(args.name),args.duration,args.save)
