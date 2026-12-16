"""Measure world-relative body lean and unused original head clearance.

A zero-mass, collision-disabled copy of the original G1 head is used solely
for distance queries. No time integration occurs in this diagnostic model.
Forward angles are measured from gravity vertical. COM offsets use the
normal-force-weighted sole centers, which are not contact-pressure centers.
"""
import xml.etree.ElementTree as ET
import numpy as np
import fair_push as F
from fair_summary import write_csv
C=F.C
mj=C.mj

def chosen(ledger):
    selected={
        (F.rid('late_hold',4324,7),'hands'),(F.rid('late_hold',4324,7),'hybrid'),
        (F.rid('gentle_hi',4324,7),'hands'),(F.rid('lean',4324,7),'hybrid'),
        (F.rid('lean',4324,6),'hybrid'),(F.rid('close',4324,13),'hands'),
        (F.rid('near12',4324,6),'hands')}
    for p in ledger['choices']:
        if p['lead_ms']!=4324 or p['subset']!='all' or p['height_mm']!=500:continue
        for m in F.MODES:
            e=p[m]['least_work']
            if e:selected.add((e['trial'],m))
    return sorted(selected)
def probe():
    path=C.ROOT_OUT/(C.DEFAULTS[1]+'.xml')
    xml=ET.parse(path).getroot()
    torso=xml.find(".//body[@name='torso_link']")
    ET.SubElement(torso,'geom',name='virtual_head',type='mesh',mesh='head_link',
        pos='0.0039635 0 -0.044',contype='0',conaffinity='0',mass='0')
    m=mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
    i=m.geom('virtual_head').id
    assert not m.geom_contype[i] and not m.geom_conaffinity[i]
    assert not any(m.geom(i).name=='shell_head_link' for i in range(m.ngeom))
    return m

def measure(m,trial,mode):
    source=F.ROOT/(trial+'.json')
    info=F.read(source);row=info['branches'][mode]
    assert F.read(F.ROOT/'checks'/source.name)['ok']
    assert row['heights']['500']['arrival_clean']
    z=row['heights']
    t35=z['350']['energy']['end_s'];t50=z['500']['energy']['end_s']
    with np.load(F.trace(source,mode)) as a:
        q,t,feet=a['qpos'],a['t'],a['N'][:,3:5]
    take=t<t50 if not row['strict'] else np.ones(len(t),dtype=bool)
    q,t,feet=q[take],t[take],feet[take]
    assert feet.sum(axis=1).min()>=10.
    support=feet.sum(axis=1)
    feet/=support[:,None]
    up=-m.opt.gravity/np.linalg.norm(m.opt.gravity)
    x=np.array([up[2],0.,-up[0]])
    trunk=m.body('torso_link').id;pel=m.body('pelvis').id
    gball=m.geom('ball').id;head=m.geom('virtual_head').id
    ids=[m.site(side+'_sole').id for side in C.SIDES]
    gap_ids=[m.geom('shell_'+s+'_link').id for s in ('torso','logo','left_shoulder_yaw','right_shoulder_yaw')]
    d=mj.MjData(m)
    n=len(t)
    axes=np.empty((n,2,3));offset=np.empty(n);dist=np.empty(n);trunk_min=np.empty(n)
    for i in range(n):
        d.qpos[:]=q[i]
        mj.mj_fwdPosition(m,d)
        axes[i]=d.xmat[[pel,trunk]].reshape(2,3,3)[:,:,2]
        offset[i]=1000.*((d.subtree_com[pel]-feet[i]@d.site_xpos[ids])@x)
        dist[i]=1000.*mj.mj_geomDistance(m,d,head,gball,1.1,None)
        trunk_min[i]=1000.*min(mj.mj_geomDistance(m,d,g,gball,1.1,None) for g in gap_ids)
    assert d.time==0.
    pitch=np.rad2deg(np.arctan2(axes@x,axes@up))
    masks={'to50':t<t50,'prepare':t<28.52-1.e-9,'rise35to50':(t>=t35)&(t<t50)}
    if row['strict']:masks['tail']=t>=F.DURATION-F.HOLD-1.e-9
    result=[]
    for phase,k in masks.items():
        rec=dict(trial=trial,mode=mode,phase=phase,strict=row['strict'],samples=int(k.sum()),
            min_virtual_head_mm=float(dist[k].min()),virtual_head_overlaps_pct=float(100.*(dist[k]<0.).mean()),
            min_trunk_mm=float(trunk_min[k].min()),mean_weighted_sole_offset_mm=float(offset[k].mean()),
            minimum_offset_mm=float(offset[k].min()),maximum_offset_mm=float(offset[k].max()))
        rec.update(foot_min_N=float(support[k].min()),time_at_min_s=float(t[k][support[k].argmin()]),foot_1pct_N=float(np.quantile(support[k],.01)),
            below20ms=2*int(np.sum(support[k]<20.)),below40ms=2*int(np.sum(support[k]<40.)))
        for j,key in enumerate(('pelvis','trunk')):
            vals=pitch[k,j]
            rec[key+'_mean_deg']=float(vals.mean())
            rec[key+'_min_deg']=float(vals.min())
            rec[key+'_max_deg']=float(vals.max())
        result.append(rec)
    return result

def main():
    ledger=F.read(F.ROOT/'fair_summary.json')
    assert ledger['all_replayed']
    m=probe()
    results=[]
    for t,role in chosen(ledger):
        rows=measure(m,t,role);results.extend(rows)
        r=rows[2]
        print(t,role,'trunk %.1f deg, virtual head %.1f mm, sole proxy %.1f mm'%(
            r['trunk_mean_deg'],r['min_virtual_head_mm'],r['mean_weighted_sole_offset_mm']),flush=True)
    F.dump(F.ROOT/'stance.json',dict(rows=results,
        definition='World-vertical trunk angle, positive uphill. Horizontal COM minus load-weighted sole center. The original head mesh is probed with collisions disabled.'))
    write_csv(F.ROOT/'stance.csv',results)
if __name__=='__main__':main()
