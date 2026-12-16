"""A fixed rounded summit for 50 Hz feedback. No kinematic supporting bodies."""
from pathlib import Path
import json,hashlib,sys,argparse
import xml.etree.ElementTree as ET
from copy import deepcopy
import numpy as np
import mujoco as mj
from .model import scene_xml,dims

def extract(filename,name):
    p=Path(filename)
    a=np.load(p)
    meta=json.loads(str(a['meta']))
    proof=json.loads(p.with_name(p.stem+'_validated.json').read_text())
    z=np.load(p.with_name(p.stem+'_reference_50hz.npz'))
    specs=json.loads(str(z['meta']))
    assert proof['hashes']['qpos']==specs['qhash']==meta['qhash']==hashlib.sha256(a['qpos'].tobytes()).hexdigest()
    assert all(proof['checks'].values()) and specs['reference_hz']==50 and specs['stride']==10
    tree=ET.parse(p.with_name(p.stem+'_scene.xml'))
    geoms=[]
    for g in tree.findall('./worldbody/geom'):
        assert g.get('type') in ('box','cylinder')
        geoms.append({k:g.get(k) for k in ('type','pos','quat','size')})
    assert len(geoms)==meta['hill']['chords']+4 and geoms[-2]['type']=='cylinder'
    assert meta['hill']['top']=='arc'
    q=z['qpos'].copy()
    q[:,39:43]=[1,0,0,0]
    assert np.max(abs(z['qvel'][0]))==0.
    relay='chest_normal_N' in z.files
    if relay:
        assert 'chest_N' in a and tree.find(".//geom[@name='chest_pad']") is not None
        assert tree.find(".//geom[@mesh='head_link']") is None
        assert np.allclose(z['chest_normal_N'],a['chest_N'][:10*len(q)].reshape(-1,10).mean(1))
    chest=z['chest_normal_N'] if relay else np.zeros(len(q))
    loads=np.c_[z['pressure_N'].sum(2),chest,z['ground_N'][:,:2]]
    course=dict(kind='arc_crest',initial_deg=specs['hill']['initial_deg'],shapes=geoms,hill=meta['hill'])
    desc=dict(mode='transfer',task='summit',slope=meta['scene']['slope'],mass=meta['scene']['mass'],
              head=not relay,vest=relay,period=specs['period_s'],seconds=.02*len(q),teacher_hz=500,ctrl_hz=50,
              grade=course,qpos_sha256=meta['qhash'],deck_s=proof['plateau_time_s' if relay else 'ball_first_on_deck_s'])
    target=Path(__file__).with_name('cycle_'+name+'.json')
    obj=dict(meta=desc,q=q.round(8).tolist(),v=z['qvel'].round(7).tolist(),
             u=z['ctrl_mean'].round(7).tolist(),loads=loads.round(5).tolist())
    target.write_text(json.dumps(obj,separators=(',',':'))+'\n',encoding='utf8',newline='\n')
    print(name,len(geoms),len(q),desc['seconds'],target.stat().st_size)

def profile(grade):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gait_seed'/'crest'))
    from summit import Summit,Hill
    return Summit(Hill(**grade['hill']))

def training_facets(cfg,facets=64):
    """Chordal static ground used *only* for Warp learning at a circular crest.

    Float32 cylinder/box CCD on a 15 m radius produced invalid support normals.
    No sites, body coordinates, feet or inertia are changed. The true circular
    ground remains the evaluation model. Report both kernels separately.
    """
    from dataclasses import replace
    g=cfg.course
    assert g['kind']=='arc_crest' and g['hill']['top']=='arc'
    h=g['hill']
    cyl=g['shapes'][-2]
    assert cyl['type']=='cylinder'
    radius,width=map(float,cyl['size'].split())
    assert abs(radius-h['bend']/np.deg2rad(h['high_deg']))<1e-8
    center=np.fromstring(cyl['pos'],sep=' ')
    angles=np.deg2rad(np.linspace(h['high_deg']-h['initial_deg'],-h['initial_deg'],facets+1))
    points=center+radius*np.stack([-np.sin(angles),np.zeros_like(angles),np.cos(angles)],axis=1)
    sag=radius*(1.-np.cos(.5*(angles[0]-angles[1])))
    assert sag<.00005
    def fmt(v):return ' '.join(map(str,v))
    boxes=[]
    for p0,p1 in zip(points[:-1],points[1:]):
        length=np.linalg.norm(p1-p0)
        tangent=(p1-p0)/length
        normal=np.array([-tangent[2],0,tangent[0]])
        angle=np.arctan2(tangent[2],tangent[0])
        boxes.append(dict(type='box',pos=fmt(.5*(p0+p1)-.1*normal),size=fmt([.5*length,width,.1]),
                          quat=fmt([np.cos(angle*.5),0.,-np.sin(angle*.5),0.])))
    return replace(cfg,course=dict(g,shapes=g['shapes'][:-2]+boxes+g['shapes'][-1:],
                                   warp_training=dict(chords=facets,sag_m=float(sag),primitive_box=True)))


def hull_course(grade,facets=192):
    """One convex surface from the last ramp through the arc to the deck.

    A native-solver counterfactual, never used to update the reference or
    fit the network. Stations, radius, friction and feet are unchanged.
    """
    if not grade or grade.get('kind')!='arc_crest' or grade['hill']['top']!='arc':
        raise ValueError('Need an analytic arc crest')
    if grade.get('warp_training') or grade.get('single_ccd'):
        raise ValueError('Independent native terrain test only')
    assert [g['type'] for g in grade['shapes'][-3:]]==['box','cylinder','box']
    assert 64<=facets<=512
    hill=dict(grade['hill'],top='circlemesh',facets=facets)
    shapes=grade['shapes'][:-3]+[dict(type='mesh',mesh='summit_hull')]
    return dict(grade,hill=hill,shapes=shapes)

def hull_normal(s,pos):
    """Ideal continuous normal including both tangent rays."""
    x,_,z=pos-s.center
    angle=max(-np.deg2rad(s.g.initial_deg),
              min(np.deg2rad(s.g.high_deg-s.g.initial_deg),np.arctan2(-x,z)))
    return np.array([-np.sin(angle),0.,np.cos(angle)])

def build(cfg):
    grade=cfg.course
    assert grade['kind']=='arc_crest' and grade['initial_deg']==cfg.slope
    root=ET.fromstring(scene_xml(cfg))
    world=root.find('worldbody')
    floor=world.find("./geom[@name='floor']")
    world.remove(floor)
    contact=root.find('contact')
    pairs=[p for p in contact if 'floor' in (p.get('geom1'),p.get('geom2'))]
    for p in pairs:contact.remove(p)
    if grade['hill']['top']=='circlemesh':
        s=profile(grade)
        verts=s.hull_points()
        ET.SubElement(root.find('asset'),'mesh',name='summit_hull',
                      vertex=' '.join(map(str,verts.ravel())),inertia='convex')
    for i,shape in enumerate(grade['shapes']):
        label='floor' if not i else f'grade_{i:03d}'
        geom=deepcopy(floor)
        if shape['type']=='mesh':
            for key in ('size','pos','quat'):geom.attrib.pop(key,None)
        geom.attrib.update(shape)
        geom.attrib['name']=label
        world.append(geom)
        for ori in pairs:
            obj=deepcopy(ori)
            obj.set('geom1' if obj.get('geom1')=='floor' else 'geom2',label)
            contact.append(obj)
    root.find('option').attrib.update(ccd_tolerance=str(grade['hill']['ccd']),ccd_iterations='100')
    m=dims(mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode')))
    if grade.get('single_ccd',False):
        if grade.get('warp_training'):raise ValueError('Native summit check only')
        # Native solver ablation. Retain the cylinder, all pairs and foot sizes.
        m.opt.disableflags|=int(mj.mjtDisableBit.mjDSBL_MULTICCD)
    if grade.get("warp_training"):
        m.opt.disableflags|=int(mj.mjtDisableBit.mjDSBL_NATIVECCD)
    assert m.neq==0 and not any(m.body_mocapid>=0)
    return m

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('trajectory')
    parser.add_argument('--name',default='summit17')
    a=parser.parse_args()
    extract(a.trajectory,a.name)
