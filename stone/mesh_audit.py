"""Off-line, raw-triangle clearances on a saved 500 Hz summit trajectory."""
from .reintegrate import from_file
from .model import Scene,scene_xml
from .hill import profile_for
from pathlib import Path
from dataclasses import replace
import argparse,hashlib,json,sys
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np

def audit(path):
    m,data,scene=from_file(path)
    surf=profile_for(scene['course'])
    from stl_check import source_pieces,History,sphere
    from stl_self import Piece,audit_group,groups
    from raw_audit import shoe
    q=data['qpos']
    # Compile the visual meshes on the same joint tree, with unique labels
    # expected by the triangle auditor. Never step this visualization model.
    root=ET.fromstring(scene_xml(replace(Scene(**scene),course=None,visual=True)))
    for g in root.findall('./worldbody//geom[@mesh]'):
        g.set('name','shell_'+g.get('mesh'))
    viz=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    for key in ('body_parentid','body_pos','body_quat','jnt_axis','jnt_pos','jnt_qposadr','qpos0'):
        np.testing.assert_allclose(getattr(m,key),getattr(viz,key),rtol=0.,atol=1e-12)
    raw=source_pieces(viz)
    headless=not scene['head']
    if ('head_link' in raw)==headless:raise ValueError('Mismatch between model flag and source meshes')
    if headless:
        from relay_mesh import audit_group
        expected={name for ga,gb in groups().values() for name in [*ga,*gb]}
        assert expected.difference(raw)=={'head_link'}
    h=History(viz,q)
    out=dict(name=str(path.name),frames=len(q),dt=scene['dt'],qpos_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
             original_meshes=len(raw),triangle_count=sum(len(v.tri) for v in raw.values()),
             hashes={k:v.digest for k,v in raw.items()},max_mesh_error=max(x.mesh_error for x in raw.values()))
    rows=[sphere(mesh,h,scene['radius']) for mesh in raw.values()]
    out['sphere']=rows
    out['sphere_min_mm']={label:float(min(row['clearance_m'] for row in rows if label in row['a'])*1000.)
                for label in ['head','torso','shoulder','elbow','wrist','hip','knee','ankle'] if label!='head' or not headless}
    print('Sphere',out['sphere_min_mm'],flush=True)
    pieces={k:Piece(h,v) for k,v in raw.items()}
    out['self']={}
    for label in groups():
        if headless and label=='arm_head':continue
        row=audit_group(h,pieces,label,verbose=False)
        out['self'][label]=row
        print(label,round(1000.*row['clearance_m'],4),row['frame'],flush=True)
    out['self_min_mm']={k:1000.*r['clearance_m'] for k,r in out['self'].items()}
    out['shoes']=[shoe(pieces[side+'_ankle_roll_link'],surf) for side in ('left','right')]
    out['passed']=bool(min(out['self_min_mm'].values())>0 and min(r['clearance_m'] for r in rows)>0.
                      and (headless or out['sphere_min_mm']['head']>=15.))
    print('Shoes',[(r['lower_bound_mm'],r['witness_distance_mm']) for r in out['shoes']],out['passed'])
    path.with_suffix('.mesh.json').write_text(json.dumps(out,indent=2)+'\n')
    return out
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('files',type=Path,nargs='+')
    for path in parser.parse_args().files:audit(path)
