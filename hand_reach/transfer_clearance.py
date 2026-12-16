"""Direct geometry-distance audit on a fixed hand/chest trajectory.

Query even disabled pairs that a simulator reaction-force log could miss.
Only the chest capsule and palm tile fronts are allowed to touch the stone.
Overlapping rigid attachments and adjacent anatomical joints are excluded.
"""
from walk_pad import *
from bridge_stats import folder

def groups(m):
    geoms={m.geom(i).name:i for i in range(m.ngeom)}
    result={}
    def pair(key,a,b):
        result.setdefault(key,[]).append((geoms[a],geoms[b],a+'/'+b))
    for g in geoms:
        if g.startswith("shell_") or g.endswith("_bracket") or g.endswith("_foot"):
            part='other'
            for token in ('shoulder','torso','logo','wrist','elbow','bracket'):
                if token in g:part=token
            pair(part+'_stone',g,'ball')
    pair('virtual_head_stone','virtual_head','ball')
    for i,s in enumerate(SIDES):
        other=SIDES[1-i]
        upper=['shell_'+s+'_'+part+'_link' for part in ('shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]
        tiles=[s+'_pad_'+str(j) for j in range(9)]
        palm=[s+'_bracket']+tiles
        opposite=['shell_'+other+'_'+part+'_link' for part in ('shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]
        for a in upper+palm:
            for b in ['chest_pad','shell_logo_link','shell_torso_link']:
                group='palm' if a in palm else 'arm'
                pair(group+'_'+('vest' if b=='chest_pad' else 'trunk'),a,b)
            for b in opposite+[other+'_bracket']:pair('opposite_arm',a,b)
            if a in palm:
                for b in ('shell_'+s+'_elbow_link','shell_'+s+'_hip_yaw_link','shell_'+s+'_knee_link'):
                    pair('palm_leg_elbow',a,b)
    return result

def inspect(name,stride=1):
    a=np.load(folder/(name+'.npz'))
    xml=ET.fromstring((folder/(name+'.xml')).read_text(encoding='utf8'))
    torso=xml.find(".//body[@name='torso_link']")
    # Restore only the original visual mesh as a disabled geometry for
    # counterfactual clearance queries. Never integrate this probe model.
    ET.SubElement(torso,'geom',name='virtual_head',type='mesh',mesh='head_link',
        pos='0.0039635 0 -0.044',contype='0',conaffinity='0',mass='0')
    m=mj.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
    assert 'shell_head_link' not in [m.geom(k).name for k in range(m.ngeom)]
    d=mj.MjData(m)
    tbl=groups(m)
    frames=np.arange(0,len(a['t']),stride)
    q=a['qpos'];t=a['t']
    logs=np.empty((len(frames),len(tbl)))
    minima={}
    for k,i in enumerate(frames):
        d.qpos[:]=q[i]
        mj.mj_kinematics(m,d)
        mj.mj_fwdPosition(m,d)
        for j,(key,items) in enumerate(tbl.items()):
            dist,contact=min((1000*mj.mj_geomDistance(m,d,g,h,1.1,None),label) for g,h,label in items)
            logs[k,j]=dist
            if key not in minima or dist<minima[key]['min_mm']:
                minima[key]=dict(min_mm=dist,pair=contact,t=float(t[i]))
    out=dict(name=name,stride=stride,samples=len(frames),minima=minima)
    np.savez_compressed(folder/(name+'_clearance.npz'),t=t[frames],values_mm=logs,labels=list(tbl))
    (folder/(name+'_clearance.json')).write_text(json.dumps(out,indent=2),encoding='utf8')
    print(name,{k:round(v['min_mm'],2) for k,v in minima.items()},flush=True)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('names',nargs='+')
    ap.add_argument('--stride',type=int,default=1)
    args=ap.parse_args()
    for name in args.names:inspect(name,args.stride)
