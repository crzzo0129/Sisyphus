"""Compare two complete simulations and the 50 Hz training helper."""
from pathlib import Path
from summit import OUT
import hashlib,json,argparse
import numpy as np

def compare(source,repeat):
    data=[np.load(OUT/(name+'.npz')) for name in (source,repeat)]
    a,b=data
    meta=[json.loads((OUT/(name+'.json')).read_text(encoding='utf8')) for name in (source,repeat)]
    verify=json.loads((OUT/(source+'_validated.json')).read_text(encoding='utf8'))
    if not verify['passed']:raise ValueError('Need a fully validated lead trace.')
    assert meta[0]['qhash']==meta[1]['qhash']==verify['hashes']['qpos']
    equal_config=all(meta[0][key]==meta[1][key] for key in ('crossing','relay','scene','hill','gravity','gait','gains'))
    assert equal_config
    assert (OUT/(source+'_scene.xml')).read_bytes()==(OUT/(repeat+'_scene.xml')).read_bytes()
    measured={}
    for k in sorted(set(a.files)-{'meta'}):
        first,second=a[k],b[k]
        if not np.array_equal(first,second):raise ValueError('Different arrays '+k)
        digest=hashlib.sha256(first.tobytes()).hexdigest()
        if digest!=hashlib.sha256(second.tobytes()).hexdigest():raise ValueError('Different byte order '+k)
        if k in verify['hashes']:assert verify['hashes'][k]==digest
        measured[k]=digest
    teach=np.load(OUT/(source+'_reference_50hz.npz'))
    md=json.loads(teach['meta'].item())
    assert md['qhash']==meta[0]['qhash']
    assert np.array_equal(teach['ctrl_substeps'].reshape(-1,29),a['ctrl'])
    assert np.array_equal(teach['qpos'],a['qpos'][::10])
    assert np.array_equal(teach['qvel'],a['qvel'][::10])
    assert np.array_equal(teach['chest_normal_N'],a['chest_N'].reshape(-1,10).mean(axis=1))
    assert np.array_equal(teach['action_correction_substeps'].reshape(-1,29),a['pad_delta'])
    result=dict(lead=source,repeat=repeat,time_steps=len(a['t']),reference_frames=len(teach['t']),hashes=measured,
        same_config=equal_config,identical_scene=True,repeat_identical=True,reference_same_commands=True)
    out=OUT/(repeat+'_match.json')
    if out.exists():raise FileExistsError(out.name)
    out.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(source,repeat,len(measured),'state, force, control and diagnostic arrays identical.')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('repeat')
    a=p.parse_args();compare(a.source,a.repeat)
