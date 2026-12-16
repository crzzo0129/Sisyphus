"""Confirm source, raw data provenance and contact/moment summary for the matched run."""
from pathlib import Path
import hashlib,json,argparse
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def report(s):return json.loads((OUT/(s+'.json')).read_text(encoding='utf8'))

def check(archive):
    output=OUT/(archive+'.json')
    if output.exists():raise FileExistsError(output)
    prior=report('pressure_evidence')
    for k,digest in prior['files'].items():assert sha(ROOT.parents[1]/k)==digest
    for k,digest in prior['reports'].items():assert sha(OUT/k)==digest
    data=report('sag17')
    pair=report(data['pair'])
    assert data['pair']=='matching_pressure'
    assert data['runs']['relay']['windows']['approach']==data['runs']['control']['windows']['approach']
    for key in ('control','relay'):
        entry=data['runs'][key]
        case=entry['name']
        assert entry['state_steps']==41250
        assert entry['contact_replay_peak_error_N']<1.e-4
        assert entry['qhash']==pair[key]['qhash']==prior['rows'][case]['digests']['qpos']
        assert pair[key]['frames']==entry['windows']['grade']['frames']==2660
        assert entry['windows']['grade']['anterior_to_sole_fraction']==1.
        assert abs(entry['windows']['terminal']['ahead_of_vertical_center_mm']['mean'])<.001
        for block in entry['windows'].values():
            assert block['moment_residual_Nm']['rms']<.50
            assert block['force_residual_N']['mean']<1.
    files={(ROOT/f).relative_to(ROOT.parents[1]).as_posix():sha(ROOT/f)
           for f in ['BALANCE.md','push_balance.py','balance_chart.py','balance_archive.py']}
    reports={f:sha(OUT/f) for f in ['sag17.json','sag17.png']}
    assert b'Users' not in (OUT/'sag17.json').read_bytes()
    evidence=dict(files=files,reports=reports,prior_manifest='gait_seed/crest/outputs/pressure_evidence.json',
                  prior_hash=sha(OUT/'pressure_evidence.json'),
                  notes='Files use the directory containing gait_seed as their root. Reports are under gait_seed/crest/outputs. Original workstation hashes only.')
    output.write_text(json.dumps(evidence,indent=2),encoding='utf8')
    print(output.name,len(files),len(reports))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive')
    check(p.parse_args().archive)
