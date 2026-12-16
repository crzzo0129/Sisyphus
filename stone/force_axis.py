"""Compute sagittal annotated movie data by independent command re-integration."""
import json,argparse,sys
import numpy as np
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'gait_seed'/'crest'
OUT=ROOT/'outputs'
def extract(report='sag17'):
    sys.path.insert(0,str(ROOT))
    from push_balance import replay
    d=json.loads((OUT/(report+'.json')).read_text(encoding='utf8'))
    store={}
    for tag in ('control','relay'):
        row=d['runs'][tag]
        name=row['name']
        def capture(values):
            assert values.shape[1]==25
            store[tag]=values.copy()
        obs=replay(name,{'view':(11.,32.1),'grade':(19.78,25.1)},callback=capture)
        assert row['qhash']==obs['qhash']
        for k in ('body_pitch_deg','weight_moment_Nm','ball_reaction_Nm',
                  'ahead_of_vertical_center_mm','ahead_of_leading_sole_mm'):
            np.testing.assert_allclose(row['windows']['grade'][k]['mean'],obs['windows']['grade'][k]['mean'],atol=1.e-8)
    np.testing.assert_array_equal(store['control'][:7740],store['relay'][:7740])
    np.savez_compressed(OUT/(report+'_timed.npz'),**store,meta=json.dumps(d))
    print('validated',report)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--report',default='sag17')
    extract(p.parse_args().report)
