"""Aggregate the two early handover modes, including actual joint torques."""
from audit_bend import *
from compare_transfer import compare

def run(source,dist=True):
    name=source+'_hands'
    note=json.loads((folder/(source+'.json')).read_text(encoding='utf8'))['summary']
    actual=actual_torque(source)
    check_motion(actual)
    h=json.loads((folder/(name+'.json')).read_text(encoding='utf8'))['summary']
    if h['status']!='complete':
        print(name,'unstable',h);return
    hands=actual_torque(name)
    check_motion(hands,anchor=note['touch'])
    if dist:
        for case in (hands,actual):inspect(case)
    compare(actual,hands,source+'_work')
if __name__=='__main__':
    for src in sys.argv[1:]:run(src)
