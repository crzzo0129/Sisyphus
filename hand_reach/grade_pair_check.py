"""Compare a paired sensitivity test after independent control-only replay."""
from transfer_check import check_motion
from transfer_clearance import inspect
from compare_transfer import compare,read
import argparse

def run(tag,stride=1):
    j=read(tag+'_pair_run')
    h=tag+'_hybrid';a=tag+'_hands'
    if not j.get('hands'):
        print(tag,'No handover gate was crossed. Both modes have the same control inputs before the gate.')
        return
    for key in ('hybrid','hands'):
        record=j[key]
        if record['status']!='complete' or record['other']>1e-6 or record['qmin']<0.:
            print(tag,'Rejected paired performance claim:',key,record)
            return
    if j['hybrid']['touch'] is None or j['hands']['touch'] is not None:
        print(tag,'Contact roles did not separate as intended')
        return
    for name,anchor in ((h,None),(a,j['hybrid']['touch'])):
        result=check_motion(name,anchor=anchor)
        if stride>0:inspect(name,stride)
    return compare(h,a,tag+'_work')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--stride',type=int,default=1)
    args=ap.parse_args()
    run(args.tag,args.stride)
