"""Prespecified local refinement after the +50/+100/+150 mm series failed.

The nominal case and both limit schedules use exactly the same 10, 20, 30,
40 mm increments above the original target. This script reuses the entire
original solver, audit, and summary. The baseline can be read in both tables.
"""
import argparse
import palm_alt as P

def install():
    P.HEIGHTS=(735,745,755,765,775)
    P.ROOT=P.C.OUTCAP.parent/'palm_fine'
    P.ROOT.mkdir(exist_ok=True)
    P.R.OUTCAP=P.ROOT

def sweep(skip):
    for cap in (25,*P.LEVELS):
        for mode in P.MODES:
            if cap==25 and mode=='prepared':continue
            for h in P.HEIGHTS[1:]:
                if skip and P.name(h,cap,mode).is_file():continue
                P.run(h,cap,mode)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('op',choices=('sweep','audit','summary','contacts'))
    ap.add_argument('--skip-existing',action='store_true')
    opt=ap.parse_args()
    install()
    if opt.op=='sweep':sweep(opt.skip_existing)
    elif opt.op=='audit':P.R.audit('h*')
    elif opt.op=='contacts':
        from height_contact import main
        main(opt.skip_existing,'palm_fine')
    else:P.summarize()
