"""A challenge with different mass and slope offsets but the same design index.

The displayed index is a controller heuristic. Equal index does not imply equal
gravitational force or identical nominal loading of the robot.
"""
from phase_sweep import run_variant
from scalar_load import run_scalar
import numpy as np

def matched_conditions():
    return np.asarray([(dm,(level-dm)/4.7,0.) for level in (-.90,0.,.90)
                       for dm in (-.94,-.47,.47,.94)])

def compare(system,maps,mode):
    conditions=matched_conditions()
    tag='phase_matched_'+mode
    if mode=='scalar':return run_scalar(system,maps,tag,conditions)
    if mode=='phase':return run_variant(system,mode,tag,conditions,maps)
    raise ValueError('Use phase or scalar')

if __name__=='__main__':
    from run_phase import prepare
    import sys
    system,maps=prepare()
    for key in sys.argv[1:] or ('phase','scalar'):compare(system,maps,key)
