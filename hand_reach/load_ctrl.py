"""Normal-load floor in the full-body inverse dynamics QP.

This constraint is on planned contact force only. An independently simulated
free sphere provides all realized forces through normal MuJoCo integration.
"""
from whole_search import *
from wbc import HANDS

class Pressure(Controller):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.opt=self.ref.opt
        self.target_N=np.zeros(2)
        self.limit_i=0
    def cost(self,A,b,w):
        # Explicit nominal contact load target at the center of each palm.
        if A is HANDS[0] or A is HANDS[1]:
            i=0 if A is HANDS[0] else 1
            self.target_N[i]=float(np.linalg.norm(b))
            if self.opt.normal_weight and self.target_N[i]>0.:
                n=b/self.target_N[i]
                super().cost(n[None,:]@A,[self.target_N[i]],self.opt.normal_weight)
        super().cost(A,b,w)
    def le(self,G,g):
        if len(g)==6 and np.any(G[-2,47:53]):
            i=0 if np.any(G[-2,47:50]) else 1
            # Scale the force minimum during transfer. The controller only
            # applies a floor to active contacts, never to the swing hand.
            w=min(1.,self.target_N[i]/67.2)
            g=g.copy()
            g[-2]=min(g[-2],self.opt.max_N)
            g[-1]=-min(.95*g[-2],self.opt.min_N*w)
        super().le(G,g)

def plans(test):
    sc,g,k,o=read('ball','b7_5_75')
    if test=='force':
        for count in (7,9):
            for mg,h in itertools.product((20.,35.,47.),(.50,.80,1.)):
                yield f'n{count}m{mg:g}h{int(100*h)}',sc,g,replace(k,follow_pos=h),Pad(count=count,min_N=mg)
    elif test=='cost':
        for count in (7,9):
            for wt,h in itertools.product((.04,.08,.16),(.6,.9,1.1)):
                yield f'n{count}w{int(wt*100):02d}h{round(h*100)}',sc,g,replace(k,follow_pos=h),Pad(count=count,normal_weight=wt)
    elif test=='delay2':
        for count in (7,9):
            for delay,ds in itertools.product((.035,.05,.075,.10),(.15,.17)):
                yield f'n{count}p{round(delay*1000)}d{round(ds*1000)}',sc,replace(g,phase_delay=delay,hand_ds=ds),k,Pad(count=count,min_N=22.)
    else:raise ValueError(test)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--duration',type=float,default=4.2)
    ap.add_argument('--save',action='store_true')
    args=ap.parse_args()
    pool(args.name,plans(args.name),args.duration,args.save,ctlcls=Pressure)
