"""Screen candidate seam phases by distances to *recorded* loaded foot corners.

No dynamic feasibility can be inferred from this fixed-trace geometric
screen. Every selected geometry must be regenerated and re-audited.
"""
from relay_verify import open_case,mj,np,OUT
import argparse

def corners(name):
    m,s,sc,meta,x=open_case(name)
    q=x['qpos'];N=x['sole_metrics'][:,:,0]
    foot=[m.geom(k+'_foot').id for k in ('left','right')]
    d=mj.MjData(m)
    X=np.array([[i,j,-1.] for i in (-1.,1.) for j in (-1.,1.)])
    rows=[]
    for end,k in [(s.begin,0),(s.end,1)]:
        o,B=s.frame(end)
        loc=(q[:,:3]-o)@B[:,0]
        for i in np.flatnonzero((loc>-.36)&(loc<.91)):
            d.qpos[:]=q[i];mj.mj_kinematics(m,d)
            for j,f in enumerate(foot):
                if N[i,j]<5.:continue
                b=int(m.geom_bodyid[f])
                R=np.empty(9);mj.mju_quat2Mat(R,m.geom_quat[f])
                corner=m.geom_pos[f]+(X*m.geom_size[f])@R.reshape(3,3).T
                world=d.xpos[b]+corner@d.xmat[b].reshape(3,3).T
                local=(world-o)@B
                for a,_,z in local:
                    if abs(a)>.16:continue
                    height=z+(.5*a*a/s.radius if (a>0.)!=bool(k) else 0.)
                    if height<.00075:rows.append((a+s.begin,k,j,N[i,j],height))
    return np.asarray(rows)

def score(names,start=7.60,stop=7.76):
    data=[corners(n) for n in names]
    scores=[]
    for apex in np.arange(start,stop+.0001,.001):
        margin=[]
        for c in data:
            margin.extend((1.e3*np.abs(c[c[:,1]==k,0]-apex)).min() for k in [0,1])
        scores.append((min(margin),apex,*margin))
    chosen=[]
    for row in sorted(scores,reverse=True):
        if any(abs(z-row[1])<.0075 for z in chosen):continue
        chosen.append(row[1])
        print('min mm, apex m, margins',*(round(float(x),3) for x in row))
        if len(chosen)==10:break

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+')
    a=p.parse_args();score(a.names)
