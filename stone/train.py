"""PPO on full body 29 position targets. No frozen gait policy."""
import argparse
from dataclasses import asdict
import json, math, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .engine import Engine, Scene
from .task import make_task, Task

def mlp(n,h,out,size):
    blocks=[]
    for w in (h,h,h//2):
        f=nn.Linear(n,w)
        nn.init.orthogonal_(f.weight,math.sqrt(2))
        nn.init.zeros_(f.bias)
        blocks.extend((f,nn.ELU()))
        n=w
    last=nn.Linear(n,out)
    nn.init.orthogonal_(last.weight,size)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*blocks,last)

class Net(nn.Module):
    def __init__(self,obs,h):
        super().__init__()
        self.actor=mlp(obs,h,29,.02)
        self.critic=mlp(obs,h,1,1.)
    def forward(self,x):
        return self.actor(x),self.critic(x).squeeze(-1)

def logp(a,mu,std):
    return -.5*(((a-mu)/std)**2).sum(-1)

def save(file,model,opt,meta):
    tmp=file.with_suffix('.partial')
    info=dict(meta,model=model.state_dict(),optimizer=opt.state_dict())
    torch.save(info,tmp)
    os.replace(tmp,file)

def episode_stats(info):
    avg=info.mean(dim=(0,1))
    mask=info[:,:,-1]
    count=mask.sum()
    complete=(info*mask[:,:,None]).sum((0,1))/count.clamp(min=1.)
    return torch.cat((avg,complete,count[None]))

def run(a):
    torch.set_num_threads(a.torch_threads)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if a.device.startswith('cuda'):
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision('high')
        print('GPU',torch.cuda.get_device_name(),torch.__version__,flush=True)
    N,T=a.worlds,a.roll
    B=N*T
    dev=a.device
    vest=False
    head=a.mode not in ['chest','back']
    if a.inputs!='full' and not a.motion:
        raise ValueError('measurement ablations require a transfer sequence')
    course=None
    pivot=None
    if a.motion:
        from .motion import read
        ref=read(a.motion)['meta']
        a.mode,a.period=ref['mode'],ref['period']
        vest,head=ref['vest'],ref['head']
        course=ref.get('grade')
        if ref.get('task')=='pivot':
            pivot=ref['plant']
            if a.pivot_floor:pivot={**pivot,'ball_tau':a.pivot_floor}
            if a.pivot_impedance:pivot={**pivot,'ball_impedance':[float(k) for k in a.pivot_impedance.split(',')]}
            if a.alternate or a.handover or a.landing or a.deck_weight or a.inputs=='tactile':
                raise ValueError('Pivot has its own contact identities and support rewards')
        if course and course.get('kind')=='arc_crest' and a.slope_span:
            raise ValueError('Varying gravity would tilt the platform')
        if a.inputs!='full' and a.mode!='transfer':
            raise ValueError('measurement ablations require transfer mode')
    sc=Scene(course=course,pivot=pivot,slope=a.slope,mass=a.mass,head=head,torso_mesh=a.torso_mesh,vest=vest,body_mu=a.body_mu,
             dt=a.dt,iterations=a.physics_iters,hand_mu=a.mu,wrist=a.wrist,
             compliance=a.pad_tau,ball_tau=a.ball_tau,sole_tau=a.sole_tau,pad_shape=a.pad_shape,body_tau=a.body_tau,shear_tau=a.shear_tau,matched=a.matched)
    if a.burden<0 or (a.burden and (pivot or a.mode!='transfer' or not a.deck_weight)):
        raise ValueError('Burden regularization requires an ascent to the deck')
    if a.contact_window not in (0,1) or (a.contact_window and (pivot or a.mode!='transfer' or not a.load_weight)):
        raise ValueError('Windowed contact requires a pressure-measured ascent')
    if a.touchdown and (a.touchdown<0. or not a.load_weight or pivot or a.mode!='transfer'):
        raise ValueError('Touchdown penalty requires a contact-tracked ascent')
    if a.inputs=='tactile' and not a.load_weight:
        raise ValueError('A contact gauge must be enabled')
    if a.alternate and a.mode!='transfer':
        raise ValueError('paired references require a transfer sequence')
    if a.assurance and (not a.load_weight or a.mode!='transfer' or a.assurance<0):
        raise ValueError('assurance needs a transfer task and pressure sensing')
    if a.deck_weight and (not course or course.get('kind')!='arc_crest' or a.deck_weight<0 or a.inputs not in ('full','kinematic')):
        raise ValueError('terminal stance curriculum needs a fixed summit and full or leg-kinematic measurements')
    if a.lateral_power and (a.inputs!='kinematic' or a.lateral_power not in (1,2,3,4)):
        raise ValueError('support weighting needs a leg-state actor and powers 1 through 4')
    if a.reserve and a.mode!='transfer':raise ValueError('Reserve requires a transfer policy')
    if (a.mentor or a.asymmetric or a.reset_jitter or a.mobility or a.landing) and a.mode!='transfer':
        raise ValueError('Transfer task required')
    if a.handover<0 or (a.handover and (a.mode!='transfer' or not a.load_weight or not vest)):
        raise ValueError('Handover tracking requires measured vest contacts')
    if a.landing<0 or (a.landing and not a.load_weight):raise ValueError("Landing requires contact measurements")
    if a.mobility<0 or a.reset_jitter<0 or a.imitate<0 or (bool(a.imitate)!=bool(a.mentor)):
        raise ValueError('Check jitter, mentor and imitation arguments')
    if a.exchange<0 or (a.exchange and not (a.handover and a.deck_weight)):
        raise ValueError("Exchange scoring requires a planned handover on a rounded summit")
    task=Task(burden=a.burden,contact_window=a.contact_window,touchdown=a.touchdown,balance_gain=a.balance_gain,servo_gain=a.servo_gain,exchange=a.exchange,handover=a.handover,landing=a.landing,mobility=a.mobility,reset_jitter=a.reset_jitter,reserve=a.reserve,lateral_power=a.lateral_power,deck_weight=a.deck_weight,assurance=a.assurance,alternate=a.alternate,inputs=a.inputs,mode=a.mode,speed=a.speed,period=a.period,horizon=a.horizon,prior=a.prior,noise=a.noise,
              action_scale=a.scale,style=a.style,gait=a.gait,moving_init=a.moving,smooth=a.smooth,
              load_weight=a.load_weight,slip_weight=a.slip_weight,motion=a.motion,drive=a.drive,min_speed=a.min_speed,risk=a.risk,release=a.release,contact_slip=a.contact_slip,pacing=a.pacing)
    path=Path(a.out).resolve()
    path.mkdir(exist_ok=True,parents=True)
    log=path/'history.jsonl'
    print('SETUP',json.dumps(vars(a)),flush=True)
    domain=None
    if a.shoe_floor and (not course or pivot):raise ValueError('Shoe ablation requires a summit course')
    if a.slope_span or a.mass_span or a.rolling_span_mm or a.shoe_floor:
        from .ensemble import draw,resistance,grip
        domain=draw(sc,N,a.slope_span,a.mass_span,a.seed+8801)
        weights=dict(slope=domain[0],mass=domain[1])
        if a.rolling_span_mm:
            r=resistance(sc,N,a.rolling_span_mm,a.seed+8802)
            weights['rolling_m']=r
            domain=(*domain,r)
        if a.shoe_floor:
            s=grip(sc,N,a.shoe_floor,a.seed+8803)
            weights['shoe_mu']=s
            domain=(*domain,s) if a.rolling_span_mm else (*domain,None,s)
        np.savez(path/'domains.npz',**weights)
    training_scene=sc
    if course and course.get('kind')=='arc_crest' and str(dev).startswith('cuda'):
        from .crest_scene import training_facets
        training_scene=training_facets(sc)
        print('Warp-only static chord approximation',training_scene.course['warp_training'],flush=True)
    engine=Engine(training_scene,N,dev,a.threads,pressure=bool(task.load_weight),domain=domain)
    env=make_task(engine,sc,task)
    print('READY',env.obs_dim,'observations',flush=True)
    model=Net(env.obs_dim,a.width).to(dev)
    opt=torch.optim.Adam([dict(params=model.actor.parameters(),lr=a.lr),dict(params=model.critic.parameters(),lr=a.vlr)],eps=1.e-5)
    start=0
    best=-1e10
    lr=a.lr
    target=a.kl
    if a.resume and (path/'last.pt').exists():
        old=torch.load(path/'last.pt',map_location=dev,weights_only=True)
        if Scene(**old['scene'])!=sc or Task(**old['task'])!=task:
            raise ValueError('incompatible resume')
        model.load_state_dict(old['model'])
        opt.load_state_dict(old['optimizer'])
        start=old['iteration']
        lr=old['lr']
        best=old.get('best',best)
        print('RESUME',start,flush=True)
    elif a.init:
        old=torch.load(a.init,map_location=dev,weights_only=True)
        model.load_state_dict(old['model'])
        if a.fresh_touch:
            if a.inputs!='tactile' or old['task']['inputs']!='inertial':
                raise ValueError('fresh touch requires an inertial parent')
            from .sequence import zero_tactile
            zero_tactile(model.actor)
            zero_tactile(model.critic)
        print('TRANSFER',a.init,flush=True)
    mentor=None
    if a.mentor:
        import hashlib
        parent=torch.load(a.mentor,map_location=dev,weights_only=True)
        parent_cfg=Task(**parent['task'])
        if parent_cfg.inputs!='full' or task.inputs=='full' or bool(task.deck_weight)!=bool(parent_cfg.deck_weight):
            raise ValueError('Mentor needs an unmodified, fully observed reference task')
        for name in ('motion','alternate','smooth','action_scale','prior','horizon'):
            if getattr(parent_cfg,name)!=getattr(task,name):raise ValueError('Mentor mismatch '+name)
        for name,field in ((task.motion,'motion_sha256'),(task.alternate,'alternate_sha256')):
            if name:
                raw=Path(__file__).with_name('cycle_'+name+'.json').read_bytes().replace(b'\r\n',b'\n')
                if hashlib.sha256(raw).hexdigest()!=parent[field]:raise ValueError('Mentor reference changed')
        mentor=mlp(parent['obs_dim'],parent['width'],29,.02).to(dev)
        mentor.load_state_dict({k[6:]:v for k,v in parent['model'].items() if k.startswith('actor.')})
        mentor.eval().requires_grad_(False)
        print('Mentor full-state residuals at student states',a.mentor,a.imitate,flush=True)
    def buf(*shape):return torch.empty((T,N,*shape),device=dev)
    obs,A,old_mu,old_lps,V,reward,done,adv,extras=buf(env.obs_dim),buf(29),buf(29),buf(),buf(),buf(),buf(),buf(),buf(11)
    labels=buf(29) if mentor is not None else None
    privileged=buf(env.obs_dim) if a.asymmetric else None
    num_updates=math.ceil(a.steps/B)
    mb=min(B,a.mb)
    assert B%mb==0
    t0=time.time()
    refhash=__import__('hashlib').sha256(Path(__file__).with_name('reference.json').read_bytes()).hexdigest()
    cfg=dict(scene=asdict(sc),task=asdict(task),width=a.width,obs_dim=env.obs_dim,reference_sha256=refhash,args=vars(a))
    if training_scene is not sc:
        cfg['warp_training']=training_scene.course['warp_training']
    if a.motion:
        source=Path(__file__).with_name('cycle_'+a.motion+'.json')
        cfg['motion_sha256']=__import__('hashlib').sha256(source.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    (path/'args.json').write_text(json.dumps(cfg,indent=2))
    if a.alternate:
        source=Path(__file__).with_name('cycle_'+a.alternate+'.json')
        cfg['alternate_sha256']=__import__('hashlib').sha256(source.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    stats=[]
    for step in range(start+1,num_updates+1):
        fraction=(step-1)/num_updates
        std=a.sigma+(a.end_sigma-a.sigma)*min(1.,fraction/.95)
        with torch.no_grad():
            for t in range(T):
                x=env.observe()
                full=env.observe(privileged=True) if (a.asymmetric or mentor is not None) else None
                if a.asymmetric:
                    privileged[t]=full
                    mu=model.actor(x)
                    val=model.critic(full).squeeze(-1)
                else:mu,val=model(x)
                if mentor is not None:labels[t]=mentor(full)
                raw=mu+std*torch.randn_like(mu)
                obs[t]=x
                A[t]=raw
                old_mu[t]=mu
                old_lps[t]=logp(raw,mu,std)
                V[t]=val
                rew,stop,to,inf=env.step(raw,reset=False)
                # Time limits bootstrap at the last pre-reset state, falls terminate.
                if (step-start)*T>=task.horizon and not getattr(env,'terminal_time',False):
                    rew=rew+a.gamma*to*model.critic(env.observe()).squeeze(-1)
                reward[t]=rew
                env.reset(stop)
                done[t]=stop
                extras[t]=inf
            last=env.observe(privileged=True) if a.asymmetric else env.observe()
            nxt=model.critic(last).squeeze(-1)
            gae=0.
            for t in reversed(range(T)):
                mask=1.-done[t]
                delta=reward[t]+a.gamma*mask*nxt-V[t]
                gae=delta+a.gamma*a.lam*mask*gae
                adv[t]=gae
                nxt=V[t]
            ret=(adv+V).flatten()
            ga=adv.flatten()
            ga=(ga-ga.mean())/(ga.std()+1.e-6)
        states,actions,lp0,mu0=obs.flatten(0,1),A.flatten(0,1),old_lps.flatten(),old_mu.flatten(0,1)
        kl=0.
        vals=0.
        pnorm=0.
        nupdate=0
        for epoch in range(a.epochs):
            perm=torch.randperm(B,device=dev)
            kl_epoch=0.
            for j in range(0,B,mb):
                idx=perm[j:j+mb]
                if a.asymmetric:
                    mu=model.actor(states[idx])
                    y=model.critic(privileged.flatten(0,1)[idx]).squeeze(-1)
                else:mu,y=model(states[idx])
                loss_v=(y-ret[idx]).square().mean()
                ratio=(logp(actions[idx],mu,std)-lp0[idx]).clamp(-12.,12.).exp()
                g=ga[idx]
                loss_pi=-torch.minimum(g*ratio,g*ratio.clamp(.80,1.20)).mean()
                reg=.005*(mu.abs()-1.4).clamp(min=0.).square().mean()
                if mentor is not None:
                    target_actions=labels.flatten(0,1)[idx]
                    # The student alone drives every rollout. Penalize departure
                    # from the mentor, then relax towards task-specific control.
                    imitation=(mu.clamp(-1.8,1.8)-target_actions.clamp(-1.8,1.8)).square().mean()
                    reg=reg+a.imitate*(1.-.8*fraction)*imitation
                loss=loss_pi+.5*loss_v+reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                pn=torch.nn.utils.clip_grad_norm_(model.actor.parameters(),1.)
                torch.nn.utils.clip_grad_norm_(model.critic.parameters(),4.)
                opt.step()
                with torch.no_grad():
                    kl_epoch=kl_epoch+.5*((mu-mu0[idx])/std).square().sum(-1).mean()
                    vals=vals+loss_v.detach()
                    pnorm=pnorm+pn
                    nupdate+=1
            kl=float(kl_epoch.item()/(B//mb))
            if kl>target*2.5: lr=max(a.minlr,lr*.67)
            elif kl<target*.55: lr=min(a.maxlr,lr*1.16)
            opt.param_groups[0]['lr']=lr
            if kl>target*5: break
        stats.append(episode_stats(extras))
        if step<=3 or step%a.log_every==0 or step==num_updates:
            aggregate=torch.stack(stats)
            combined=aggregate.mean(0)
            combined[11:22]=(aggregate[:,11:22]*aggregate[:,22:23]).sum(0)/aggregate[:,22].sum().clamp(min=1.)
            report=combined.cpu().numpy()
            stats.clear()
            if not np.isfinite(report).all() or not engine.check() or not math.isfinite(kl):
                raise ArithmeticError('nonfinite rollout or policy')
            wall=time.time()-t0
            row=dict(it=step,steps=B*step,ctrl_s=int((step-start)*B/wall),wall=round(wall,1),
                     std=round(std,4),kl=round(kl,5),lr=round(lr,8),mse=round(vals.item()/nupdate,4))
            if mentor is not None:
                row['mentor_rmse']=float((labels-old_mu).square().mean().sqrt().item())
            if engine.cuda:
                row['solver_cap_fraction_last_substep']=round(float((engine.solver_niter>=sc.iterations).float().mean().item()),5)
                row['max_nefc_last_substep']=int(engine.nefc.max().item())
                row['candidate_mean_last_substep']=float(engine.ncandidates[0])/N
            for i,name in enumerate(env.metrics):
                row[name]=round(float(report[i]),5)
            row.update(done_length=round(float(report[12]),2),done_progress=round(float(report[13]),4),n_done=round(float(report[-1]),1))
            with log.open('a') as f:
                f.write(json.dumps(row)+'\n')
            print("ITER",json.dumps({k:row[k] for k in ['it','ctrl_s','reward','length','vball','vbody','pitch','kl','done_length','done_progress']}),flush=True)
            score=float(report[0])+.25*min(float(report[1])/max(task.horizon/2,1),1.0)+.20*float(report[3])
            meta=dict(cfg,iteration=step,steps=step*B,lr=lr,best=max(best,score))
            if score>best and step>=min(10,num_updates):
                best=score
                save(path/'best.pt',model,opt,meta)
            if step%a.save_every==0 or step==num_updates or step==1:
                save(path/'last.pt',model,opt,meta)
            if step%a.archive==0 or step==num_updates:
                save(path/f'iter{step:05d}.pt',model,opt,meta)
    print('COMPLETE',num_updates*B,flush=True)

def main():
    ap=argparse.ArgumentParser()
    for k,v in dict(out='runs/debug',mode='hands',device='cuda',worlds=2048,roll=32,steps=60000000,
                    slope=12.,mass=30.,dt=.004,physics_iters=10,speed=.27,period=.88,horizon=600,
                    noise=.004,prior=1.,style=1.,gait=1.,mu=.55,wrist=2.,smooth=.35,scale=1.,moving=.55,
                    motion='',balance_gain=0.,servo_gain=0.,pivot_floor=0.,pivot_impedance='',drive=1.,min_speed=0.,risk=0.,assurance=0.,deck_weight=0.,lateral_power=0,reserve=0.,mentor='',imitate=0.,reset_jitter=0.,mobility=0.,landing=0.,burden=0.,contact_window=0,touchdown=0.,handover=0.,exchange=0.,release=0.,contact_slip=0.,pacing=0.,slope_span=0.,mass_span=0.,rolling_span_mm=0.,shoe_floor=0.,body_mu=.35,pad_tau=.012,pad_shape='sphere',body_tau=.012,shear_tau=0.,sole_tau=.020,ball_tau=.012,load_weight=0.,slip_weight=0.,
                    width=256,sigma=.30,end_sigma=.105,lr=.00045,vlr=.0015,minlr=.000018,maxlr=.001,kl=.024,
                    gamma=.99,lam=.95,epochs=4,mb=8192,threads=4,torch_threads=1,seed=11,
                    log_every=10,save_every=30,archive=250,init='').items():
        ap.add_argument('--'+k.replace('_','-'),dest=k,default=v,type=type(v))
    ap.add_argument('--alternate',default='')
    ap.add_argument('--inputs',choices=['full','robot','inertial','tactile','kinematic'],default='full')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--asymmetric',action='store_true')
    ap.add_argument('--fresh-touch',action='store_true')
    ap.add_argument('--matched',action='store_true')
    ap.add_argument('--torso-mesh',action='store_true')
    run(ap.parse_args())
if __name__=='__main__':main()
