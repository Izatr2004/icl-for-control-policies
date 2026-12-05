"""Learn heading evidence from actual partially visible terminal foregrounds and synthetic rotations."""
import numpy as np

from pixel_moments import align,descriptor,foreground,points,to_complex


def recorded_partial_views(paths):
    clouds=[];means=[];goals=[];counts=[]
    for p in paths:
        with np.load(p) as d:
            rgb=d["obs_rgb"];goal=d["obs_goal"][-1];low=np.flatnonzero(d["action"][:,2]<=0)
        if not len(low) or low[-1]>=147:
            continue
        ticks=np.unique(np.linspace(low[-1]+1,149,min(10,149-low[-1]),dtype=int))
        frames=[points(foreground(rgb[t])) for t in ticks]
        valid=[f for f in frames if len(f)>14]
        if valid:
            clear=max(valid,key=len)
            means.append(clear.mean(0));goals.append(goal);counts.append(len(clear));clouds.append(valid)
    return clouds,np.stack(means),np.stack(goals),np.array(counts)


def train_mixture(paths,original):
    views,anchors,goals,counts=recorded_partial_views(paths)
    transform=align(anchors,goals,counts);all_views=[];visible=[]
    for i,frames in enumerate(views):
        for p in frames:
            # A terminal frame supplies the reached goal even while the arm
            # hides some foreground. This centers partial observations using
            # only the requested demonstration goal and the learned alignment.
            z=to_complex((p@transform[:2]+transform[2]-goals[i])/5)
            all_views.append(z)
            if len(p)>=np.quantile(counts,.55):visible.append(len(all_views)-1)
    mass=float(np.median([len(all_views[i]) for i in visible]))
    scale=float(np.median([np.sqrt(np.mean(abs(all_views[i]-all_views[i].mean())**2)) for i in visible]))
    rng=np.random.default_rng(91173);examples=[];labels=[]
    for t in range(48000):
        i=rng.choice(visible) if t%3==0 else rng.integers(len(all_views))
        angle=rng.uniform(-np.pi,np.pi);z=all_views[i]*np.exp(1j*angle)
        if t%3==0:
            axis=((z-z.mean())*np.exp(1j*rng.uniform(-np.pi,np.pi))).real/scale
            if t%2:
                keep=np.abs(axis-rng.uniform(-1.4,1.4))>rng.uniform(.12,.72)
            else:
                keep=axis>rng.uniform(-1.5,.6)
            if sum(keep)>=20:z=z[keep]
        x,shift=descriptor(z,scale,mass)
        examples.append(x);labels.append([np.sin(angle),np.cos(angle),-shift.real,-shift.imag])
    # Normalize the original synthetic-occlusion and actual-partial examples
    # into one common moment basis. The powers follow descriptor's polynomial orders.
    power=np.array([0,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5]+[1]*12)
    factors=(original["scale"]/scale)**power;factors[0]=original["mass"]/mass
    x_old=(original["keys"]*original["std"]+original["mean"])*factors
    rng=np.random.default_rng(15101);ids=rng.choice(len(labels),size=len(x_old),replace=False)
    x=np.concatenate((x_old,np.stack(examples)[ids])).astype(np.float32)
    y=np.concatenate((original["labels"],np.array(labels,np.float32)[ids]))
    mean=x.mean(0);std=x.std(0).clip(.035)
    return dict(transform=transform,scale=scale,mass=mass,keys=(x-mean)/std,labels=y,mean=mean,std=std)
