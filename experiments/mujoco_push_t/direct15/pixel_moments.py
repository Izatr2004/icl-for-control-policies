"""Learn camera alignment and orientation from successful demo images and their visible goals."""
import numpy as np
from scipy.spatial import cKDTree

from env import CENTER


DIRECTIONS = np.exp(-1j*np.arange(12)*2*np.pi/12)
SEED = 517731


def foreground(image):
    im=image.astype(np.int16)
    return im[...,0]-np.maximum(im[...,1],im[...,2])>35


def points(mask):
    y,x=np.nonzero(mask)
    return np.stack((x,y),axis=1)


def to_complex(x):
    return x[...,0]+1j*x[...,1]


def real_pair(z):
    return np.stack((z.real,z.imag),axis=-1)


def descriptor(z,scale,mass):
    mid=z.mean()
    zz=(z-mid)/scale
    radius=zz.real**2+zz.imag**2
    # Complex central moments and the support of the observed foreground
    # along fixed directions. Every feature is a statistic of observed pixels.
    moments=np.array([np.mean(zz**2),np.mean(zz*radius),np.mean(zz**3),
                      np.mean(zz**2*radius),np.mean(zz**4),np.mean(zz*radius**2),np.mean(zz**5)])
    radii=(zz[:,None]*DIRECTIONS).real.max(axis=0)
    return np.r_[len(z)/mass, radius.mean(), real_pair(moments).reshape(-1),radii],mid


def terminal_samples(paths):
    pixels=[];means=[];targets=[]
    for path in paths:
        with np.load(path) as d:
            rgb=d["obs_rgb"]
            commands=d["action"]
            goal=d["obs_goal"][-1]
            low=np.flatnonzero(commands[:,2]<=0.)
            if not len(low) or low[-1]>=148:
                continue
            # Keep the most visible late lifted frame. No task orientation or
            # simulator state appears in these optical labels.
            ticks=np.linspace(low[-1]+1,149,min(6,149-low[-1]),dtype=int)
            masks=[foreground(rgb[t]) for t in ticks]
            cloud=points(max(masks,key=np.count_nonzero))
            if len(cloud)<15:
                continue
            pixels.append(cloud)
            means.append(cloud.mean(axis=0))
            targets.append(goal)
    return pixels,np.array(means),np.array(targets)


def align(centers,goals,counts):
    # The public observation interface scales teacher goal displacements by
    # five. Fit the entire camera-to-goal map on terminal pairs alone.
    design=np.column_stack((centers,np.ones(len(centers))))
    use=counts>=np.quantile(counts,.45)
    for _ in range(5):
        transform=np.linalg.lstsq(design[use],goals[use],rcond=None)[0]
        error=np.linalg.norm(design@transform-goals,axis=-1)
        use=(counts>=np.quantile(counts,.40)) & (error<np.quantile(error,.78))
    return transform


def train_representation(paths,n_examples=16000):
    rng=np.random.default_rng(SEED)
    pixels,centers,goals=terminal_samples(paths)
    counts=np.array([len(p) for p in pixels])
    transform=align(centers,goals,counts)
    visible=np.flatnonzero(counts>=np.quantile(counts,.55))
    clouds=[]
    for i in visible:
        z=to_complex((pixels[i]-centers[i])@transform[:2]/5)
        clouds.append(z-z.mean())
    mass=float(np.median(counts[visible]))
    scale=float(np.median([np.sqrt(np.mean(np.abs(z)**2)) for z in clouds]))
    x=[];y=[]
    for j in range(n_examples):
        source=clouds[rng.integers(len(clouds))]
        angle=rng.uniform(-np.pi,np.pi)
        z=source*np.exp(1j*angle)
        # Augment the actual foreground with generic image-space occlusion.
        # Rotation gives a relative orientation label by construction.
        if j%5:
            direction=np.exp(1j*rng.uniform(-np.pi,np.pi))
            axis=(z*direction).real/scale
            if j%3:
                start=rng.uniform(-1.4,1.4)
                keep=np.abs(axis-start)>rng.uniform(.12,.72)
            else:
                keep=axis>rng.uniform(-1.50,.60)
            if sum(keep)>=20:
                z=z[keep]
        feat,shift=descriptor(z,scale,mass)
        x.append(feat);y.append([np.sin(angle),np.cos(angle),-shift.real,-shift.imag])
    x=np.array(x,dtype=np.float32);y=np.array(y,dtype=np.float32)
    mean=x.mean(axis=0);std=x.std(axis=0).clip(.035)
    return dict(transform=transform,scale=scale,mass=mass,keys=(x-mean)/std,labels=y,mean=mean,std=std)


class MomentEncoder:
    def __init__(self,data):
        self.transform=data["transform"]
        self.scale=float(data["scale"]);self.mass=float(data["mass"])
        self.mean=data["mean"];self.std=data["std"];self.labels=data["labels"]
        self.tree=cKDTree(data["keys"])
        self.reset()

    def reset(self):
        self.previous_mask=None
        self.xy=None
        self.heading=None

    def observe(self,image,proprio,goal):
        mask=foreground(image)
        if self.previous_mask is None or not np.array_equal(mask,self.previous_mask):
            uv=points(mask)
            if len(uv)>=12:
                # Decode observed goal unit into robot motor units only after applying
                # the affine alignment learned from real images and visible goal pairs.
                z=to_complex(CENTER + (uv@self.transform[:2]+self.transform[2])/5)
                feat,center=descriptor(z,self.scale,self.mass)
                d,ids=self.tree.query((feat-self.mean)/self.std,k=40)
                labels=self.labels[ids]
                weights=np.exp(-4*(d-d[0])/max(d[-1]-d[0],.05))
                if self.heading is not None:
                    agreement=labels[:,:2]@self.heading
                    temporal=2.3+3.4*np.clip(1-len(uv)/self.mass,0.,1.)
                    weights*=np.exp(temporal*(agreement-1.))
                weights/=max(weights.sum(),1e-12)
                pred=weights@labels
                direction=pred[:2]
                if self.heading is not None:
                    direction=direction+.25*self.heading
                self.heading=direction/max(np.linalg.norm(direction),1e-6)
                self.xy=real_pair(center)+pred[2:]
            if self.xy is None:
                # Exceptional fully occluded first frame: use only observed tip.
                self.xy=proprio[12:14].copy();self.heading=np.array([0.,1.])
            self.previous_mask=mask
        return np.r_[5*(proprio[12:14]-self.xy),10*proprio[14],
                     5*(CENTER+goal/5-self.xy),self.heading].astype(np.float32)
