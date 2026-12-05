"""Causal posterior over headings inferred from augmented real foreground moments."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from env import CENTER
from pixel_moments import MomentEncoder, descriptor, foreground, points, real_pair, to_complex


class CircularMoments(MomentEncoder):
    bins=48

    def __init__(self,data):
        super().__init__(data)
        angle=np.arctan2(self.labels[:,0],self.labels[:,1])
        bins=np.mod(np.rint(angle*self.bins/(2*np.pi)).astype(int),self.bins)
        self.angles=np.arange(self.bins)*2*np.pi/self.bins
        self.tables=[]
        for b in range(self.bins):
            ids=np.flatnonzero(bins==b)
            self.tables.append((cKDTree(data["keys"][ids]),ids))

    def reset(self):
        super().reset()
        self.posterior=None
        self.raw_center=None
        self.previous_size=0

    def feature(self,mask):
        uv=points(mask)
        if len(uv)<12:
            return None
        z=to_complex(CENTER+(uv@self.transform[:2]+self.transform[2])/5)
        x,center=descriptor(z,self.scale,self.mass)
        return (x-self.mean)/self.std, real_pair(center),len(uv)

    def evidence(self,x):
        # Vectorized over all frames for offline demonstrations, the exact same
        # call also supports one live frame. Uniform angle bins prevent narrow
        # visibility from irreversibly removing alternatives before the next image.
        distances=[];shifts=[]
        for table,ids in self.tables:
            d,i=table.query(x,k=4)
            w=np.exp(-2*(d-d[:,:1])/np.maximum(d[:,-1:]-d[:,:1],.05))
            w/=w.sum(axis=1,keepdims=True)
            distances.append(d[:,0])
            shifts.append(np.sum(w[:,:,None]*self.labels[ids[i],2:],axis=1))
        d=np.stack(distances,axis=1)
        likelihood=np.exp(-4*(d/np.maximum(d.min(axis=1,keepdims=True),.8)-1))
        return likelihood,np.stack(shifts,axis=1)

    def advance(self,mask,pro,goal,feature,likelihood,shifts):
        if self.previous_mask is None or not np.array_equal(mask,self.previous_mask):
            if feature is not None:
                _,center,mass=feature
                if self.posterior is not None:
                    prior=.998*gaussian_filter1d(self.posterior,1.5,mode="wrap")+.002/self.bins
                    posterior=prior*likelihood
                else:
                    posterior=likelihood.copy()
                posterior/=posterior.sum()
                self.posterior=posterior
                vector=posterior@np.exp(1j*self.angles)
                self.heading=np.array([vector.imag,vector.real])/max(abs(vector),1e-8)
                estimate=center+posterior@shifts
                if self.raw_center is not None:
                    common=np.count_nonzero(mask & self.previous_mask)
                    added=mass-common;lost=self.previous_size-common
                    # When most changed pixels merely vanish behind the arm,
                    # the visible centroid movement is a poor translation signal.
                    balanced=1.-abs(added-lost)/max(1,added+lost)
                    prior_xy=self.xy+(center-self.raw_center)*balanced
                    gain=.02+.85*np.clip(mass/self.mass,0,1)**5
                    estimate=prior_xy*(1-gain)+estimate*gain
                self.xy=estimate;self.raw_center=center;self.previous_size=mass
            if self.xy is None:
                self.xy=pro[12:14].copy();self.heading=np.array([0.,1.])
            self.previous_mask=mask
        return np.r_[5*(pro[12:14]-self.xy),10*pro[14],5*(CENTER+goal/5-self.xy),self.heading].astype(np.float32)

    def observe(self,image,proprio,goal):
        mask=foreground(image);info=self.feature(mask)
        if info is not None:
            likelihood,shift=self.evidence(info[0][None])
            return self.advance(mask,proprio,goal,info,likelihood[0],shift[0])
        return self.advance(mask,proprio,goal,None,None,None)

    def trajectory(self,images,proprio,goals):
        self.reset()
        masks=[foreground(im) for im in images]
        info=[self.feature(mask) for mask in masks]
        valid=[x[0] for x in info if x is not None]
        evidence=iter(zip(*self.evidence(np.stack(valid)))) if valid else iter(())
        rows=[]
        for mask,pro,g,x in zip(masks,proprio,goals,info):
            likelihood,shift=next(evidence) if x is not None else (None,None)
            rows.append(self.advance(mask,pro,g,x,likelihood,shift))
        return np.stack(rows)
