"""Foreground-consistency camera tracker with bounded temporal prior and global reacquisition."""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

from camera_pose import CameraPose, silhouette
from camera_eval import CameraActor


class RecoveryPose(CameraPose):
    def __init__(self, size=96, bounded=False):
        super().__init__(size)
        self.tick=0
        self.low_visibility=False
        self.bounded=bounded
        self.global_searches=0
        self.invalid_evidence_crops=0
        self.first_invalid_evidence_frame=None

    def estimate(self, rgb):
        red, green, blue = rgb.astype(float).transpose(2,0,1)
        chroma = red - np.maximum(green, blue)
        observed = np.clip(chroma / 153., 0., 1.)
        ys,xs = np.nonzero(observed > .45)
        count=len(xs)
        # Shadows, sidewalls and robot surfaces carry less evidence about the shape
        # of the horizontal top face than saturated red and clean white tabletop.
        weight = np.where((red>247) & ((chroma>4) | (np.minimum(green,blue)>250)), 1.,
                          np.where(chroma>25., .45, .05))
        self.tick += 1
        if count < 12 and self.last is not None:
            self.low_visibility=True
            return self.world_pose(self.last)

        radius = max(20, int(np.ceil(.15*self.scale)))
        bounds = (0, self.size-1, 0, self.size-1)
        if self.bounded and count >= 12:
            x1,x2 = np.percentile(xs,[2,98]); y1,y2 = np.percentile(ys,[2,98])
            if x2-x1 < 2*radius and y2-y1 < 2*radius:
                bounds = (max(0,int(x2-radius)), min(self.size-1,int(x1+radius)),
                          max(0,int(y2-radius)), min(self.size-1,int(y1+radius)))
        xmin,xmax,ymin,ymax = bounds

        def coverage(p):
            if not count:
                return 0.
            mask=silhouette(xs-p[0],ys-p[1],p[2],self.scale)
            return np.mean(mask)

        def refine(p):
            cx, cy=np.round(p[:2]).astype(int)
            yy,xx=np.mgrid[max(cy-24,0):min(cy+25,self.size),max(cx-24,0):min(cx+25,self.size)]
            target=observed[yy,xx]; w=weight[yy,xx]
            def residual(a):
                return ((silhouette(xx-a[0], yy-a[1], a[2], self.scale)-target)*w).ravel()
            return least_squares(residual,p,max_nfev=12,ftol=2e-4).x

        def evidence(p):
            cx,cy=np.round(p[:2]).astype(int)
            x0,x1=max(cx-22,0),min(cx+23,self.size)
            y0,y1=max(cy-22,0),min(cy+23,self.size)
            # The unconstrained least-squares fit can leave the entire image.
            # This crop would have a negative dimension and gives no evidence.
            if x1 < x0 or y1 < y0:
                self.invalid_evidence_crops+=1
                if self.first_invalid_evidence_frame is None:
                    self.first_invalid_evidence_frame=self.tick
                return -np.inf
            yy,xx=np.mgrid[y0:y1,x0:x1]
            top=silhouette(xx-p[0],yy-p[1],p[2],self.scale)
            # Reduction in the weighted image residual compared with an empty scene.
            return np.sum(weight[yy,xx]**2 * (2*observed[yy,xx]-top)*top)

        local = None
        if self.last is not None and xmin<=self.last[0]<=xmax and ymin<=self.last[1]<=ymax:
            local=refine(self.last)
        search=(local is None or coverage(local)<.90 or
                (self.low_visibility and count>=145) or self.tick%8==0)
        best=local
        if search:
            self.global_searches+=1
            votes = weight**2 * (2*observed-1)
            candidates=[]
            for a,template in self.templates:
                matches=fftconvolve(votes, template[::-1,::-1], mode='same')
                valid=matches[ymin:ymax+1,xmin:xmax+1]
                dy,dx=np.unravel_index(valid.argmax(), valid.shape)
                y,x=ymin+dy,xmin+dx
                candidates.append((matches[y,x],np.array([float(x),float(y),a])))
            best_score=-np.inf
            for p in ([local] if local is not None else [])+[refine(x[1]) for x in sorted(candidates,key=lambda x:-x[0])[:3]]:
                penalty=0.
                if self.last is not None:
                    # A large displacement never disqualifies clear image evidence.
                    angle=abs(np.angle(np.exp(1j*(p[2]-self.last[2]))))
                    penalty=min(4., .15*np.linalg.norm(p[:2]-self.last[:2])+angle)
                score=evidence(p)-penalty
                if self.bounded:
                    score += 24 * coverage(p)
                if score>best_score:
                    best_score,best=score,p
            if best_score == -np.inf:
                # Each template's coarse peak is an actual pixel inside the search bounds.
                best=max(candidates,key=lambda item:item[0])[1]
        self.low_visibility=count<145
        self.last=best
        return self.world_pose(best)


class RecoveryActor(CameraActor):
    def __init__(self, model, seed=21, mode='greedy'):
        super().__init__(model,seed,mode)
        self.tracker=RecoveryPose()


class BoundedRecoveryActor(CameraActor):
    def __init__(self, model, seed=21, mode='greedy'):
        super().__init__(model,seed,mode)
        self.tracker=RecoveryPose(bounded=True)
