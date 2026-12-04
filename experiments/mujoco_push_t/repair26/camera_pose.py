"""Estimate the planar T pose from overhead RGB, using the calibrated camera and T dimensions."""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import fftconvolve


def silhouette(x, y, angle, scale):
    """Antialiased occupancy of the two rectangles, in overhead image pixel coordinates."""
    c, s = np.cos(angle), np.sin(angle)
    u, v = c*x - s*y, -s*x - c*y
    bar = np.maximum(np.abs(u) - .10*scale, np.abs(v + .0375*scale) - .025*scale)
    stem = np.maximum(np.abs(u) - .025*scale, np.abs(v - .0625*scale) - .075*scale)
    return np.clip(.5 - np.minimum(bar, stem), 0., 1.)


class CameraPose:
    def __init__(self, size=96):
        self.size = size
        self.scale = size / (2 * (.86 - .040) * np.tan(np.deg2rad(49)/2))
        yy, xx = np.mgrid[-21:22,-21:22]
        self.templates = [(a, silhouette(xx, yy, a, self.scale))
                          for a in np.arange(-np.pi, np.pi, np.pi/12)]
        self.last = None

    def estimate(self, rgb):
        red, green = rgb[...,0].astype(float), rgb[...,1].astype(float)
        chroma = red - green
        observed = np.clip(chroma / 153., 0., 1.)
        # Only the red top surface and clear tabletop constrain pixels. Arm/shadow
        # pixels can hide the T, and darker red sidewalls belong to a different plane.
        weights = np.where(red >= 238, 1., np.where(chroma > 25., .24, .06))
        if np.count_nonzero(chroma > 45) < 25 and self.last is not None:
            return self.world_pose(self.last)

        def fit(start):
            x, y = np.round(start[:2]).astype(int)
            y0, y1 = max(0,y-26), min(self.size,y+27)
            x0, x1 = max(0,x-26), min(self.size,x+27)
            yy, xx = np.mgrid[y0:y1,x0:x1]
            target = observed[y0:y1,x0:x1]
            w = weights[y0:y1,x0:x1]
            def residual(p):
                return ((silhouette(xx-p[0], yy-p[1], p[2], self.scale) - target)*w).ravel()
            return least_squares(residual, start, max_nfev=15, ftol=2e-4, xtol=1e-5).x

        def coarse():
            evidence = weights**2*(2*observed - 1)
            best = -np.inf
            for a, mask in self.templates:
                corr = fftconvolve(evidence, mask[::-1,::-1], mode='same')
                if self.last is not None:
                    # In 100 ms the block cannot teleport across the table.
                    yy, xx = np.ogrid[:self.size, :self.size]
                    corr -= .13*((xx-self.last[0])**2 + (yy-self.last[1])**2)
                y, x = np.unravel_index(corr.argmax(), corr.shape)
                if corr[y,x] > best:
                    best, guess = corr[y,x], np.array([float(x),float(y),a])
            return guess

        guess = self.last
        if guess is not None:
            yy, xx = np.nonzero(observed > .65)
            if len(xx):
                inside = silhouette(xx-guess[0], yy-guess[1], guess[2], self.scale)
                if inside.mean() < .65:
                    guess = None
        self.last = fit(coarse() if guess is None else guess)
        return self.world_pose(self.last)

    def world_pose(self, pixels):
        center = (self.size-1)/2
        xy = np.array([.46 + (pixels[0]-center)/self.scale, -(pixels[1]-center)/self.scale])
        return xy, float(np.arctan2(np.sin(pixels[2]), np.cos(pixels[2])))
