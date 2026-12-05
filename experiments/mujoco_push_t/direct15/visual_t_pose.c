/* Fit the published shape to a real overhead RGB image. Positions below are image
 * pixels, with y increasing down; angles are in the world's positive-y-up frame.
 * This module consumes only a foreground/background evidence image and its last fit. */
#include <math.h>
#include <stddef.h>

#define SIZE 96
#define ANGLES 72
#define RADIUS 21
#define ROWS (2 * RADIUS + 1)
#define PI 3.14159265358979323846
static short left[ANGLES][ROWS][2], right[ANGLES][ROWS][2], intervals[ANGLES][ROWS];
static int initialized;
static const double ppm = 128.6;

static double section(double u, double v, double cx, double cy, double hx, double hy) {
    return fmin(hx - fabs(u - cx), hy - fabs(v - cy));
}

static double margin(double dx, double dy, double c, double s) {
    double u = dx*c - dy*s, v = -dx*s - dy*c;
    double top = section(u, v, 0., -.0375*ppm, .10*ppm, .025*ppm);
    double stem = section(u, v, 0., .0625*ppm, .025*ppm, .075*ppm);
    return fmax(top, stem);
}

static void templates(void) {
    for (int a=0; a<ANGLES; ++a) {
        double c=cos(2*PI*a/ANGLES), s=sin(2*PI*a/ANGLES);
        for (int y=-RADIUS; y<=RADIUS; ++y) {
            int row=y+RADIUS, previous=0, n=0;
            for (int x=-RADIUS; x<=RADIUS; ++x) {
                int on=margin(x,y,c,s)>=0.;
                if (on && !previous) left[a][row][n]=x;
                if (!on && previous) right[a][row][n++]=x;
                previous=on;
            }
            intervals[a][row]=n;
        }
    }
    initialized=1;
}

static double prior(double x, double y, double a, const double *prev, double strength) {
    double dx=x-prev[0], dy=y-prev[1];
    return strength*(dx*dx + dy*dy + 45.*(1.-cos(a-prev[2])));
}

static double coarse(float integral[SIZE][SIZE+1], int x, int y, int angle) {
    double total=0.;
    for (int j=0; j<ROWS; ++j) {
        int iy=y+j-RADIUS;
        if (iy<0 || iy>=SIZE) continue;
        for (int k=0; k<intervals[angle][j]; ++k) {
            int lo=x+left[angle][j][k], hi=x+right[angle][j][k];
            if (lo<0) lo=0;
            if (hi>SIZE) hi=SIZE;
            if (lo<hi) total+=integral[iy][hi]-integral[iy][lo];
        }
    }
    return total;
}

static double smooth(const float *img, const double p[3], const double prev[3], double strength) {
    double sum=-prior(p[0],p[1],p[2],prev,strength), c=cos(p[2]), s=sin(p[2]);
    int x0=fmax(0, (int)p[0]-RADIUS), x1=fmin(SIZE-1,(int)p[0]+RADIUS);
    int y0=fmax(0, (int)p[1]-RADIUS), y1=fmin(SIZE-1,(int)p[1]+RADIUS);
    for (int y=y0; y<=y1; ++y) for (int x=x0; x<=x1; ++x) {
        double m=margin(x-p[0],y-p[1],c,s);
        if (m>-.7) sum+=img[y*SIZE+x]*fmin(1.,(m+.7)/1.4);
    }
    return sum;
}

void estimate(const float *img, int has_previous, double prev[3], double result[3]) {
    if (!initialized) templates();
    float integral[SIZE][SIZE+1];
    int count=0; double cx=0., cy=0.;
    for (int y=0; y<SIZE; ++y) {
        integral[y][0]=0.;
        for (int x=0; x<SIZE; ++x) {
            float v=img[y*SIZE+x];
            integral[y][x+1]=integral[y][x]+v;
            if (v>.25) {count++;cx+=x;cy+=y;}
        }
    }
    if (count<12 && has_previous) {
        for (int k=0;k<3;++k) result[k]=prev[k];
        return;
    }
    cx=count?cx/count:47.5;cy=count?cy/count:47.5;
    double strength=has_previous ? (count<150?.65:.22) : 0., best=-1e20;
    /* Local search follows changes in the visible silhouette; redo a wider
     * image search if an initial fit is missing or visibly inconsistent. */
    for (int pass=0; pass<2; ++pass) {
        int narrow=(pass==0 && has_previous);
        if (pass==1 && (!has_previous || best>=fmin(count,290)*.64)) break;
        int mx=lround(narrow?prev[0]:cx), my=lround(narrow?prev[1]:cy);
        int radius=narrow?5:16, stride=narrow?1:2;
        int ma=narrow?lround(prev[2]*ANGLES/(2.*PI)):0;
        int lo=narrow?-5:0, hi=narrow?5:ANGLES-1, jump=narrow?1:2;
        for (int da=lo; da<=hi; da+=jump) {
            int ai=((da+ma)%ANGLES+ANGLES)%ANGLES;
            double a=ai*2.*PI/ANGLES;
            for (int y=my-radius; y<=my+radius; y+=stride) for (int x=mx-radius; x<=mx+radius; x+=stride) {
                double v=coarse(integral,x,y,ai)-prior(x,y,a,prev,strength);
                if(v>best) {best=v;result[0]=x;result[1]=y;result[2]=a;}
            }
        }
    }
    /* Subpixel refinement preserves orientation and placement near the goal. */
    best=smooth(img,result,prev,strength);
    for (int scale=0; scale<3; ++scale) {
        for (int rep=0;rep<2;++rep) for (int k=0;k<3;++k) {
            double origin=result[k], step=(k==2?.085:.8)/(1<<scale), winner=origin;
            for (int direction=-1;direction<=1;direction+=2) {
                result[k]=origin+direction*step;
                double v=smooth(img,result,prev,strength);
                if (v>best) {best=v;winner=result[k];}
            }
            result[k]=winner;
        }
    }
}
