"""Linear scales and pointwise paired intervals. One panel per student and region."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from design_spec import SOURCES, LABELS, SPLITS

COLORS = ('#195687','#b14913','#007963')
PANELS = {'matched_11':'Shared seed 11', 'state_three_seeds':'State PPO  ·  Seeds 11, 29, 47',
          'three_seeds':'Seeds 11, 29, 47'}
TITLES = {'clock':'One 15-second demonstration', 'prefix':'Growing first-alignment prefix',
          'fixed':'First alignment with 12 resampled pairs', 'nudges':'Independent one-second clips'}


def plot(rows, out):
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','text.color':'#18374a',
                         'axes.labelcolor':'#18374a','axes.spines.top':False,'axes.spines.right':False})
    with PdfPages(out/'standardized.pdf', metadata={'CreationDate':None}) as pdf:
        for panel in dict.fromkeys(r['panel'] for r in rows):
            subset = [r for r in rows if r['panel']==panel]
            for scheme, sample in dict.fromkeys((r['scheme'],r['sample']) for r in subset):
                for metric in ('finish_pct','reach_pct','distance_cm'):
                    page(pdf,out,subset,panel,scheme,sample,metric)


def page(pdf,out,subset,panel,scheme,sample,metric):
    students = [s for s in SOURCES if any(r['student']==s for r in subset)]
    n = len(students)
    fig,axes = plt.subplots(n,2,squeeze=False,figsize=(11,3.1+1.87*n))
    fig.subplots_adjust(left=.105,right=.95,top=1-1.68/fig.get_figheight(),
                        bottom=.98/fig.get_figheight(),wspace=.28,hspace=.62)
    height = fig.get_figheight()
    fig.text(.055,1-.32/height,'MANISKILL PUSH-T     /     FULL-EPISODE TRAINING',weight='bold',color='#007469',size=9)
    fig.text(.95,1-.32/height,PANELS[panel],ha='right',weight='bold',size=10)
    fig.text(.055,1-.74/height,TITLES[scheme],size=20,weight='bold')
    measure = {'finish_pct':'Success at 15 seconds','reach_pct':'Reached at least once',
               'distance_cm':'Final XY distance (cm)'}[metric]
    cohort = 'all assigned demonstrations' if sample=='all' else 'shared first-alignment subset'
    fig.text(.055,1-1.04/height,f'{measure}  ·  {cohort}  ·  Pointwise 95% intervals',size=11)
    for j,split in enumerate(SPLITS):
        for i,src in enumerate(students):
            idx = SOURCES.index(src)
            ax = axes[i,j]
            records = [r for r in subset if (r['region'],r['student'],r['scheme'],r['sample'])==(split,src,scheme,sample)]
            x = np.arange(21)
            y,lo,hi = (np.array([r[metric+s] for r in records]) for s in ('','_lo','_hi'))
            if i==0:
                label = ['Q1–Q3   /   New targets','Q4   /   Held-out targets'][j]
                ax.set_title(label+f"    ·    {records[0]['trials']} trials per point",loc='left',fontsize=10,weight='bold',pad=10)
            ax.set_ylabel(LABELS[idx],size=10,weight='bold',color=COLORS[idx])
            ax.fill_between(x,lo,hi,color=COLORS[idx],alpha=.13,lw=0)
            ax.plot(x,y,'o-',color=COLORS[idx],lw=1.9,ms=3.4,clip_on=False)
            ax.spines[:].set_visible(False)
            ax.grid(axis='y',color='#dce6ed',lw=.8)
            ax.set_axisbelow(True)
            ax.set_xlim(-.3,20.4)
            ax.set_xticks(x[::2])
            ax.tick_params(length=0,pad=4,labelsize=9,colors='#465e70')
            ax.set_ylim(0, max(hi.max()*1.28,.1))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if metric!='distance_cm':
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
            if not hi.any():
                ax.set_yticks([0])
                ax.text(.5,.46,'No observed successes at any point',transform=ax.transAxes,ha='center',size=10)
            unit = ' cm' if metric=='distance_cm' else '%'
            ax.text(.98,.89,f'k = 20     {y[-1]:.2f}{unit}',transform=ax.transAxes,
                    color=COLORS[idx],ha='right',size=10,weight='bold')
    xlabel = 'Number of independent clips' if scheme=='nudges' else 'Fraction of one demonstration shown  (k / 20)'
    fig.text(.53,.46/height,xlabel,ha='center',size=10)
    draws = 'targets only, conditional on seed 11' if panel=='matched_11' else 'targets and training seeds'
    fig.text(.055,.15/height,'Linear scales vary by panel. Shading uses 3,000 paired bootstrap draws of '+draws+'.',size=9,color='#455b70')
    pdf.savefig(fig)
    if (scheme,sample,metric)==('clock','all','finish_pct'):
        fig.savefig(out/(panel+'.png'),dpi=150)
    plt.close(fig)
