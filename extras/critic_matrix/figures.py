"""Presentation plots, with a panel and denominator printed inside every figure."""
from statistics import mean

import numpy as np

from tier1.common import safe_write
from .design import core, WIDTHS, HALF, LABEL, END, COUNTS, depth

PARENTS=('Fast','Living2','Mix2')
DISPLAY={'Fast':'Fast Living','Mix2':'Mix2','Living2':'Living2'}
COLORS={64:'#ff925e',128:'#54defa',256:'#c7a0ff'}
SEEDS=core.SEEDS
CELLS=[(24,'ordinary'),(24,'hard'),(48,'ordinary'),(48,'hard')]
INK='#f5f7ff'
MUTED='#b8c9df'
GREEN='#95efbf'


def canvas(title,subtitle,nrows=3,ncols=4,legend=True):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK,
                         'xtick.color':MUTED,'ytick.color':MUTED,'axes.labelcolor':INK,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#3a506d',
                         'svg.fonttype':'none','svg.hashsalt':'matrix'})
    fig,axs=plt.subplots(nrows,ncols,figsize=(16,9),squeeze=False,facecolor='#081729')
    fig.subplots_adjust(left=.075,bottom=.095,right=.974,top=.815,hspace=.37,wspace=.25)
    fig.text(.047,.927,title,weight='bold',size=21)
    fig.text(.048,.878,subtitle,size=12,color=MUTED)
    if legend:
        for k,w in enumerate(WIDTHS):
            fig.text(.72+.084*k,.929,f'●  {w} × {w}',color=COLORS[w],size=12,weight='bold')
    for ax in axs.flat:
        ax.set_facecolor('#10243d')
        ax.grid(axis='y',alpha=.15)
        ax.set_axisbelow(True)
    return fig,axs


def publish(fig,dest,stem,footer):
    from matplotlib import pyplot as plt
    fig.text(.047,.023,footer,color=MUTED,size=10)
    try:
        for ext in ('png','svg'):
            safe_write(dest/f'{stem}.{ext}',lambda f:fig.savefig(f,format=ext,dpi=150),replace=True)
    finally:
        plt.close(fig)


def plot_series(ax,rows,field,w,factor):
    series={}
    for r in rows:
        series.setdefault(r['age'],{})[r['seed']]=r[field]
    ages=sorted(series)
    assert all(set(v)==set(SEEDS) for v in series.values())
    x=np.array(ages)/1e6
    y=np.array([[series[a][s] for a in ages] for s in SEEDS],dtype=float)*factor
    for i,line in enumerate(y):
        ax.plot(x,line,linestyle=('-','--',':')[i],lw=1,marker='.',ms=2,alpha=.42,color=COLORS[w])
    ax.plot(x,y.mean(axis=0),lw=2.2,marker='o',ms=3,color=COLORS[w])
    ax.set_xlim(0,25.8)
    ax.set_xticks([0,6.29,12.58,18.87,25.17],['0','6.3','12.6','18.9','25.2'])


def grid(title,subtitle,rows,measures,dest,stem,footer):
    fig,axes=canvas(title,subtitle)
    for i,p in enumerate(PARENTS):
        for j,(name,field,scale,match) in enumerate(measures):
            ax=axes[i,j]
            if not i:
                ax.set_title(name,color=INK,fontsize=12,fontweight='bold')
            if not j:
                ax.set_ylabel(DISPLAY[p],weight='bold',fontsize=12)
            ax.axvline(HALF/1e6,color=MUTED,alpha=.45,lw=1,ls='--')
            for w in WIDTHS:
                plot_series(ax,[r for r in rows if r['parent']==p and r['width']==w and match(r)],field,w,scale)
            if field in ('rate','completion_auc'):
                ax.set_ylim(-2,104)
            elif field=='parent_delta':
                ax.axhline(0,color=GREEN,lw=1)
    for j in range(4):
        bounds=[a.get_ylim() for a in axes[:,j]]
        for a in axes[:,j]:
            a.set_ylim(min(x for x,_ in bounds),max(y for _,y in bounds))
    publish(fig,dest,stem,footer)


def curves(dest,rows,summary,t,age):
    n=COUNTS[t]
    panel='Development' if t=='dev' else 'Validation'
    assert {r['panel'] for r in rows}=={panel.lower()}
    text=(f'{n[1]} ordinary and {n[2]} hard races per seed and distance   /   '
          'Bold line = mean of 3 seeds   /   Thin lines = 209101 solid, 209102 dashed, 209103 dotted')
    footer='Continuation decisions (millions)   •   Dashed vertical line at 12.58M   •   '+(
        'Descriptive trajectories only' if t=='dev' else 'Used for selection, subject to selection bias')
    for field,label,scale in [('rate','Legal finishes (%)',100),('pace','Speed among finishers (m/s)',1),
                              ('parent_delta','Completion vs frozen parent (pp)',100),
                              ('completion_auc','Completion AUC (%)',100)]:
        columns=[(f'{d} m   /   {tier}',field,scale,
                  lambda r,d=d,k=tier:r['distance']==d and r['tier']==k) for d,tier in CELLS]
        grid(f'{panel}   /   {label}',text,rows,columns,dest,field,footer)
    fig,axes=canvas(panel+'   /   Peak to latest completion',text)
    for i,p in enumerate(PARENTS):
        for j,(d,tier) in enumerate(CELLS):
            ax=axes[i,j]
            if not i:
                ax.set_title(f'{d} m   /   {tier}')
            if not j:
                ax.set_ylabel(DISPLAY[p],fontweight='bold')
            for k,w in enumerate(WIDTHS):
                vals=[q for q in summary if (q['parent'],q['width'],q['distance'],q['tier'])==(p,w,d,tier)]
                x=k+np.array([-.17,.17])
                for q in vals:
                    ax.plot(x,[q['peak']*100,q['last']*100],lw=1,alpha=.45,color=COLORS[w])
                ax.plot(x,[100*mean(q[key] for q in vals) for key in ('peak','last')],
                        lw=3,color=COLORS[w],marker='o')
            ax.set_ylim(-2,104)
            ax.set_xticks(range(3),WIDTHS)
    publish(fig,dest,'stability',f'Each segment runs from the per-seed maximum over measured checkpoints to {age/1e6:.2f}M. Peaks may occur at different ages. Descriptive only.')


def diagnostics(dest,probes):
    grid('Value diagnostics   /   Prediction and updates',
         '16 noisy on-policy races per seed and checkpoint   /   Bold lines average 3 seeds   /   The visited states differ between policies',
         probes,[(title,f,scale,lambda r:True) for title,f,scale in [
             ('Prediction RMSE','rmse',1),('Explained variance','explained_variance',1),
             ('Gradient clipped (%)','clip_hit',100),('Actor drift (L2)','actor_delta_l2',1)]],
         dest,'critic','Continuation decisions (millions)   •   Clipping uses the sampled minibatch from each of the latest 64 updates. The actor and critic share a gradient norm bound.')


def confirmed(dest,v,seal,effects,gaps):
    title='Independent confirmation   /   '
    fig,axes=canvas(title+'Ordinary frontier','288 ordinary races per athlete at each distance   /   Speed conditional on finishing   /   White outline = Mix2-B',1,2)
    for ax,n in zip(axes.flat,('1','2')):
        ax.set_title(f'{int(n)*24} m',size=15)
        ax.set_xlabel('Speed (m/s)')
        ax.set_ylabel('Legal finishes (%)')
        def xy(i):
            q=v['metrics'][i][n]['ordinary']
            return q['pace'],100*q['rate']
        for k,key in [('previous',MUTED),('frontier',GREEN)]:
            pairs=sorted(xy(i) for i in v[k][n] if xy(i)[0] is not None)
            if pairs:
                ax.plot(*zip(*pairs),color=key,ls='--' if k=='previous' else '-',lw=1.6)
        for i,r in seal['records'].items():
            x,y=xy(i)
            if x is None:
                continue
            ax.scatter(x,y,s=32,c=COLORS.get(r.get('critic'),MUTED),alpha=.78,
                       marker={'Fast':'^','Living2':'s','Mix2':'o'}.get(r.get('base_id'),'x'))
            if i==depth.MIX_B:
                ax.scatter(x,y,s=165,facecolors='none',edgecolors='white',linewidths=2)
    publish(fig,dest,'frontier','Triangle = Fast Living    Square = Living2    Circle = Mix2    Cross = reference    •    Dashed = prior frontier    Green = combined frontier    •    Descriptive only')
    fig,axes=canvas(title+'256 vs 128 at 25.17M',
                    'Each point is one seed   /   97.5% paired scenario intervals   /   Positive values favor 256   /   Seeds 209101–03 from top to bottom',2,2,False)
    for row,(field,ci,label,scale) in enumerate([('finish_change','finish_ci','Completion Δ (pp)',100),
                                                ('pace_change','pace_ci','Paired Δ (m/s)',1)]):
        for col,n in enumerate(('1','2')):
            ax=axes[row,col]
            ax.axvline(0,color=MUTED,ls='--')
            ax.set_title(f'{int(n)*24} m   /   {label}')
            for i,p in enumerate(PARENTS):
                for j,s in enumerate(SEEDS):
                    q=v['pairs'][LABEL((p,256,s),END)][LABEL((p,128,s),END)][n]['ordinary']
                    if field=='pace_change' and q['joint']<20:
                        continue
                    y=2-i+.18*(1-j)
                    ax.plot(np.array(q[ci])*scale,[y,y],lw=1.6,c=COLORS[256])
                    ax.scatter(scale*q[field],y,c=INK,s=18)
            ax.set_yticks([2,1,0],[DISPLAY[p] for p in PARENTS])
    publish(fig,dest,'paired','288 ordinary races per seed per distance. Paired speed uses at least 20 joint finishes. See adjusted tests and retention guards before interpreting any gain.')
    for field,unit,scale in [('completion','completion (pp)',100),('speed','joint speed (m/s)',1)]:
        fig,axes=canvas(title+'Extra practice and '+unit,
                        'Change from 12.58M to 25.17M, wider minus narrower   /   288 ordinary and 144 hard races per seed per length',legend=False)
        for i,p in enumerate(PARENTS):
            for j,(d,t) in enumerate(CELLS):
                ax=axes[i,j]
                if i==0:
                    ax.set_title(f'{d} m   /   {t}')
                if j==0:
                    ax.set_ylabel(DISPLAY[p],fontweight='bold')
                ax.axhline(0,color=MUTED,ls='--')
                for k,(w,b) in enumerate([(128,64),(256,64),(256,128)]):
                    z=[q[field] for q in effects if (q['parent'],q['distance'],q['tier'],q['width'],q['reference'])==(p,d,t,w,b)]
                    assert len(z)==3
                    for pos,y in enumerate(z):
                        if y is not None:
                            ax.scatter(k+.09*(pos-1),scale*y,color=COLORS[w],s=23)
                    if None not in z:
                        ax.plot([k-.23,k+.23],[scale*mean(z)]*2,color=INK,lw=2)
                ax.set_xticks([0,1,2],['128–64','256–64','256–128'])
        publish(fig,dest,'duration-'+field,'Dots = three continuation seeds. White segment = mean. Positive values can indicate less deterioration. Joint speed requires 20 common four-way finishes.')
    fig,axes=canvas(title+'Selection gaps',
                    'Selected checkpoints only   /   Ordinary per-seed samples 36, 96, 288   /   Hard samples 24, 48, 144')
    for i,p in enumerate(PARENTS):
        for j,(d,t) in enumerate(CELLS):
            ax=axes[i,j]
            if i==0:
                ax.set_title(f'{d} m   /   {t}')
            if j==0:
                ax.set_ylabel(DISPLAY[p],fontweight='bold')
            ax.set_xticks([0,1,2],['Dev','Validation','Fresh'])
            ax.set_ylim(-2,104)
            for w in WIDTHS:
                ys=[[100*g[k] for k in ('development','validation','confirmation')] for g in gaps
                    if g['id'].startswith(f'{p}-w{w}-') and g['selected'] and g['distance']==d and g['tier']==t]
                assert len(ys)==3
                ax.plot(np.array(ys).T,lw=1,alpha=.35,c=COLORS[w])
                ax.plot(np.mean(ys,axis=0),marker='o',lw=2,c=COLORS[w])
    publish(fig,dest,'generalization','Completion (%) on three distinct scenario panels for the same frozen policies. These are paired checkpoint summaries, not a time series.')
