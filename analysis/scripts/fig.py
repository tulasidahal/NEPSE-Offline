import json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, numpy as np
from paths import W
R=json.load(open(W+'results.json'))
rows=[('Shuffled 5-fold CV','full_shuffledcv'),('Walk-forward, nominal-date\nfundamentals (backtest)','no_pit'),
      ('Walk-forward, point-in-time\n(full system)','full'),('Nominal-date model served\nwith published data (live sim.)','no_pit_live')]
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.edgecolor':'#52514e','axes.labelcolor':'#0b0b0b','xtick.color':'#52514e','ytick.color':'#0b0b0b'})
fig,ax=plt.subplots(figsize=(3.45,2.5)); y=np.arange(len(rows)); h=0.36
for j,(t,c,lab) in enumerate([('dir1','#2a78d6','Next-day direction'),('dir20','#eb6834','20-day direction')]):
    v=[R[f'{t}__{k}']['auc'] for _,k in rows]
    b=ax.barh(y+(j-0.5)*h,[x-0.5 for x in v],left=0.5,height=h-0.04,color=c,label=lab,edgecolor='#fcfcfb',linewidth=1)
    for yi,x in zip(y+(j-0.5)*h,v): ax.text(x+0.004,yi,f'{x:.3f}',va='center',fontsize=6.5,color='#0b0b0b')
ax.axvline(0.5,color='#52514e',lw=0.8); ax.set_yticks(y); ax.set_yticklabels([r for r,_ in rows],fontsize=6.5); ax.invert_yaxis()
ax.set_xlim(0.48,0.87); ax.set_xlabel('Pooled out-of-sample AUC')
ax.grid(axis='x',color='#e6e5e0',lw=0.5); ax.set_axisbelow(True)
for s in ['top','right']: ax.spines[s].set_visible(False)
ax.legend(fontsize=6.5,frameon=False,loc='lower center',bbox_to_anchor=(0.3,1.0),ncol=2,handlelength=1.2,columnspacing=0.8)
fig.tight_layout(pad=0.3); fig.savefig(W+'offline_vs_live.pdf'); fig.savefig(W+'offline_vs_live.png',dpi=200)
