import pandas as pd, numpy as np, json, glob, os
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from paths import W
E=W+'exp/'
res={}
def boot_diff(A,B,reps=100,seed=0):
    # paired day-block bootstrap of AUC(A)-AUC(B) on identical test rows
    m=A.merge(B[['idx','p']],on='idx',suffixes=('','_b'))
    days=m.date.unique(); rng=np.random.RandomState(seed); g=m.groupby('date').indices
    d=[]
    for _ in range(reps):
        s=np.concatenate([g[x] for x in rng.choice(days,len(days))]); mm=m.iloc[s]
        d.append(roc_auc_score(mm.y,mm.p)-roc_auc_score(mm.y,mm.p_b))
    return float(np.mean(d)),float(np.percentile(d,2.5)),float(np.percentile(d,97.5))
for f in sorted(glob.glob(E+'*__*.pkl')):
    k=os.path.basename(f)[:-4]; P=pd.read_pickle(f); tgt,v=k.split('__')
    r={'n':len(P),'base_rate':round(float(P.y.mean()),4),'auc':round(float(roc_auc_score(P.y,P.p)),4),
       'brier':round(float(brier_score_loss(P.y,P.p)),4),'acc':round(float(((P.p>0.5)==(P.y==1)).mean()),4)}
    if tgt=='limup': r['ap']=round(float(average_precision_score(P.y,P.p)),4)
    r['auc_by_year']={int(y):round(float(roc_auc_score(g.y,g.p)),4) for y,g in P.groupby('year') if g.y.nunique()>1}
    post=P[pd.to_datetime(P.date)>='2026-04-20']
    if len(post) and post.y.nunique()>1: r['auc_post_20260420']=round(float(roc_auc_score(post.y,post.p)),4); r['n_post']=len(post); r['pos_post']=int(post.y.sum())
    if tgt=='limup' and len(post): r['ap_post_20260420']=round(float(average_precision_score(post.y,post.p)),4); r['mean_p_post']=round(float(post.p.mean()),4); r['rate_post']=round(float(post.y.mean()),4)
    res[k]=r
for tgt in ['dir1','limup','dir20']:
    F=pd.read_pickle(E+f'{tgt}__full.pkl')
    for f in sorted(glob.glob(E+f'{tgt}__*.pkl')):
        k=os.path.basename(f)[:-4]
        if k.endswith('__full') or 'shuffled' in k: continue
        B=pd.read_pickle(f); res[k]['delta_vs_full']=[round(x,4) for x in boot_diff(B,F)]
json.dump(res,open(W+'results.json','w'),indent=1)
for k,r in res.items(): print(k,{x:r[x] for x in r if x not in('auc_by_year',)})
