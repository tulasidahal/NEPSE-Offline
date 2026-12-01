import pandas as pd, numpy as np, json, time, sys, os
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, accuracy_score
from paths import W
OUT=W+'exp/'; os.makedirs(OUT,exist_ok=True)
p=pd.read_pickle(W+'panel_base.pkl')
L=lambda n: pd.read_pickle(W+f'F_{n}.pkl')
FE={n:L(n) for n in ['adj','adj_vendor','raw','noreg','fsf','mk','fund_pit','fund_nom']}
p['y_limup_10']=((p.next_close/p.close-1)>=0.095).astype(float); p.loc[p.next_close.isna(),'y_limup_10']=np.nan
VAR={
 'full':        (['adj','fsf','mk','fund_pit'],{}),
 'no_pit':      (['adj','fsf','mk','fund_nom'],{}),
 'no_ca':       (['raw','fsf','mk','fund_pit'],{'dir1':'y_dir1_raw','limup':'y_limup_raw','dir20':'y_dir20_raw'}),
 'no_fs':       (['adj_vendor','mk','fund_pit'],{}),
 'vendor_range':(['adj_vendor','fsf','mk','fund_pit'],{}),
 'no_regime':   (['noreg','fsf','mk','fund_pit'],{'limup':'y_limup_10'}),
 'no_quarantine':(['adj','fsf','mk','fund_pit'],{}),
}
TGT={'dir1':('y_dir1','next_date',7),'limup':('y_limup','next_date',7),'dir20':('y_dir20','date20',30)}
PLAN={'dir1':list(VAR),'limup':['full','no_ca','no_fs','vendor_range','no_regime','no_quarantine'],'dir20':['full','no_pit','no_ca','no_fs']}
YEARS=[2021,2022,2023,2024,2025,2026]
def X_of(fams): return pd.concat([FE[f] for f in fams],axis=1)
def model(): return HGB(max_iter=200,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=200,l2_regularization=1.0,random_state=0)
only=sys.argv[1:] if len(sys.argv)>1 else None
for tgt,(ycol,endcol,emb) in TGT.items():
    for v in PLAN[tgt]:
        key=f'{tgt}__{v}'
        if only and key not in only: continue
        if os.path.exists(OUT+key+'.pkl'): continue
        fams,lab=VAR[v]; X=X_of(fams); ytr_col=lab.get(tgt,ycol)
        base=p[ycol].notna()&(p.date>='2019-01-01')
        if v!='no_quarantine': base&=p.valid
        preds=[]; t0=time.time()
        for Y in YEARS:
            ts=pd.Timestamp(f'{Y}-01-01'); te=pd.Timestamp(f'{Y+1}-01-01')
            tr=base&(p.date<ts)&(p[endcol]<ts-pd.Timedelta(days=emb))&p[ytr_col].notna()
            te_m=p[ycol].notna()&(p.date>=ts)&(p.date<te)&p.valid   # test always on validated rows, true labels
            m=model().fit(X[tr],p.loc[tr,ytr_col])
            pr=m.predict_proba(X[te_m])[:,1]
            preds.append(pd.DataFrame({'idx':p.index[te_m],'year':Y,'y':p.loc[te_m,ycol].values,'p':pr,'date':p.loc[te_m,'date'].values}))
        P=pd.concat(preds); P.to_pickle(OUT+key+'.pkl'); print(key,round(time.time()-t0),'s',round(roc_auc_score(P.y,P.p),4),flush=True)
# baselines + naive shuffled CV for full
for tgt in ['dir1','limup','dir20']:
    ycol,endcol,emb=TGT[tgt]
    key=f'{tgt}__baseline_lr'
    if (not only) and not os.path.exists(OUT+key+'.pkl'):
        X=FE['adj'].fillna(0).clip(-50,50); base=p[ycol].notna()&(p.date>='2019-01-01')&p.valid; preds=[]
        for Y in YEARS:
            ts=pd.Timestamp(f'{Y}-01-01'); te=pd.Timestamp(f'{Y+1}-01-01')
            tr=base&(p.date<ts)&(p[endcol]<ts-pd.Timedelta(days=emb)); te_m=base&(p.date>=ts)&(p.date<te)
            m=make_pipeline(StandardScaler(),LogisticRegression(max_iter=300)).fit(X[tr],p.loc[tr,ycol])
            preds.append(pd.DataFrame({'idx':p.index[te_m],'year':Y,'y':p.loc[te_m,ycol].values,'p':m.predict_proba(X[te_m])[:,1],'date':p.loc[te_m,'date'].values}))
        pd.concat(preds).to_pickle(OUT+key+'.pkl'); print(key,'done',flush=True)
    key=f'{tgt}__full_shuffledcv'
    if (not only) and not os.path.exists(OUT+key+'.pkl'):
        X=X_of(VAR['full'][0]); base=p[ycol].notna()&(p.date>='2019-01-01')&p.valid
        ix=np.where(base)[0]; rng=np.random.RandomState(0); fold=rng.randint(0,5,len(ix)); preds=[]
        for k in range(5):
            tr=ix[fold!=k]; te=ix[fold==k]
            m=model().fit(X.iloc[tr],p[ycol].iloc[tr]); pr=m.predict_proba(X.iloc[te])[:,1]
            preds.append(pd.DataFrame({'idx':te,'y':p[ycol].iloc[te].values,'p':pr,'date':p.date.iloc[te].values}))
        P=pd.concat(preds); P['year']=pd.to_datetime(P.date).dt.year; P.to_pickle(OUT+key+'.pkl'); print(key,round(roc_auc_score(P.y,P.p),4),flush=True)
print('ALL DONE')
