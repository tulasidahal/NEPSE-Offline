import pandas as pd, numpy as np, glob
from paths import W
def load(kind,col):
    x=pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(W+f'fsagg/*_{kind}.pkl'))])
    x=x.groupby(['trade_date','symbol',col],sort=False).quantity.sum().reset_index()
    return x.rename(columns={col:'broker'})
bq=load('buy','buyer'); sq=load('sell','seller')
print(len(bq),len(sq))
def conc(x,prefix):
    x=x.sort_values(['trade_date','symbol','quantity'],ascending=[True,True,False])
    g=x.groupby(['trade_date','symbol'],sort=False)
    tot=g.quantity.transform('sum'); share=x.quantity/tot
    x['rank']=g.cumcount()
    out=pd.DataFrame({f'{prefix}_top1':share.where(x['rank']==0).groupby([x.trade_date,x.symbol]).sum(),
                      f'{prefix}_top5':share.where(x['rank']<5).groupby([x.trade_date,x.symbol]).sum(),
                      f'{prefix}_hhi':(share**2).groupby([x.trade_date,x.symbol]).sum(),
                      f'{prefix}_n':g.size()})
    return out
cb=conc(bq,'buy'); cs=conc(sq,'sell')
net=bq.merge(sq,on=['trade_date','symbol','broker'],how='outer',suffixes=('_b','_s')).fillna({'quantity_b':0,'quantity_s':0})
net['net']=net.quantity_b-net.quantity_s
g=net.groupby(['trade_date','symbol'])
tot=g.quantity_b.sum()
nf=pd.DataFrame({'net_abs':g.net.apply(lambda v: np.abs(v).sum())/(2*tot),
                 'net_top_buyer':g.net.max()/tot,'net_top_seller':-g.net.min()/tot})
out=cb.join(cs).join(nf).reset_index(); out['date']=pd.to_datetime(out.trade_date).astype('datetime64[ns]'); out=out.drop(columns='trade_date')
# persistent net accumulation of the same broker over 5 days: net of top net-buyer per day keyed by broker
top=net.loc[g.net.idxmax(),['trade_date','symbol','broker']].rename(columns={'broker':'top_broker'})
top['date']=pd.to_datetime(top.trade_date).astype('datetime64[ns]'); out=out.merge(top.drop(columns='trade_date'),on=['date','symbol'],how='left')
out.to_pickle(W+'broker_feats.pkl'); print(out.shape); print(out.describe().T)
