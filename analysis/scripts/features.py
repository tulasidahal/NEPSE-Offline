import pandas as pd, numpy as np
from paths import W
def price_feats(p, close, open_, high, low, vol, band_aware=True, tag=''):
    g=p.symbol.values
    df=pd.DataFrame({'symbol':p.symbol,'c':close,'o':open_,'h':high,'l':low,'v':vol})
    gb=df.groupby('symbol',sort=False)
    pc=gb.c.shift(); r1=np.log(df.c/pc)
    F=pd.DataFrame(index=p.index)
    F['r1']=r1
    for k in (5,20,60): F[f'r{k}']=np.log(df.c/gb.c.shift(k))
    F['vol20']=r1.groupby(df.symbol).transform(lambda x:x.rolling(20,min_periods=10).std())
    F['gap']=np.log(df.o/pc); F['range']=(df.h-df.l)/df.c; F['clpos']=(df.c-df.l)/(df.h-df.l).replace(0,np.nan)
    F['dist_hi250']=np.log(df.c/gb.c.transform(lambda x:x.rolling(250,min_periods=20).max()))
    lv=np.log1p(df.v); F['logvol']=lv; F['vol_rel20']=lv-lv.groupby(df.symbol).transform(lambda x:x.rolling(20,min_periods=5).mean())
    band=p.band.values if band_aware else 0.10
    up=(df.c/pc-1)>=band-0.005; dn=(df.c/pc-1)<=-(band-0.005)
    touch=(df.h/pc-1)>=band-0.005
    F['lim_up']=up.astype(float); F['lim_dn']=dn.astype(float); F['touch_up']=touch.astype(float)
    for k in (5,20):
        F[f'lim_up_{k}']=up.astype(float).groupby(df.symbol).transform(lambda x:x.rolling(k,min_periods=1).sum())
        F[f'lim_dn_{k}']=dn.astype(float).groupby(df.symbol).transform(lambda x:x.rolling(k,min_periods=1).sum())
    F['r1_band']=r1/band; F['dist_lim']=(band-(df.c/pc-1))/band if band_aware else (0.10-(df.c/pc-1))/0.10
    return F.add_prefix(tag)
def fs_feats(p):
    F=pd.DataFrame(index=p.index)
    ok=p.n.notna()
    F['fs_missing']=(~ok).astype(float)
    F['log_ntr']=np.log1p(p.n); F['avg_trade']=np.log1p(p.qty/p.n)
    F['self_share']=p.selfq/p.qty
    for c in ['buy_top1','buy_top5','buy_hhi','sell_top1','sell_top5','sell_hhi','net_abs','net_top_buyer','net_top_seller']: F[c]=p[c]
    F['buy_minus_sell_top5']=p.buy_top5-p.sell_top5
    F['n_brokers']=np.log1p(p.buy_n)
    gb=F.groupby(p.symbol,sort=False)
    for c in ['net_top_buyer','net_top_seller','buy_minus_sell_top5','buy_hhi']:
        F[c+'_m5']=gb[c].transform(lambda x:x.rolling(5,min_periods=1).mean())
    same=(p.top_broker==p.groupby('symbol').top_broker.shift()).astype(float)
    F['top_broker_persist5']=same.groupby(p.symbol).transform(lambda x:x.rolling(5,min_periods=1).sum())
    F['vwap_dev']=np.log((p.amt/p.qty)/p['last'])
    return F
def market_feats(p):
    F=pd.DataFrame(index=p.index)
    m=p[['date','nepse']].drop_duplicates('date').sort_values('date'); m['m1']=np.log(m.nepse/m.nepse.shift()); m['m5']=np.log(m.nepse/m.nepse.shift(5)); m['m20']=np.log(m.nepse/m.nepse.shift(20))
    br=p.assign(up=(p.close>p.prev_close).astype(float)).groupby('date').up.mean().rename('breadth')
    m=m.merge(br,left_on='date',right_index=True,how='left')
    mm=p[['date']].merge(m,on='date',how='left'); mm.index=p.index
    for c in ['m1','m5','m20','breadth']: F[c]=mm[c]
    F['dow']=p.date.dt.dayofweek.astype(float)
    return F
def fund_feats(p, mode):
    f=pd.read_pickle(W+'fund_raw.pkl'); f['date']=pd.to_datetime(f.date)
    for c in ['eps','roe','debt_to_equity','revenue_growth','pe_ratio','pb_ratio']: f[c]=pd.to_numeric(f[c],errors='coerce')
    # nominal 'date' sits ~1 month before the BS quarter end; conservative availability = quarter end + 30 days
    if 'date_basis' in f:
        # Alternative experiment: use estimated release dates directly.
        # The nominal ablation is a constructed 61-day-earlier proxy.
        f['avail'] = f.date if mode in ('pit', 'nominal_live') else f.date - pd.Timedelta(days=61)
    else:
        f['avail']=f.date+pd.Timedelta(days=61) if mode in ('pit','nominal_live') else f.date
    f=f.sort_values('avail')
    keep=['symbol','avail','eps','roe','debt_to_equity','revenue_growth','sector_id']+(['pe_ratio','pb_ratio'] if mode!='pit' else [])
    left=p[['symbol','date','close','F']].reset_index().sort_values('date'); left['date']=left.date.astype('datetime64[ns]'); f['avail']=f.avail.astype('datetime64[ns]')
    m=pd.merge_asof(left,f[keep].rename(columns={'avail':'date_f'}),left_on='date',right_on='date_f',by='symbol',direction='backward')
    m=m.set_index('index').sort_index()
    F=pd.DataFrame(index=p.index)
    F['eps']=m.eps; F['roe']=m.roe; F['de']=m.debt_to_equity; F['revg']=m.revenue_growth.clip(-100,500)
    F['ey']=m.eps/(m.close/m.F)                               # earnings yield on as-of raw-equivalent price
    F['days_since_fund']=(m.date-m.date_f).dt.days
    F['sector']=pd.to_numeric(m.sector_id,errors='coerce')
    if mode!='pit': F['pe_vendor']=m.pe_ratio; F['pb_vendor']=m.pb_ratio
    return F.add_prefix('f_')
