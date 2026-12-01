import pandas as pd, numpy as np, json
from paths import W
o=pd.read_pickle(W+'ohlcv.pkl'); o['date']=o.dt.dt.normalize(); o=o.drop(columns=['dt','id','sector_id','ltp'])
fs=pd.read_pickle(W+'fs_daily.pkl')
IDX=['NEPSE','FINANCE','BANKING','HYDROPOWER','SENSITIVE','FLOAT','SENFLOAT','OTHERS','DEVBANK','HOTELS','MANUFACTURE','TRADING','MICROFINANCE','LIFEINSU','NONLIFEINSU','MUTUAL','INVESTMENT']
eq=o[~o.symbol.isin(IDX)]
START=pd.Timestamp('2018-10-01')
eq=eq[eq.date>=START]
R={}
# ---------- calendar checks ----------
def session_ok(d):
    dow=d.dayofweek
    if d>=pd.Timestamp('2026-04-06'): return dow<=4          # Mon-Fri regime
    return dow in (6,0,1,2,3) or (dow==4 and d.year==2022)   # Sun-Thu (+2022 Friday sessions)
eq['cal_ok']=eq.date.map(session_ok)
R['cal_violation_rows']=int((~eq.cal_ok).sum()); R['cal_violation_days']=sorted({str(d.date()) for d in eq.loc[~eq.cal_ok,'date']})
# ---------- integrity checks on OHLCV ----------
c1=(eq.low<=eq[['open','close']].min(axis=1)+1e-9)&(eq[['open','close']].max(axis=1)<=eq.high+1e-9)
c0=(eq[['open','high','low','close']]>0).all(axis=1)
R['ohlc_order_violations']=int((~c1).sum()); R['nonpositive_price_rows']=int((~c0).sum())
R['equity_rows']=len(eq); R['equity_symbols']=eq.symbol.nunique(); R['days']=eq.date.nunique()
# ---------- join ----------
m=eq.merge(fs,on=['symbol','date'],how='left')
fsdays=set(fs.date)
m['fs_day']=m.date.isin(fsdays)
m['has_fs']=m.n.notna()
R['ohlcv_rows_fs_day_missing']=int((~m.fs_day).sum()); R['ohlcv_days_without_fs']=int(m.loc[~m.fs_day,'date'].nunique())
R['ohlcv_rows_symbol_absent_on_fs_day']=int((m.fs_day&~m.has_fs).sum())
b=m[m.has_fs].copy().sort_values(['symbol','date'])
b['q']=b.close/b['last']
# ---------- infer piecewise-constant adjustment factor F(t) per symbol ----------
def infer_F(g):
    q=g.q.values; n=len(q); F=np.full(n,np.nan); ev=[]
    # clean anchor days: close matches last trade with consistent hi/lo ratios
    clean=(np.abs(g.high.values/g.hi.values/q-1)<0.003)&(np.abs(g.low.values/g.lo.values/q-1)<0.003)
    L=None
    for i in range(n):
        if not clean[i]: continue
        if L is None: L=q[i]; continue
        if abs(q[i]/L-1)>0.004:
            # confirm with next clean day
            j=i+1
            while j<n and not clean[j]: j+=1
            if j<n and abs(q[j]/q[i]-1)<=0.004:
                ev.append((g.date.values[i],L,q[i])); L=q[i]
        F[i]=L
    # level per segment: assign F by last event before t
    lev=np.empty(n); evd=[e[0] for e in ev]; levels=[ev[0][1] if ev else (L if L else 1.0)]+[e[2] for e in ev]
    k=np.searchsorted(np.array(evd,dtype='datetime64[ns]'),g.date.values,side='right') if ev else np.zeros(n,int)
    lev=np.array(levels)[k]
    return lev, ev
Fs=[];EV=[]
for s,g in b.groupby('symbol',sort=False):
    lev,ev=infer_F(g); Fs.append(pd.Series(lev,index=g.index))
    for d,a,c in ev: EV.append((s,pd.Timestamp(d),a,c))
b['F']=pd.concat(Fs)
ev=pd.DataFrame(EV,columns=['symbol','ex_date','F_before','F_after']); ev['ratio']=ev.F_after/ev.F_before
ev.to_pickle(W+'ca_events.pkl'); b.to_pickle(W+'joined_F.pkl')
# ---------- field-level agreement after de-adjustment ----------
raw_close=b.close/b.F; raw_hi=b.high/b.F; raw_lo=b.low/b.F
tol=lambda a,c: np.abs(a/c-1)<=0.005
b['ag_close']=tol(raw_close,b['last']); b['ag_high']=tol(raw_hi,b.hi); b['ag_low']=tol(raw_lo,b.lo)
v_raw=np.abs(b.qty/b.volume-1)<=0.005; v_adj=np.abs(b.qty/(b.volume*b.F)-1)<=0.005
conv=pd.DataFrame({'raw':v_raw,'adj':v_adj,'symbol':b.symbol}).groupby('symbol')[['raw','adj']].mean()
conv['conv']=np.where(conv.adj>conv.raw,'adjusted','raw')
# only symbols with any F<0.995 can discriminate
disc=b.groupby('symbol').F.min()<0.99
R['volume_convention_symbols']={k:int(v) for k,v in conv[disc.reindex(conv.index).fillna(False)].conv.value_counts().items()}
b=b.merge(conv[['conv']],left_on='symbol',right_index=True)
b['ag_volume']=np.where(b.conv=='adjusted',v_adj,v_raw)
b['fs_short']=np.where(b.conv=='adjusted',b.qty<b.volume*b.F*0.995,b.qty<b.volume*0.995)
fields=['ag_close','ag_high','ag_low','ag_volume']
R['joined_rows']=len(b)
R['agreement']={f:float(b[f].mean()) for f in fields}
R['all_fields_agree']=float(b[fields].all(axis=1).mean())
dis=b[~b.ag_volume]
R['volume_disagree_fs_short_share']=float(dis.fs_short.mean())
# day-level completeness: fraction of OHLCV volume covered by FS per day
b['vol_raw_equiv']=np.where(b.conv=='adjusted',b.volume*b.F,b.volume)
day=b.groupby('date').agg(cov=('qty','sum'),ref=('vol_raw_equiv','sum'),agree=('ag_volume','mean'))
day['ratio']=day['cov']/day.ref
R['days_fs_volume_ratio_lt_0.99']=int((day.ratio<0.99).sum()); R['days_joined']=len(day)
R['by_year']=b.groupby(b.date.dt.year)[fields].mean().round(4).to_dict('index')
R['ca_events']=len(ev); R['ca_symbols']=ev.symbol.nunique()
b.to_pickle(W+'joined_F.pkl'); day.to_pickle(W+'day_cov.pkl')
json.dump(R,open(W+'recon.json','w'),indent=1,default=str)
print(json.dumps(R,indent=1,default=str)[:5000])
