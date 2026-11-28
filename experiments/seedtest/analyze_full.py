import numpy as np, pandas as pd, glob
pd.set_option('display.width',200)
sh=lambda x:x.mean()/x.std()*np.sqrt(252)
def st(d):
    r=d['return']-d['cost']; ex=r-d['bench']
    c=(1+r).cumprod(); ce=ex.cumsum()
    return dict(abs=sh(r),exc=sh(ex),bench=sh(d['bench']),ann=r.mean()*252,exann=ex.mean()*252,bann=d['bench'].mean()*252,
      mdd=(c/c.cummax().clip(lower=1)-1).min(),exmdd=(ce-ce.cummax().clip(lower=0)).min(),days=len(d))
S={n:pd.read_parquet(f'seed_{n}/ret.parquet') for n in range(1,16)}
t=pd.DataFrame({n:st(d) for n,d in S.items()}).T
O=st(pd.read_parquet('/home/azureuser/rdagent-project/RD-Agent/git_ignore_folder/RD-Agent_workspace/53920ccdcde5495093201be539222b3b/ret.parquet'))
print('ALL 15\n',t.describe().loc[['mean','50%','std','min','max']].round(3).to_string())
print('original',{k:round(v,3) for k,v in O.items()})
for k in ['abs','exc','ann']: print(k,'seeds >= original:',(t[k]>=O[k]).sum(),' seeds beating bench abs sharpe:' if k=='abs' else '', (t['abs']>t['bench']).sum() if k=='abs' else '')
print('seeds with excess>0:',(t.exc>0).sum())
e=pd.read_parquet('ens_15.parquet'); print('ENS15',{k:round(v,3) for k,v in st(e).items()})
rng=np.random.default_rng(0)
x=((e['return']-e['cost'])-e['bench']).values; bs=[]
for _ in range(5000):
    i=np.concatenate([np.arange(s,s+20)%len(x) for s in rng.integers(0,len(x),len(x)//20+1)])[:len(x)]; bs.append(sh(x[i]) if False else x[i].mean()/x[i].std()*np.sqrt(252))
print('ENS15 excess CI',np.percentile(bs,[2.5,97.5]).round(2),'P(<=0)',np.mean(np.array(bs)<=0))
print('\nBY YEAR, 15 original-window seeds (excess sharpe)')
for y in [2017,2018,2019,2020]:
    q=pd.DataFrame([st(d[d.index.year==y]) for d in S.values()]); z=st(e[e.index.year==y])
    print(y,'abs %.2f±%.2f exc %.2f±%.2f [%.2f,%.2f] pos %d/15 bench %.2f exann %.3f bann %.3f | ens abs %.2f exc %.2f'%(q['abs'].mean(),q['abs'].std(),q.exc.mean(),q.exc.std(),q.exc.min(),q.exc.max(),(q.exc>0).sum(),q.bench.mean(),q.exann.mean(),q.bann.mean(),z['abs'],z['exc']))
print('\nROLLING (retrained)')
for w in ['W2','W3','W4']:
    q=pd.DataFrame({s:st(pd.read_parquet(f'roll_{w}_s{s}/ret.parquet')) for s in [1,2,3]}).T
    print(w); print(q.round(3).to_string()); print('mean',q.mean().round(3).to_dict()); print('ens',{k:round(v,3) for k,v in st(pd.read_parquet(f'ens_{w}.parquet')).items()})
# stitched walk-forward: 2017 from original window + W2-4
for s in [1,2,3]:
    d=pd.concat([S[s][S[s].index.year==2017]]+[pd.read_parquet(f'roll_{w}_s{s}/ret.parquet') for w in ['W2','W3','W4']]); print('stitched s%d'%s,{k:round(v,3) for k,v in st(d).items()})
a=pd.DataFrame([st(S[s]) for s in [1,2,3]]).mean(); print('static s1-3 mean',a.round(3).to_dict())
d=pd.concat([e[e.index.year==2017]]+[pd.read_parquet(f'ens_{w}.parquet') for w in ['W2','W3','W4']]); print('stitched ens (2017=15seed)',{k:round(v,3) for k,v in st(d).items()})
