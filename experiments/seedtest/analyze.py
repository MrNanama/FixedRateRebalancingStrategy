import sys, glob, numpy as np, pandas as pd
O='/home/azureuser/rdagent-project/RD-Agent/git_ignore_folder/RD-Agent_workspace/53920ccdcde5495093201be539222b3b/ret.parquet'
runs={'original':O}
for p in sorted(glob.glob('seed_*/ret.parquet'), key=lambda s:int(s.split('_')[1].split('/')[0])):
    runs['seed'+p.split('_')[1].split('/')[0]]=p
rows=[]
for n,p in runs.items():
    d=pd.read_parquet(p); r=d['return']-d['cost']; b=d['bench']; ex=r-b
    a=lambda x: x.mean()/x.std()*np.sqrt(252)
    cum=(1+r).cumprod(); mdd=(cum/cum.cummax()-1).min()
    rows.append(dict(run=n, sharpe_abs_net=a(r), sharpe_abs_gross=a(d['return']), sharpe_excess_net=a(ex),
        sharpe_bench=a(b), ann_ret_net=r.mean()*252, ann_vol=r.std()*np.sqrt(252), mdd_abs=mdd, turnover=d['turnover'].mean(), days=len(d)))
df=pd.DataFrame(rows).set_index('run')
pd.set_option('display.width',200); print(df.round(3))
s=df[df.index!='original']
print('\nseeds n=%d'%len(s)); print(s[['sharpe_abs_net','sharpe_excess_net','ann_ret_net']].agg(['mean','std','min','max']).round(3))
x=s['sharpe_excess_net']; 
if len(x)>2:
    from scipy import stats
    t=stats.ttest_1samp(x,0); print('excess Sharpe mean %.2f, 95%% CI +-%.2f, t=%.2f p=%.3f'%(x.mean(), stats.t.ppf(.975,len(x)-1)*x.std()/np.sqrt(len(x)), t.statistic,t.pvalue))
# ensemble-free bootstrap CI on a single run's excess sharpe (block bootstrap)
rng=np.random.default_rng(0)
for n in list(runs)[:1]+list(runs)[1:2]:
    d=pd.read_parquet(runs[n]); ex=((d['return']-d['cost'])-d['bench']).values
    bs=[]
    for _ in range(2000):
        idx=np.concatenate([np.arange(s0,s0+20)%len(ex) for s0 in rng.integers(0,len(ex),len(ex)//20+1)])[:len(ex)]
        y=ex[idx]; bs.append(y.mean()/y.std()*np.sqrt(252))
    print(n,'excess Sharpe block-bootstrap 95%% CI',np.percentile(bs,[2.5,97.5]).round(2))
