# usage (in docker): python ensemble.py out.parquet seedlist...   ; averages per-day z-scored preds, backtests with the same strategy/costs
import sys, glob, pandas as pd, numpy as np, qlib
from qlib.contrib.evaluate import backtest_daily
from qlib.contrib.strategy import TopkDropoutStrategy
qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
out=sys.argv[1]; dirs=sys.argv[2:]
preds=[]
for d in dirs:
    p=glob.glob(f"{d}/mlruns/*/*/artifacts/pred.pkl")
    p=sorted(p,key=lambda x:__import__('os').path.getmtime(x))[-1]
    s=pd.read_pickle(p); s=s.iloc[:,0] if isinstance(s,pd.DataFrame) else s
    preds.append(s.groupby(level='datetime').transform(lambda x:(x-x.mean())/(x.std()+1e-12)))
ens=pd.concat(preds,axis=1).mean(axis=1)
print("n models",len(preds),"pred days",ens.index.get_level_values(0).nunique())
rep,_=backtest_daily(start_time="2020-01-01",end_time="2020-08-01",strategy=TopkDropoutStrategy(signal=ens,topk=50,n_drop=5),
    account=100000000,benchmark="SH000300",exchange_kwargs=dict(limit_threshold=0.095,deal_price="close",open_cost=0.0005,close_cost=0.0015,min_cost=5))
rep.to_parquet(out); print("saved",out)
