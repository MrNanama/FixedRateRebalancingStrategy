# null check: random signals and equal-weight universe through the same backtest/costs
import numpy as np, pandas as pd, qlib, contextlib, io
from qlib.data import D
from qlib.contrib.evaluate import backtest_daily
from qlib.contrib.strategy import TopkDropoutStrategy
qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
idx=pd.read_pickle(__import__('glob').glob('seed_1/mlruns/*/*/artifacts/pred.pkl')[0]).index
sh=lambda x:x.mean()/x.std()*np.sqrt(252)
close=D.features(D.instruments('csi300'),['$close/Ref($close,1)-1'],start_time='2017-01-01',end_time='2020-08-01').iloc[:,0]
ew=close.groupby(level='datetime').mean()
bench=D.features(['SH000300'],['$close/Ref($close,1)-1'],start_time='2017-01-01',end_time='2020-08-01').iloc[:,0].droplevel(0)
ex=(ew-bench).dropna()
print('EQUALWEIGHT (no cost) excess sharpe %.2f ann %.4f abs sharpe %.2f'%(sh(ex),ex.mean()*252,sh(ew)),flush=True)
rng=np.random.default_rng(0)
for k in range(20):
    s=pd.Series(rng.standard_normal(len(idx)),index=idx)
    rep,_=backtest_daily(start_time="2017-01-01",end_time="2020-08-01",strategy=TopkDropoutStrategy(signal=s,topk=50,n_drop=5),account=100000000,benchmark="SH000300",
        exchange_kwargs=dict(limit_threshold=0.095,deal_price="close",open_cost=0.0005,close_cost=0.0015,min_cost=5))
    net=rep['return']-rep['cost']; e=net-rep['bench']; g=rep['return']-rep['bench']
    print('RANDOM %d exc_net %.3f exc_gross %.3f ann_exc_net %.4f turnover %.3f'%(k,sh(e),sh(g),e.mean()*252,rep['turnover'].mean()),flush=True)
