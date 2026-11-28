"""Score saved models (no retraining) on 2021-2023. 2024+ is deliberately never loaded.
Criterion fixed before running: the LSTM passes if its 15-seed mean excess Sharpe (after costs) beats
BOTH the LightGBM baseline and the best of 20 random-signal runs.
A 2017-2020 re-backtest of seed 1 and LightGBM checks that this pipeline reproduces the saved results."""
import ast, glob, os, pickle, re, sys
import numpy as np, pandas as pd, qlib
sys.path.insert(0, "/p/seedtest/seed_1")
OUT = "/p/seedtest/holdout"

def main():
    qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
    from qlib.data.dataset import DatasetH, TSDatasetH
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.contrib.evaluate import backtest_daily
    from qlib.contrib.strategy import TopkDropoutStrategy
    W = glob.glob("/p/RD-Agent/git_ignore_folder/RD-Agent_workspace/01a0177b*")[0]
    L = glob.glob("/p/RD-Agent/git_ignore_folder/RD-Agent_workspace/53920ccd*/logs/docker_execution_20261125_080821.log")[0]
    txt = open(L).read()
    get = lambda k: ast.literal_eval(re.search(r"'%s': \"([^\"]*)\"" % k, txt).group(1))
    h = DataHandlerLP(instruments="csi300", start_time="2008-01-01", end_time="2023-12-31",
        data_loader={"class": "NestedDataLoader", "kwargs": {"dataloader_l": [{"class": "qlib.contrib.data.loader.Alpha158DL",
            "kwargs": {"config": {"label": [["Ref($close, -2)/Ref($close, -1) - 1"], ["LABEL0"]], "feature": [get("feature_expressions"), get("feature_names")]}}}]}},
        infer_processors=[{"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True, "fit_start_time": "2008-01-01", "fit_end_time": "2014-12-31"}},
                          {"class": "Fillna", "kwargs": {"fields_group": "feature"}}],
        learn_processors=[{"class": "DropnaLabel"}, {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}}])
    seg = {"test": ("2017-01-01", "2023-12-31")}
    flat, ts = DatasetH(handler=h, segments=seg), TSDatasetH(handler=h, segments=seg, step_len=20)
    label = h.fetch(col_set="label", data_key=DataHandlerLP.DK_I).iloc[:, 0]
    sh = lambda x: x.mean() / x.std() * np.sqrt(252)
    def bt(name, s, a, b):
        s = s.sort_index()
        rep, _ = backtest_daily(start_time=a, end_time=b, strategy=TopkDropoutStrategy(signal=s.loc[a:b], topk=50, n_drop=5), account=100000000,
            benchmark="SH000300", exchange_kwargs=dict(limit_threshold=0.095, deal_price="close", open_cost=0.0005, close_cost=0.0015, min_cost=5))
        rep.to_parquet(f"{OUT}/ret_{name}_{a[:4]}.parquet")
        net = rep["return"] - rep["cost"]; ex = net - rep["bench"]
        d = pd.concat([s.loc[a:b].rename("p"), label.rename("y")], axis=1, join="inner").dropna()
        g = d.groupby(level="datetime")
        ic = g.apply(lambda x: x.p.corr(x.y)).mean(); ric = g.apply(lambda x: x.p.rank().corr(x.y.rank())).mean()
        row = dict(name=name, period=a[:4] + "-" + b[:4], exc_sharpe=sh(ex), abs_sharpe=sh(net), bench_sharpe=sh(rep["bench"]), ann_exc=ex.mean() * 252,
                   ann_net=net.mean() * 252, ic=ic, rank_ic=ric, turnover=rep["turnover"].mean(), days=len(rep))
        pd.DataFrame([row]).to_csv(f"{OUT}/results.csv", mode="a", header=not os.path.exists(f"{OUT}/results.csv"), index=False)
        print("ROW", name, row["period"], "exc %.3f abs %.3f ic %.4f" % (row["exc_sharpe"], row["abs_sharpe"], ic), flush=True)
    def saved(pattern):
        p = sorted(glob.glob(pattern), key=os.path.getmtime)[-1]
        return pickle.load(open(p, "rb"))
    def check(name, s, old):
        o = old.iloc[:, 0] if isinstance(old, pd.DataFrame) else old
        j = pd.concat([s, o], axis=1, join="inner").dropna()
        print("CHECK", name, "pred corr with saved %.6f max abs diff %.6f n %d of %d" % (j.iloc[:, 0].corr(j.iloc[:, 1]), (j.iloc[:, 0] - j.iloc[:, 1]).abs().max(), len(j), len(o)), flush=True)

    lgb = saved(f"{W}/mlruns/*/*/artifacts/params.pkl").predict(flat)
    check("lgbm", lgb, saved(f"{W}/mlruns/*/*/artifacts/pred.pkl")); lgb.to_frame("score").to_parquet(f"{OUT}/pred_lgbm.parquet")
    bt("lgbm", lgb, "2017-01-01", "2020-08-01"); bt("lgbm", lgb, "2021-01-01", "2023-12-31")
    preds = []
    for n in range(1, 16):
        s = saved(f"/p/seedtest/seed_{n}/mlruns/*/*/artifacts/params.pkl").predict(ts).sort_index()
        s.to_frame("score").to_parquet(f"{OUT}/pred_seed{n}.parquet")
        if n == 1:
            check("seed1", s, saved("/p/seedtest/seed_1/mlruns/*/*/artifacts/pred.pkl")); bt("seed1", s, "2017-01-01", "2020-08-01")
        bt(f"seed{n}", s, "2021-01-01", "2023-12-31")
        preds.append(s.groupby(level="datetime").transform(lambda x: (x - x.mean()) / (x.std() + 1e-12)))
    bt("ensemble", pd.concat(preds, axis=1).mean(axis=1), "2021-01-01", "2023-12-31")
    idx = preds[0].loc["2021-01-01":"2023-12-31"].index; rng = np.random.default_rng(0)
    for k in range(20):
        bt(f"random{k}", pd.Series(rng.standard_normal(len(idx)), index=idx), "2021-01-01", "2023-12-31")
    print("HOLDOUT_DONE", flush=True)

if __name__ == "__main__":
    main()
