"""Score saved models without retraining, plus random-signal baselines. usage: eval.py cn|us|early
Sharpe uses qlib's 238-day annualisation, matching the training runs. Nothing after 2023-12-31 is loaded."""
import ast, glob, os, pickle, sys
import numpy as np, pandas as pd, qlib
sys.path.insert(0, "/p/seedtest2/src_model")
OUT = "/t/eval"

def main(mode):
    us = mode == "us"
    qlib.init(provider_uri="/us_data" if us else "~/.qlib/qlib_data/cn_data", region="us" if us else "cn")
    from qlib.data import D
    from qlib.data.dataset import DatasetH, TSDatasetH
    from qlib.data.dataset.handler import DataHandlerLP
    from qlib.contrib.evaluate import backtest_daily
    from qlib.contrib.strategy import TopkDropoutStrategy
    env = dict(l.rstrip("\n").split("=", 1) for l in open("/p/seedtest2/env_model.list"))
    FE, FN = ast.literal_eval(env["feature_expressions"]), ast.literal_eval(env["feature_names"])
    done = set()
    if os.path.exists(f"{OUT}/results.csv"):
        done = {tuple(x) for x in pd.read_csv(f"{OUT}/results.csv")[["cell", "name"]].values}
    def handler(market, end, factors=False):
        loaders = [{"class": "qlib.contrib.data.loader.Alpha158DL", "kwargs": {"config": {"label": [["Ref($close, -2)/Ref($close, -1) - 1"], ["LABEL0"]], "feature": [FE, FN]}}}]
        if factors:
            loaders.append({"class": "qlib.data.dataset.loader.StaticDataLoader", "kwargs": {"config": f"{OUT}/factors_to2023.parquet"}})
        return DataHandlerLP(instruments=market, start_time="2008-01-01", end_time=end, data_loader={"class": "NestedDataLoader", "kwargs": {"dataloader_l": loaders}},
            infer_processors=[{"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True, "fit_start_time": "2008-01-01", "fit_end_time": "2014-12-31"}},
                              {"class": "Fillna", "kwargs": {"fields_group": "feature"}}],
            learn_processors=[{"class": "DropnaLabel"}, {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}}])
    sh = lambda x: x.mean() / x.std() * np.sqrt(238)
    def bt(cell, kind, name, s, label, a, b):
        if (cell, name) in done: return
        s = s.sort_index().loc[a:b]
        rep, _ = backtest_daily(start_time=a, end_time=b, strategy=TopkDropoutStrategy(signal=s, topk=20 if us else 50, n_drop=2 if us else 5), account=100000000,
            benchmark="^ndx" if us else ("SH000905" if "cn500" in cell else "SH000300"),
            exchange_kwargs=dict(limit_threshold=None if us else 0.095, deal_price="close", open_cost=0.0005, close_cost=0.0005 if us else 0.0015, min_cost=1 if us else 5))
        rep.to_parquet(f"{OUT}/ret__{cell}__{name}.parquet")
        ex = rep["return"] - rep["cost"] - rep["bench"]
        d = pd.concat([s.rename("p"), label.rename("y")], axis=1, join="inner").dropna()
        ic = d.groupby(level="datetime").apply(lambda x: x.p.corr(x.y)).mean()
        c = ex.cumsum()
        row = dict(cell=cell, kind=kind, name=name, exc_sharpe=sh(ex), ic=ic, ann_exc=ex.mean() * 238, mdd_exc=(c - c.cummax().clip(lower=0)).min(), bench_ann=rep["bench"].mean() * 238, days=len(rep))
        pd.DataFrame([row]).to_csv(f"{OUT}/results.csv", mode="a", header=not os.path.exists(f"{OUT}/results.csv"), index=False)
        print("ROW", cell, name, "exc %.3f ic %.4f" % (row["exc_sharpe"], ic), flush=True)
    def saved(pattern):
        return pickle.load(open(sorted(glob.glob(pattern), key=os.path.getmtime)[-1], "rb"))
    def randoms(cell, index, label, a, b):
        rng = np.random.default_rng(0)
        idx = index[(index.get_level_values("datetime") >= a) & (index.get_level_values("datetime") <= b)]
        for k in range(20):
            bt(cell, "random", f"random{k}", pd.Series(rng.standard_normal(len(idx)), index=idx), label, a, b)
    z = lambda s: s.groupby(level="datetime").transform(lambda x: (x - x.mean()) / (x.std() + 1e-12))
    lgb = glob.glob("/p/RD-Agent/git_ignore_folder/RD-Agent_workspace/01a0177b*")[0]
    def score(h, cells, group, end, check=False):
        ts = TSDatasetH(handler=h, segments={"test": ("2017-01-01", end)}, step_len=20)
        preds = []
        for n in range(1, 11):
            s = saved(f"/p/seedtest2/{group}_seed_{n}/mlruns/*/*/artifacts/params.pkl").predict(ts).sort_index()
            if n == 1 and check:
                old = saved(f"/p/seedtest2/{group}_seed_1/mlruns/*/*/artifacts/pred.pkl").iloc[:, 0]
                j = pd.concat([s, old], axis=1, join="inner").dropna()
                print("CHECK", group, "reproduces saved predictions: corr %.6f maxdiff %.6f n %d/%d" % (j.iloc[:, 0].corr(j.iloc[:, 1]), (j.iloc[:, 0] - j.iloc[:, 1]).abs().max(), len(j), len(old)), flush=True)
            preds.append(s)
        label = h.fetch(col_set="label", data_key=DataHandlerLP.DK_I).iloc[:, 0]
        ens = pd.concat([z(s) for s in preds], axis=1).mean(axis=1)
        for cell, a, b in cells:
            for n, s in enumerate(preds, 1):
                bt(cell, f"gru_{group}", f"{group}_s{n}", s, label, a, b)
            bt(cell, f"ens_{group}", f"{group}_ensemble", ens, label, a, b)
        return preds[0].index, label
    if mode == "early":
        h = handler("csi300", "2016-12-31")
        label = h.fetch(col_set="label", data_key=DataHandlerLP.DK_I).iloc[:, 0]
        randoms("early", label.index, label, "2013-01-01", "2016-12-31")
    elif mode == "cn":
        h = handler("csi300", "2023-12-31")
        score(h, [("xfer_cn300_2021_23", "2021-01-01", "2023-12-31")], "model", "2023-12-31", check=True)
        del h
        h = handler("csi300", "2023-12-31", factors=True)
        score(h, [("xfer_cn300_2021_23", "2021-01-01", "2023-12-31")], "factors", "2023-12-31", check=True)
        del h
        h = handler("csi500", "2023-12-31")
        cells = [("xfer_cn500_2017_20", "2017-01-01", "2020-08-01"), ("xfer_cn500_2021_23", "2021-01-01", "2023-12-31")]
        index, label = score(h, cells, "model", "2023-12-31")
        p = saved(f"{lgb}/mlruns/*/*/artifacts/params.pkl").predict(DatasetH(handler=h, segments={"test": ("2017-01-01", "2023-12-31")}))
        for cell, a, b in cells:
            bt(cell, "lgb20", "lgb20_csi300_trained", p, label, a, b); randoms(cell, label.index, label, a, b)
    else:
        r = D.features(D.instruments("nasdaq100"), ["$close/Ref($close,1)-1"], start_time="2017-01-01", end_time="2020-10-30").iloc[:, 0].dropna()
        ew = r.groupby(level="datetime").mean(); q = D.features(["^ndx"], ["$close/Ref($close,1)-1"], start_time="2017-01-01", end_time="2020-10-30").iloc[:, 0].droplevel(0)
        print("SANITY ndx members: |daily return|>50%%: %d of %d; equal-weight ann %.3f vs index %.3f; corr %.3f" % ((r.abs() > 0.5).sum(), len(r), ew.mean() * 238, q.mean() * 238, ew.corr(q)), flush=True)
        h = handler("nasdaq100", "2020-10-30")
        cells = [("xfer_ndx_2017_20", "2017-01-01", "2020-10-30")]
        index, label = score(h, cells, "model", "2020-10-30")
        p = saved(f"{lgb}/mlruns/*/*/artifacts/params.pkl").predict(DatasetH(handler=h, segments={"test": ("2017-01-01", "2020-10-30")}))
        for cell, a, b in cells:
            bt(cell, "lgb20", "lgb20_csi300_trained", p, label, a, b); randoms(cell, label.index, label, a, b)
    print("EVAL_DONE", mode, flush=True)

if __name__ == "__main__":
    main(sys.argv[1])
