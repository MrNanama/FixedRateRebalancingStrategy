# data coverage only (counts of non-missing values), no performance
import qlib; from qlib.data import D
qlib.init(provider_uri="~/.qlib/qlib_data/cn_data", region="cn")
if __name__=="__main__":
    for name,ins in [("csi300",D.instruments("csi300")),("SH000300",["SH000300"])]:
        d=D.features(ins,["$close","$volume"],start_time="2020-08-01",end_time="2026-11-24")
        y=d.index.get_level_values("datetime").year
        g=d.notna().groupby(y).mean().round(3); g["names_per_day"]=d["$close"].notna().groupby(d.index.get_level_values("datetime")).sum().groupby(lambda t:t.year).mean().round(0)
        print("COV",name); print(g.to_string())
