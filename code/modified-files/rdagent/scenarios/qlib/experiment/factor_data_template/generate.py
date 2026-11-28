import qlib

qlib.init(provider_uri="~/.qlib/qlib_data/cn_data")

from qlib.data import D

instruments = D.instruments()
fields = ["$open", "$close", "$high", "$low", "$volume", "$factor"]
data = D.features(instruments, fields, freq="day").swaplevel().sort_index().loc["2008-12-29":].sort_index()

data.to_hdf("./daily_pv_all.h5", key="data")


fields = ["$open", "$close", "$high", "$low", "$volume", "$factor"]
# Debug sample: first 100 instruments that actually have data in the debug window
# (the dataset includes delisted stocks, which have no rows in 2018-2019).
debug = D.features(instruments, fields, start_time="2018-01-01", end_time="2019-12-31", freq="day").swaplevel().sort_index()
debug_instruments = debug.reset_index()["instrument"].unique()[:100]
data = debug.swaplevel().loc[debug_instruments].swaplevel().sort_index()

data.to_hdf("./daily_pv_debug.h5", key="data")
