import numpy as np

def add_features(x):
    x = x.copy()
    binder = x["cement"] + x["slag"] + x["flyash"]
    x["w_c"] = x["water"] / x["cement"]
    x["w_binder"] = x["water"] / binder
    x["scm_binder"] = (x["slag"] + x["flyash"]) / binder
    x["sp_binder"] = x["superplasticizer"] / binder
    x["agg_ratio"] = x["coarseaggregate"] / x["fineaggregate"]
    x["log_age"] = np.log(x["age"])
    return x