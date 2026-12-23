"""Rebuild paired estimates and check all depths in matched.csv with the standard library."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

def read_csv(filename):
    with Path(__file__).with_name(filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))

data = read_csv("pairs.csv")
audit = read_csv("audit.csv")
assert sum(int(r["matched"]) for r in audit) == 8738
assert all(r["rows_csv"] == r["matched"] for r in audit)
assert len(data) == len({(r["depth"],r["order"],r["seed"]) for r in data}) == 66
for r in data:
    assert int(r["gain"])-int(r["loss"]) == int(r["transfer_correct"])-int(r["base_correct"])
    assert int(r["changed"]) >= int(r["gain"])+int(r["loss"])

matches = read_csv("matched.csv")
assert len(matches) == 52
for saved in matches:
    d = saved["depth"]
    depths = list(range(1,9)) if d == "1-8" else [int(v) for v in d.split("+")]
    rows = [r for r in data if int(r["depth"]) in depths and r["order"] == saved["order"]]
    assert len(rows) == 3*len(depths)
    field, den = ("correct","questions") if saved["metric"] == "acc" else ("all4","graphs")
    deltas = []
    for seed in ["11","22","33"]:
        part = [r for r in rows if r["seed"] == seed]
        deltas.append(100*sum(int(r["transfer_"+field])-int(r["base_"+field]) for r in part)
                      /sum(int(r[den]) for r in part))
        assert math.isclose(deltas[-1],float(saved["seed"+seed+"_pp"]),abs_tol=1e-8)
    m = mean(deltas)
    half = 4.3026527297*stdev(deltas)/math.sqrt(len(deltas))
    for x in ["base","transfer"]:
        acc = 100*sum(int(r[x+"_"+field]) for r in rows)/sum(int(r[den]) for r in rows)
        assert math.isclose(acc, float(saved[x+"_pct"]),abs_tol=1e-8)
    for key,value in zip(["delta_pp","low95_pp","high95_pp"],[m,m-half,m+half]):
        assert math.isclose(float(saved[key]),value,abs_tol=1e-8)
    if d == "16+32":
        print(saved["order"], saved["metric"], "delta and 95% CI in pp", *(round(u,4) for u in [m,m-half,m+half]))
print("Verified",len(matches),"aggregate rows from",len(data),"paired count rows.")
