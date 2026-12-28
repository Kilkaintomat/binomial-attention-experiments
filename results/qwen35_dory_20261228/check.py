"""Recompute the 28 December tables from the released validation measurements."""
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev
from math import sqrt, isclose
import numpy as np

HERE = Path(__file__).resolve().parent

def rows(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))

def close(a, b, tol=1e-8):
    assert isclose(float(a), float(b), rel_tol=0, abs_tol=tol), (a, b)

A = ("ctrl", "1a", "1b", "1c")
S = (11, 22, 33)
D = (*range(1, 9), 12, 16, 24, 32)
R = (0, 16, 32, 64, 96)
O = ("direct", "shuffle")
def key(x):
    return x["arm"], int(x["seed"]), int(x["depth"]), int(x["r"]), x["order"]
raw = rows("vt_validation.csv")
vt = {key(x): x for x in raw}
assert len(raw) == len(vt) == 1440 and set(vt) == set(product(A, S, D, R, O))
for d, o in product(D, O):
    assert len({vt[a,s,d,r,o]["hash"] for a,s,r in product(A,S,R)}) == 1
old = rows("../qwen35_20261227/vt_d12.csv")
assert len(old) == 120
for x in old:
    y = vt[key(x)]
    assert all(x[k] == y[k] for k in x if k != "chosen")
    assert int(x["chosen"]) == int(x["r"] == y["chosen"])

def val(a, d, r, o="direct", field="accuracy"):
    return [100 * float(vt[a,s,d,r,o][field]) for s in S]

selected = {}
for a in A:
    scores = {r:mean(val(a,12,r)) for r in R[1:]}
    picked = selected[a] = max(scores, key=scores.get)
    assert {int(x["chosen"]) for x in raw if x["arm"] == a} == {picked}
    if a in ("1a","1b"):
        assert [r for r in scores if scores[r]==scores[picked]] == [32,64,96]
        close(scores[picked], 100*1535/1536)
    for r in R:
        print(a, r, "D12/16/24/32 + shuffled D32",
              [round(mean(val(a,d,r)), 2) for d in (12,16,24,32)]
              + [round(mean(val(a,32,r,"shuffle")), 2)])
    delta = [mean(float(vt[a,s,d,picked,"direct"]["accuracy"]) -
                  float(vt["ctrl",s,d,0,"direct"]["accuracy"]) for d in (16,32))*100 for s in S]
    m = mean(delta)
    half = 4.302652729696142*stdev(delta)/sqrt(3)
    print("Selected",a,picked,"delta vs plain LoRA and t95", *(round(z,2) for z in (m,m-half,m+half)))
assert selected == {"ctrl":16,"1a":32,"1b":32,"1c":32}
for r, count, all4 in [(32,608,4),(64,1534,382)]:
    close(sum(val("1b",32,r))*512/100,count)
    close(sum(val("1b",32,r,field="all4"))*128/100,all4)
    print("1b D32", r, "by seed", val("1b",32,r),
          "color L15",mean(val("1b",32,r,field="color_L15")))
print("Change in pp", mean(val("1b",32,64))-mean(val("1b",32,32)))

gate = json.loads((HERE / "dory/gate.json").read_text())
def weighted(rr, col):
    return sum(weight * mean(float(x[col]) for x in rr if x["row"]=="ordinary" and x["dataset"]==group)
               for group,weight in (("FineWeb",.5),("VT4",.25),("VT8",.25)))
attn = rows("dory/attention.csv")
for t in "123":
    for col in ("tv","hit"):
        close(weighted([x for x in attn if x["t"]==t],col),gate[col+t])
heads = {(x["layer"],x["head"]) for x in attn}
tv = [weighted([x for x in attn if x["t"]=="2" and (x["layer"],x["head"])==h],"tv") for h in heads]
assert len(heads)==gate["moving"]==72 and min(tv)>.1
close(weighted([x for x in rows("dory/states.csv") if x["t"]=="3"],"linear_projection"),gate["projection"])
assert gate["short"] and gate["projection"]<.1
print("TV range",min(tv),max(tv))

grid = rows("dory/grid.csv")
models = {x["point"] for x in grid if int(x["selected"])}
assert len(grid)==56 and len(models)==9
timing = rows("dory/timing.csv")
quality = rows("dory/quality.csv")
assert len(quality)==len({(x["point"],x["task"]) for x in quality})==108
assert len(timing)==len({(x["point"],x["batch"],x["length"]) for x in timing})==36
assert {x["point"] for x in timing}=={x["point"] for x in quality}==models
ms = {}
for row in timing:
    tt = list(map(float,row["times_ms"].split()))
    assert len(tt)==int(row["repeats"])==50 and int(row["warmup"])==10
    close(median(tt),row["median_ms"],.00011)
    if row["batch"]=="1" and row["length"]=="1024":
        ms[row["point"]] = float(row["median_ms"])
by = rows("dory/bpb1024.csv")
assert len(by)==4500
rng = np.random.default_rng(31227)
weights = np.vstack([np.ones(500),rng.multinomial(500,[1/500]*500,2000)]).astype(float)
q = {}
reference = None
for name in sorted(models):
    docs = sorted([x for x in by if x["point"]==name], key=lambda x:int(x["pair"]))
    assert [int(x["pair"]) for x in docs]==list(range(500))
    bits = np.array([float(x["bits"]) for x in docs])
    sizes = np.array([float(x["bytes"]) for x in docs])
    if reference is None:reference=sizes
    assert np.array_equal(sizes,reference) and min(sizes)>0
    q[name]=(weights@bits)/(weights@sizes)
    reported=next(x for x in quality if x["task"]=="bpb1024" and x["point"]==name)
    close(q[name][0],reported["value"])
    for col,v in zip(("low","high"),np.percentile(q[name][1:],[2.5,97.5])):
        close(v,reported[col])
    print(name,round(q[name][0],6),round(ms[name],2))
tail="TAIL-A(2,2,a)"
for a,b in [("FREEZE(2)","FULL(4)"),(tail,"FULL(2)")]:
    z=100*(q[a]/q[b]-1)
    print("Relative BPB change (%)",a,b,z[0],np.percentile(z[1:],[2.5,97.5]))
f=(ms[tail]-ms["FULL(2)"])/(ms["FULL(3)"]-ms["FULL(2)"])
assert 0<f<1
diff=q[tail]-((1-f)*q["FULL(2)"]+f*q["FULL(3)"])
match=next(x for x in rows("dory/matched.csv") if x["point"]==tail and x["task"]=="bpb1024" and x["batch"]=="1")
close(diff[0],-float(match["advantage"]))
for k,x in zip(("high","low"),np.percentile(diff[1:],[2.5,97.5])):close(x,-float(match[k]))
print("Equal-time BPB increase",diff[0],np.percentile(diff[1:],[2.5,97.5]))
print("OK")
