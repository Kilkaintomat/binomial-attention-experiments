"""Verify the frozen public validation slice, including partial seed coverage."""
import csv
import json
import math
import statistics as stat
from pathlib import Path

BASE = Path(__file__).resolve().parent
SEEDS = (11, 22, 33)
POWERS = (0, 16, 32, 64, 96)
DEPTHS = (*range(1, 9), 12, 16, 24, 32)
ORDERS = ("direct", "shuffle")


def rows(path):
    with (BASE / path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(row):
    return int(row["seed"]), int(row["depth"]), row["order"], int(row["r"])


def verify_vt():
    snapshot = json.loads((BASE / "snapshot.json").read_text())
    data = rows("vt_2a.csv")
    v = {key(t): t for t in data}
    assert len(v) == len(data)
    valid = {(s, d, o, r) for s in SEEDS for d in DEPTHS for o in ORDERS for r in POWERS}
    assert set(v) <= valid
    progress = rows("progress.csv")
    assert len(progress) == 12
    assert {(r["arm"], int(r["seed"])) for r in progress} == {
        (a, s) for a in ("2a", "2b", "2c", "2d") for s in SEEDS}
    for t in progress:
        assert 0 <= int(t["steps"]) <= 500
        if t["done"] == "1":
            assert t["steps"] == "500"
        if t["arm"] == "2a":
            assert t["done"] == "1"
            assert int(t["measurements"]) == sum(s == int(t["seed"]) for s, *_ in v)
    control = {(a["arm"], *key(a)): a for a in rows("../qwen35_dory_20261228/vt_validation.csv")}
    init = {(a["arm"], int(a["seed"])): a for a in rows("../a100_20261228/vt_runs.csv")}
    for s in SEEDS:
        for field in ("stream_hash", "initial_weights_hash"):
            assert len({init[a, s][field] for a in ("ctrl", "1a", "2a")}) == 1
        assert int(init["2a", s]["labelled"]) == 0
    for k, t in v.items():
        correct, all4 = int(t["correct_512"]), int(t["all4_128"])
        assert 0 <= all4 <= 128 and 4*all4 <= correct <= 384 + all4
        for arm in ("1a", "ctrl"):
            assert t["hash"] == control[(arm, *k)]["hash"]
    historical = rows("../a100_20261228/vt_2a_d12.csv")
    assert len(historical) == 30
    for x in historical:
        t = v[key(x)]
        assert t["hash"] == x["hash"]
        assert float(x["accuracy"]) == int(t["correct_512"])/512
        assert float(x["all4"]) == int(t["all4_128"])/128
    def pct(s, d, o, r):
        return 100 * int(v[s, d, o, r]["correct_512"])/512
    def mean12(r, o="direct"):
        return stat.mean(pct(s, 12, o, r) for s in SEEDS)
    selected = max(POWERS[1:], key=mean12)
    assert selected == snapshot["selected_r"] == 96
    assert [sum(int(v[s, 12, "direct", r]["correct_512"]) for s in SEEDS)
            for r in (64, 96)] == [1477, 1478]
    assert all(int(init["2a", s]["r_d12"]) == selected for s in SEEDS)
    print(snapshot["time"], len(v), "rows. D12, mean across seeds")
    for r in POWERS:
        print(r, round(mean12(r), 3), round(mean12(r, "shuffle"), 3))
    print("seed D direct shuffled 1a_same_r ctrl_off all4_direct")
    for s in SEEDS:
        if all((s, d, "direct", selected) in v for d in range(1, 9)):
            print(s, "D1–8", round(stat.mean(pct(s, d, "direct", selected) for d in range(1, 9)), 3))
        for d in (12, 16, 24, 32):
            k = s, d, "direct", selected
            if k not in v:
                continue
            shuffled = (s, d, "shuffle", selected)
            print(s, d, round(pct(*k), 3), round(pct(*shuffled), 3) if shuffled in v else "pending",
                  round(100*float(control[("1a", *k)]["accuracy"]), 3),
                  round(100*float(control["ctrl", s, d, "direct", 0]["accuracy"]), 3),
                  round(100*int(v[k]["all4_128"])/128, 3))
    return v, control


def verify_graphs():
    paired = rows("cpu/graph_paired.csv")
    assert len(paired) == 6
    for family in ("er", "dag"):
        data = rows(f"cpu/{family}.csv")
        assert len(data) == 30
        for r in (16, 32, 64):
            p, = [x for x in paired if x["family"] == family and int(x["r"]) == r]
            a = {(t["model"], int(t["seed"])): float(t["ba"]) for t in data if int(t["r"]) == r}
            assert len(a) == 10
            for label, column in (("F4", "f4"), ("MAGNA-A", "magna")):
                assert math.isclose(float(p[column]), stat.mean(x for (m, _), x in a.items() if m == label))
            assert all(int(x["n"]) == 4000 for x in data)
            means = [float(t["mean"]) for t in data if int(t["r"]) == r]
            assert max(means) - min(means) < 1e-8
            diffs = [a["F4", s] - a["MAGNA-A", s] for s in (11, 23, 37, 53, 71)]
            delta = stat.mean(diffs)
            margin = 2.776445105*stat.stdev(diffs)/math.sqrt(5)
            for k, value in (("delta", delta), ("lo", delta-margin), ("hi", delta+margin)):
                assert math.isclose(value, float(p[k]), abs_tol=1e-8)
            assert delta-margin <= 0 <= delta+margin
    cycles = rows("cpu/cycles_check.csv")
    assert len(cycles) == 15 and sum(int(t["n"]) for t in cycles) == 1500
    assert all(int(x["disagreements"]) == 0 for x in cycles)
    curves = rows("cpu/cycles_composed.csv")
    assert len(curves) == 3*5*4*2*32
    for model in ("F4-bin", "F4-exp", "F4-geo"):
        ba = stat.mean(float(t["ba"]) for t in cycles if t["model"] == model)
        final = [t for t in curves if t["model"] == model and t["step"] == "32"
                 and t["block"] == "4" and t["reachable"] == "1"]
        assert len(final) == 5
        assert all(float(t["kernel_target"]) == 0 for t in curves if t["reachable"] == "0")
        assert all(float(t["absorbing"]) == 0 for t in curves)
        print(model, "cycle and self-loop percentages",
              round(100*stat.mean(float(t["kernel_cycle"]) for t in final), 2),
              round(100*stat.mean(float(t["self_loop"]) for t in curves
                                  if t["model"] == model and t["reachable"] == "1"
                                  and t["step"] == "32"), 2))
        print(model, "BA", round(100*ba, 2), "target flow",
              round(100*stat.mean(float(t["kernel_target"]) for t in final), 4))
    assert max(float(t["max_error"]) for t in rows("cpu/kernel_check.csv")) < 1e-12


if __name__ == "__main__":
    verify_vt()
    verify_graphs()
    print("Checks passed")
