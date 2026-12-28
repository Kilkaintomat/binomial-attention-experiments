"""Reproduce the 22:27 MSK tables from the public 28 December snapshots."""
import csv
import math
from itertools import product
from pathlib import Path
from statistics import mean, stdev

BASE = Path(__file__).resolve().parent
SEEDS = (11, 22, 33)
DEPTHS = (*range(1, 9), 12, 16, 24, 32)
POWERS = (0, 16, 32, 64, 96)
ORDERS = ("direct", "shuffle")
ARMS = ("2a", "2b", "2c", "2d")
LOOP = (11, 23, 37, 53, 71)
SPLITS = ("validation8", "validation12", "confirm12", "validation16", "confirm16")
METHODS = ("F4", "MAGNA-native", "MAGNA-A", "MAGNA-B", "MAGNA-B-fixed",
           "MAGNA-positive", "Diffuser-kernel")
PHRASES = ("takes", "gets value from", "<-", "is a copy of", "копирует")


def read(name):
    with (BASE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fmt(value):
    return "—" if value is None else f"{value:.2f}".replace(".", ",")


def paired(a, b):
    """Two-sided 95% t-interval across matched seeds, in percentage points."""
    assert len(a) == len(b)
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    x = mean(diffs)
    half = {3: 4.30265273, 5: 2.77644511}[n] * stdev(diffs) / math.sqrt(n)
    return [fmt(t) for t in (x, x - half, x + half)]


def vt_data():
    def key(t):
        return int(t["seed"]), int(t["depth"]), t["order"], int(t["r"])

    ref = {(x["arm"], *key(x)): x for x in read("../qwen35_dory_20261228/vt_validation.csv")}
    init = {(x["arm"], int(x["seed"])): x for x in read("../a100_20261228/vt_runs.csv")}
    runs = read("vt_runs.csv")
    assert len(runs) == 12
    assert {(x["arm"], int(x["seed"])) for x in runs} == set(product(ARMS, SEEDS))
    for x in runs:
        old = init["1a", int(x["seed"])]
        assert x["stream"] == old["stream_hash"] and x["init"] == old["initial_weights_hash"]
        assert int(x["steps"]) == 500
        assert int(x["labelled"]) == {"2c": 400, "2d": 40}.get(x["arm"], 0)

    raw = read("vt_scores.csv")
    fresh = {(x["arm"], *key(x)): x for x in raw}
    assert len(raw) == len(fresh) == 1374
    expected = set(product(ARMS, SEEDS, DEPTHS, ORDERS, POWERS))
    # Seed 33 of 2b had D12, D1-4 and four direct D5 settings at the cutoff.
    missing = {k for k in expected if k[:2] == ("2b", 33) and k[2] not in (1, 2, 3, 4, 12)
               and not (k[2] == 5 and k[3] == "direct" and k[4] != 96)}
    assert expected - fresh.keys() == missing and fresh.keys() <= expected
    for a, s, d, o, r in fresh:
        z = fresh[a, s, d, o, r]
        assert z["hash"] == ref["1a", s, d, o, r]["hash"]
        assert 0 <= 4 * int(z["all4_128"]) <= int(z["correct_512"]) <= 512
    for old in read("../vt_20261228_partial/vt_2a.csv"):
        assert dict(arm="2a", **old) == fresh[("2a", *key(old))]
    values = {k: 100 * float(x["accuracy"]) for k, x in ref.items()}
    values.update({k: 100 * int(x["correct_512"]) / 512 for k, x in fresh.items()})
    return values, fresh, runs


def vt_tables():
    values, fresh, runs = vt_data()

    def point(a, r, d=32, o="direct"):
        return [values.get((a, s, d, o, r)) for s in SEEDS]

    def score(a, r, d=32, o="direct"):
        data = point(a, r, d, o)
        return mean(data) if None not in data else None

    selected, progress, choices = [], [], []
    for arm in ARMS:
        sel = max(POWERS[1:], key=lambda k: score(arm, k, 12))
        assert {int(x["r"]) for x in runs if x["arm"] == arm} == {sel}
        selected.append([arm, str(sel), *[fmt(score(arm, sel, d)) for d in (12, 16, 24, 32)],
                         fmt(score(arm, sel, 32, "shuffle"))])
        choices.append([arm, *[fmt(score(arm, r, 12)) for r in POWERS]])
        counts = [sum(k[:2] == (arm, s) for k in fresh) for s in SEEDS]
        progress.append([arm, *map(str, counts), str(sum(counts)) + "/360"])
    arms = ("ctrl", "1a", "1b", "1c", *ARMS)
    curve = [[a, *[fmt(score(a, r)) for r in POWERS]] for a in arms]
    per_seed = [[a, *map(fmt, point(a, 96)), fmt(score(a, 96)),
                 fmt(score(a, 96, 32, "shuffle"))] for a in arms]
    contrasts = [[a + " − " + b, str(r), *paired(point(a, r), point(b, r))]
                 for a, b in (("2c", "2d"), ("1a", "2c")) for r in (64, 96)]
    depth = []
    for s, d in product(SEEDS, (12, 16, 24, 32)):
        z = fresh["2a", s, d, "direct", 96]
        depth.append([str(s), f"D{d}", fmt(values["2a", s, d, "direct", 96]),
                      fmt(values["2a", s, d, "shuffle", 96]),
                      fmt(100 * int(z["all4_128"]) / 128),
                      fmt(values["1a", s, d, "direct", 96]), fmt(values["ctrl", s, d, "direct", 0])])
    return dict(selected=selected, progress=progress, choices=choices, curve=curve,
                per_seed=per_seed, contrasts=contrasts, depth=depth)


def maze_tables():
    raw = read("maze_3c.csv")
    maze = {(x["data"], x["method"], int(x["seed"]), int(x["r"])): x for x in raw}
    expected = set(product(SPLITS, METHODS, LOOP, (16, 32, 64)))
    expected.update(product(SPLITS, ["R64"], LOOP, [1]))
    assert len(raw) == len(maze) == 550 and set(maze) == expected
    for split in SPLITS:
        assert len({x["sha256"] for x in raw if x["data"] == split}) == 1
    assert len({x["sha256"] for x in raw}) == 5
    for k, x in maze.items():
        assert int(x["n"]) == 1000 and 0 <= float(x["solved"]) <= 100
        d, m, s, r = k
        if m in ("MAGNA-A", "MAGNA-B"):
            assert math.isclose(float(x["mean_per_block"]), float(maze[d, "F4", s, r]["mean_per_block"]))
        if m == "Diffuser-kernel":
            assert x == dict(maze[d, "MAGNA-A", s, r], method=m)

    def vals(m, d):
        return [float(maze[d, m, s, 32]["solved"]) for s in LOOP]

    main = [[m, *[fmt(mean(vals(m, split))) for split in SPLITS]] for m in METHODS[:4]]
    pairs = [[d, m, *paired(vals("F4", d), vals(m, d))]
             for d in SPLITS[1:] for m in ("MAGNA-A", "MAGNA-B")]
    return dict(maze=main, maze_pairs=pairs)


def other_tables():
    kin = read("kin_gate.csv")
    assert len(kin) == 12
    assert {(int(x["seed"]), int(x["depth"]), x["order"]) for x in kin} == set(product(SEEDS, (1, 2), ORDERS))
    assert all(x["simple"] == "0" and x["split"] == "gate" and x["mode"] == "lora" for x in kin)
    gate = []
    for d in (1, 2):
        group = [x for x in kin if int(x["depth"]) == d]
        assert {int(x["n"]) for x in group} == {96 * d}
        acc = [100 * mean(float(x["accuracy"]) for x in group if int(x["seed"]) == s) for s in SEEDS]
        assert mean(acc) >= 90
        gate.append([f"D{d}", *map(fmt, acc), fmt(mean(acc))])
    phrases = read("phrases_d12.csv")
    q = {(int(x["phrase_id"]), int(x["seed"]), int(x["r"])): int(x["correct_512"]) for x in phrases}
    assert len(q) == len(phrases) == 75
    wording = [[word, *[fmt(100 * mean(q[i, s, r] for s in SEEDS) / 512) for r in (32, 64, 96)]]
               for i, word in enumerate(PHRASES, 1)]
    loops = read("loop_pilot.csv")
    assert len(loops) == 2 and all(x["steps"] == "30000" and x["seed"] == "11" for x in loops)
    assert [fmt(100 * float(x["best_val"])) for x in loops] == ["100,00", "99,30"]
    legacy = read("text_maze.csv")
    assert len(legacy) == 34 and all(float(x["em_percent"]) == 0 for x in legacy if "dev12" in x["split"])
    orig = sorted((x["mask"], x["method"], x["em_percent"]) for x in legacy if "dev8_orig_0_" in x["split"])
    assert [x[2] for x in orig] == ["0.73", "0.63", "58.90", "6.80"]
    return dict(gate=gate, wording=wording)


def tables():
    return {**vt_tables(), **maze_tables(), **other_tables()}


if __name__ == "__main__":
    report = (BASE.parents[1] / "REPORT_20261228_COMBINED_RU.md").read_text(encoding="utf-8")
    for group, rows in tables().items():
        for row in rows:
            line = "| " + " | ".join(row) + " |"
            assert line in report, (group, line)
        print(group, len(rows), "rows verified")
    print("22:27 MSK snapshot verified.")
