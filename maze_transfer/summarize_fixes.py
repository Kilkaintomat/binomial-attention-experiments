"""Recompute the validation tables and paired seed intervals from packed predictions."""
import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import DATA, ids_of
from .dataset import MazeSet
from . import fix_validation
from .fix_validation import DEST, PLAN, output_file, variants
from .restore import ROOT, read, save, sha
from .tables import T95


OUT = Path("results/maze_fix_validation_20261130")
KEYS = ("method", "size", "horizon", "variant", "decoder")
RATES = ("solved_pct", "vertex_f1")


def save_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def collect(dest, plan):
    version = read(dest / "version.json")
    assert version == {"protocol": sha(PLAN), "evaluator": sha(fix_validation.__file__)}
    rows = []
    manifest = {}
    length_counts = defaultdict(dict)
    for side, master in plan["dataset_seeds"].items():
        size = int(side)
        ds = MazeSet(f"validation{size}", dest / "data")
        ids = set(ds.ids.tolist())
        assert ds.meta["seed"] == master and ds.meta["split"] == "validation"
        assert len(ids) == len(ds) == plan["count_per_size"]
        for path in DATA.glob("*.json"):
            old = read(path)
            if old["size"] == size:
                assert ids.isdisjoint(ids_of(old["name"]))
        truth = ds.y.astype(bool)
        indices = np.arange(len(ds))
        ends = ds.data["start"], ds.data["goal"]
        assert all(truth[indices, end].all() for end in ends)
        manifest[f"data/{ds.name}.npz"] = ds.meta["sha256"]
        for method in plan["methods"]:
            parent = "origin" if method == "F4-graph" else "training"
            for seed in plan["seeds"]:
                directory = ROOT / parent / method / f"seed_{seed}"
                weights = sha(directory / "checkpoint_best.pt")
                assert weights == read(directory / "provenance.json")["checkpoint_sha256"]
                for h in plan["horizons"]:
                    path = output_file(dest, method, seed, size, h)
                    manifest[str(path.relative_to(dest))] = sha(path)
                    with np.load(path) as archive:
                        expected = dict(version, dataset=ds.meta["sha256"], checkpoint=weights,
                                        method=method, seed=seed, size=size, horizon=h)
                        assert all(archive[k].item() == v for k, v in expected.items())
                        names = archive["variants"].tolist()
                        assert names == variants(method, size)
                        masks = [np.unpackbits(archive[k], axis=2, count=ds.n).astype(bool)
                                 for k in ("native", "threshold")]
                    native, threshold = masks
                    assert native.shape == threshold.shape == (len(names), len(ds), ds.n)
                    assert not np.any(threshold & ~native)
                    for name, pred, calibrated in zip(names, native, threshold):
                        endpoints = pred.copy()
                        for end in ends:
                            endpoints[indices, end] = True
                        for decoder, mask in (("native", pred), ("known_endpoints", endpoints),
                                              ("loss_weight_threshold", calibrated)):
                            correct = (mask == truth).all(axis=1)
                            solved = int(correct.sum())
                            tp = int((mask & truth).sum())
                            fp = int((mask & ~truth).sum())
                            fn = int((~mask & truth).sum())
                            rows.append(dict(method=method, size=size, horizon=h, variant=name, decoder=decoder,
                                             seed=seed, objects=len(ds), solved=solved, solved_pct=100*solved/len(ds),
                                             vertex_f1=2*tp/(2*tp+fp+fn), tp=tp, fp=fp, fn=fn,
                                             ids_sha256=ds.meta["ids_sha256"], checkpoint_sha256=weights))
                            if size == 16 and h == 32 and decoder == "native":
                                lengths = ds.data["length"]
                                for low, high in ((1, 4), (5, 16), (17, 32), (33, 64), (65, 255)):
                                    selected = (lengths >= low) & (lengths <= high)
                                    group = method, name, low, high, int(selected.sum())
                                    length_counts[group][seed] = int(correct[selected].sum())
    return rows, manifest, length_counts


def summarize(dest=DEST, out=OUT):
    plan = read(PLAN)
    rows, files, length_counts = collect(dest, plan)
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[k] for k in KEYS)
        assert row["seed"] not in groups[key]
        groups[key][row["seed"]] = row
    summary, differences = [], []
    for key, sample in sorted(groups.items()):
        assert set(sample) == set(plan["seeds"])
        method, size, h, variant, decoder = key
        common = dict(zip(KEYS, key))
        common.update(n_seeds=len(sample), unique_mazes=plan["count_per_size"])
        aggregate = dict(common)
        for metric in RATES:
            values = [r[metric] for r in sample.values()]
            aggregate[metric + "_mean"] = statistics.mean(values)
            aggregate[metric + "_sd"] = statistics.stdev(values)
        summary.append(aggregate)
        comparisons = {"vs_native": (h, "native", "native")}
        if decoder != "native" and variant != "native":
            comparisons["decoder_same_inputs"] = (h, variant, "native")
        if "+" in variant and decoder == "native":
            for single in variant.split("+"):
                comparisons["vs_" + single] = (h, single, decoder)
        if h == 32 and decoder == "native":
            comparisons["horizon_same_inputs"] = (16, variant, decoder)
        for contrast, (left_h, left_variant, left_decoder) in comparisons.items():
            left_key = method, size, left_h, left_variant, left_decoder
            if key == left_key:
                continue
            left = groups[left_key]
            assert set(left) == set(sample)
            for s, r in sample.items():
                assert r["ids_sha256"] == left[s]["ids_sha256"] and r["checkpoint_sha256"] == left[s]["checkpoint_sha256"]
            diff = dict(common, contrast=contrast, left_horizon=left_h,
                        left_variant=left_variant, left_decoder=left_decoder)
            for metric in RATES:
                values = [r[metric] - left[s][metric] for s, r in sample.items()]
                mean = statistics.mean(values)
                radius = T95[len(values)]*statistics.stdev(values)/math.sqrt(len(values))
                diff.update({metric + "_diff": mean, metric + "_ci_low": mean-radius, metric + "_ci_high": mean+radius})
            differences.append(diff)
    out.mkdir(parents=True, exist_ok=True)
    save_csv(out / "per_seed.csv", rows)
    save_csv(out / "aggregate.csv", summary)
    save_csv(out / "paired.csv", differences)
    lengths = []
    for (method, name, low, high, count), successes in sorted(length_counts.items()):
        assert set(successes) == set(plan["seeds"]) and count > 0
        fields = {f"solved_seed_{s}": successes[s] for s in plan["seeds"]}
        lengths.append(dict(method=method, variant=name, min_edges=low, max_edges=high,
                            unique_mazes=count, solved_pct_mean=100*statistics.mean(successes.values())/count, **fields))
    save_csv(out / "lengths16_r32.csv", lengths)
    save(out / "verification.json", dict(protocol=sha(PLAN), primary_horizon=plan["primary_horizon"],
         unique_mazes_each=plan["count_per_size"], files=files, seed_rows=len(rows), comparison_rows=len(differences)))
    print(f"Verified {len(files)-len(plan['dataset_seeds'])} prediction archives, {len(rows)} seed-level rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    summarize(args.dest, args.out)
