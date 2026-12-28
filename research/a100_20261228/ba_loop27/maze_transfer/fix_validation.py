"""Evaluate prespecified input, diffusion and decoder changes on fresh validation mazes."""
import argparse
import math
import tempfile
from pathlib import Path

import numpy as np
import torch

from transport_reasoning.training import setup
from .data import DATA, SHARD_SIZE, grid_edges, ids_of, new_rows, persist
from .dataset import MazeSet
from .evaluate import checkpoint
from .models import build, set_horizon, trainable_hash
from .restore import PROTOCOL, ROOT, read, save, sha


PLAN = Path("configs/maze_transfer/fix_validation.json")
DEST = ROOT / "validation_fixes_20261130"


def prepare_sets(plan, path):
    path.mkdir(parents=True, exist_ok=True)
    sets = []
    for side, master in plan["dataset_seeds"].items():
        size = int(side)
        name = f"validation{size}"
        forbidden = set()
        for meta in sorted(DATA.glob("*.json")):
            registered = read(meta)
            if registered["size"] == size:
                forbidden.update(ids_of(registered["name"]))
        if not (path / f"{name}.json").exists():
            selected = []
            used = set(forbidden)
            shard = 0
            while len(selected) < plan["count_per_size"]:
                count = min(SHARD_SIZE, plan["count_per_size"] - len(selected))
                for row in new_rows((size, "dfs", master, shard, count, False)):
                    if row[0] not in used:
                        selected.append(row)
                        used.add(row[0])
                shard += 1
            persist(name, selected, size, "dfs", master, "validation", path)
        ds = MazeSet(name, path)
        ids = set(ds.ids.tolist())
        assert ds.meta["seed"] == master and ds.meta["split"] == "validation"
        assert len(ids) == len(ds) == plan["count_per_size"] and ids.isdisjoint(forbidden)
        sets.append(ds)
    return sets


def variants(method, size):
    if size == 8:
        return ["native"]
    names = ["native", "scale_coordinates"]
    if method.endswith("-seq"):
        names.extend(["grid_neighbors", "scale_coordinates+grid_neighbors"])
    if method == "MAGNA-graph":
        names.extend(["size_alpha", "scale_coordinates+size_alpha"])
    return names


def add_grid_neighbors(ds):
    positions = ds.positions.copy()
    left, right = grid_edges(ds.size)
    positions[left, right] = True
    positions[right, left] = True
    if ds.size == 8:
        assert np.array_equal(ds.positions, positions)
    return positions


def output_file(dest, method, seed, size, horizon):
    return dest / "predictions" / method / f"seed_{seed}" / f"dfs{size}_r{horizon}.npz"


@torch.inference_mode()
def evaluate_set(model, device, method, ds, names, batch_size, threshold):
    sequence = method.endswith("-seq")
    grid_mask = torch.as_tensor(add_grid_neighbors(ds), device=device) if sequence else None
    native_masks = []
    threshold_masks = []
    for name in names:
        if method == "MAGNA-graph":
            for block in model.blocks:
                block.alpha = 0.15 * 8 / ds.size if "size_alpha" in name else 0.15
        result = []
        adjusted = []
        for start in range(0, len(ds), batch_size):
            indices = np.arange(start, min(start + batch_size, len(ds)))
            batch = ds.batch(indices, device, seq=sequence)
            if "scale_coordinates" in name:
                batch["x"][:, :, 4:6] *= 7 / (ds.size - 1)
            if "grid_neighbors" in name:
                batch["mask"] = grid_mask.expand(len(indices), -1, -1)
            logits = model(batch).squeeze(-1).cpu().numpy()
            if logits.shape != (len(indices), ds.n) or not np.isfinite(logits).all():
                raise ValueError("Invalid logits")
            result.append(np.packbits(logits >= 0, axis=1))
            adjusted.append(np.packbits(logits >= threshold, axis=1))
        native_masks.append(np.concatenate(result))
        threshold_masks.append(np.concatenate(adjusted))
    return np.stack(native_masks), np.stack(threshold_masks)


def run(dest):
    plan = read(PLAN)
    plan_hash = sha(PLAN)
    source_hash = sha(__file__)
    dest.mkdir(parents=True, exist_ok=True)
    version = dict(protocol=plan_hash, evaluator=source_hash)
    if (dest / "version.json").exists() and read(dest / "version.json") != version:
        raise ValueError("Use a separate output directory for a different protocol or evaluator")
    save(dest / "version.json", version)
    sets = prepare_sets(plan, dest / "data")
    threshold = math.log(read(PROTOCOL)["new_training"]["pos_weight"])
    for seed in plan["seeds"]:
        for method in plan["methods"]:
            _, state, prov, cfg = checkpoint(method, seed)
            device = setup(cfg)
            assert device.type == "cuda"
            for horizon in plan["horizons"]:
                model = build(method, cfg).to(device).eval()
                model.load_state_dict(state["model"], strict=True)
                before = trainable_hash(model)
                set_horizon(model, method, horizon)
                for ds in sets:
                    path = output_file(dest, method, seed, ds.size, horizon)
                    names = variants(method, ds.size)
                    meta = dict(protocol=plan_hash, evaluator=source_hash, checkpoint=prov["checkpoint_sha256"],
                                dataset=ds.meta["sha256"], method=method, seed=seed, horizon=horizon, size=ds.size)
                    if path.is_file():
                        with np.load(path) as archive:
                            if any(archive[k].item() != v for k, v in meta.items()) or archive["variants"].tolist() != names:
                                raise ValueError(f"Incompatible saved result {path}")
                        continue
                    pred, adjusted = evaluate_set(model, device, method, ds, names, plan["batch"], threshold)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as f:
                        np.savez_compressed(f, **meta, variants=names, native=pred, threshold=adjusted)
                    Path(f.name).replace(path)
                assert trainable_hash(model) == before
            print(f"Completed {method} seed {seed}", flush=True)
    print("Validation predictions complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEST)
    run(parser.parse_args().dest)
