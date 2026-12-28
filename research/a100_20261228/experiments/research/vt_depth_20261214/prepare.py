"""Prepare the two training pools and one shared validation/test for the VT depth experiment."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent / "language_transport_20261105" / "code"
sys.path.insert(0, str(UPSTREAM))
from data import example, variable_tracking, vt_solver, WordTokenizer
from common import atomic, digest

DEPTHS = (1, 2, 3, 4, 8, 16, 32)
TRAIN_SIZE = 16384
DATA = HERE / "data" / "vt"


def training_rows(cap):
    # At common depths, the smaller pool per cell is a subset of the larger one.
    # Seeds depend on the cell and example, not on the trained model.
    for index in range(TRAIN_SIZE // (2 * cap)):
        for length in (256, 512):
            for depth in range(1, cap + 1):
                rng = random.Random(f"vt-depth-train-v1:{depth}:{length}:{index}")
                row = variable_tracking(rng, depth, length, 4)
                row.update(task="vt", split="train",
                           id=hashlib.sha256(("vt\0" + row["prompt"]).encode()).hexdigest())
                yield row


def validation_rows():
    for i in range(256):
        yield example("vt", "validation", i, hops=i % 8 + 1, length=(256, 512)[i // 8 % 2])


def test_rows():
    index = 0
    for depth in DEPTHS:
        for length in (512, 1024):
            for _ in range(64):
                yield example("vt", "test", index, hops=depth, length=length)
                index += 1


def write_split(name, samples):
    path = DATA / f"{name}.jsonl"
    temp = path.with_suffix(".tmp")
    ids, cells, vocab = set(), Counter(), set()
    tok = WordTokenizer()
    with temp.open("w") as out:
        for row in samples:
            assert row["id"] not in ids and vt_solver(row["prompt"]) == row["answer"]
            ids.add(row["id"])
            cell = (row["hops"], row["context_words"])
            assert len(row["prompt"].split()) == cell[1]
            cells[cell] += 1
            vocab.update(tok.encode(row["prompt"]))
            out.write(json.dumps(row, sort_keys=True) + "\n")
    temp.replace(path)
    return ids, vocab, {"n": len(ids), "sha256": digest(path),
                        "depth_x_words": {f"{d}x{n}": count for (d,n), count in sorted(cells.items())}}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    ids, vocabs, files = {}, {}, {}
    streams = {"train_1to4": training_rows(4), "train_1to8": training_rows(8),
               "validation": validation_rows(), "test": test_rows(),
               "tiny": (example("vt","tiny",i,hops=1,length=128,chains=2) for i in range(8))}
    for name, stream in streams.items():
        ids[name], vocabs[name], files[name] = write_split(name, stream)
        print(name, files[name]["n"], files[name]["sha256"], flush=True)
    for cap in (4,8):
        name = f"train_1to{cap}"
        assert set(files[name]["depth_x_words"].values()) == {TRAIN_SIZE//(2*cap)}
        assert len(files[name]["depth_x_words"]) == 2*cap
        assert not ids[name] & (ids["validation"] | ids["test"] | ids["tiny"])
        assert vocabs["test"] <= vocabs[name]
    assert not (ids["validation"] & ids["test"] or ids["tiny"] & (ids["validation"] | ids["test"]))
    assert len(ids["train_1to4"] & ids["train_1to8"]) == TRAIN_SIZE//2
    assert len(files["test"]["depth_x_words"]) == 14 and set(files["test"]["depth_x_words"].values()) == {64}
    atomic(DATA.parent / "manifest.json", {"task":"vt","chains":4,"distractor_depths":[1,2,3,4],
           "common_training_examples":TRAIN_SIZE//2,"files":files})


if __name__ == "__main__":
    main()
