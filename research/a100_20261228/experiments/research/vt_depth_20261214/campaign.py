"""One allocated A100, paired scratch Variable Tracking runs, resumable from the last checkpoint."""
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
from collections import defaultdict

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
UPSTREAM = HERE.parent / "language_transport_20261105" / "code"
sys.path.insert(0, str(UPSTREAM))

import torch
from common import append, atomic, digest, freeze, read, rows
from engine import load, batch_loss, restore, save_checkpoint, validation, prediction
from plan import spec

ARMS = [(8, "binomial"), (4, "binomial"), (8, "baseline"), (4, "baseline")]
SEED, UPDATES, LR = 11, 8000, .001
BATCH, MICRO = 32, 8
DATA = HERE / "data" / "vt"
STOP = False


def request_stop(signum, frame):
    global STOP
    STOP = True


def set_precision():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def overfit(tiny):
    path = HERE / "tiny.json"
    previous = read(path) if path.exists() else {}
    for method in ("baseline", "binomial"):
        if previous.get(method, {}).get("passed"):
            continue
        model, tokenizer = load(spec("scratch", "vt", method, 901))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=0)
        passed = False
        for step in range(1, 2001):
            if STOP: raise KeyboardInterrupt
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _, _ = batch_loss(model, tokenizer, tiny, "cuda")
            if not torch.isfinite(loss): raise FloatingPointError("tiny loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            if step % 50 == 0:
                metric = validation(model, tokenizer, tiny, n=len(tiny))
                passed = metric["accuracy"] >= 7/8
                previous[method] = {"passed": passed, "step": step, "exact_match": metric["accuracy"], "n": len(tiny)}
                atomic(path, previous)
                print("tiny", method, step, metric["accuracy"], flush=True)
                if passed: break
        if not passed: raise RuntimeError(f"Tiny overfit failed for {method}")
        del model, optimizer
        torch.cuda.empty_cache()


def cell_schedule(step, cap):
    # One permutation of the 16 depth/length slots per block, shared across arms.
    slots = [(d, n) for d in range(8) for n in (256, 512)]
    random.Random(SEED * 10**8 + step // 16).shuffle(slots)
    d, length = slots[step % 16]
    return d % cap + 1, length


def train_arm(cap, method, end, pools, val):
    run = HERE / "runs" / f"depth{cap}_{method}"
    run.mkdir(parents=True, exist_ok=True)
    state = run / "progress.json"
    ck = run / "checkpoint_last.pt"
    if state.exists() and read(state)["step"] >= end and ck.exists(): return
    config = spec("scratch", "vt", method, SEED, lr=LR, steps=UPDATES)
    model, tok = load(config)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    step = 0
    stats = {"examples": 0, "tokens": 0, "seconds": 0.}
    if ck.exists():
        saved = restore(ck, model, optimizer)
        step, stats = saved["step"], saved["stats"]
        del saved
    log = run / "train.jsonl"
    if log.exists():
        # A forced interruption can leave metrics beyond the committed weights.
        # Preserve that attempt and write a consistent step history for a retry.
        raw = log.read_bytes().splitlines(keepends=True)
        kept = []
        for line in raw:
            try: record = json.loads(line)
            except ValueError: break
            if record["step"] > step: break
            kept.append(line)
        if len(kept) != len(raw):
            log.rename(run / f"train.interrupted.{time.time_ns()}.jsonl")
            log.write_bytes(b"".join(kept))
    while step < end and not STOP:
        depth, length = cell_schedule(step, cap)
        rng = random.Random(SEED * 10**8 + step)
        batch = rng.choices(pools[cap][depth, length], k=BATCH)
        warm = min(1., (step + 1) / (UPDATES // 20))
        lr = LR * warm * (.1 + .9 * .5 * (1 + math.cos(math.pi * step / UPDATES)))
        for group in optimizer.param_groups: group["lr"] = lr
        tic = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        batch_loss_sum = 0.
        for start in range(0, BATCH, MICRO):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, tokens, _ = batch_loss(model, tok, batch[start:start+MICRO], "cuda")
            if not torch.isfinite(loss): raise FloatingPointError(f"{run.name}: nonfinite loss")
            (loss * MICRO / BATCH).backward()
            batch_loss_sum += float(loss.detach()) * MICRO / BATCH
            stats["tokens"] += tokens
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        step += 1
        stats["examples"] += BATCH
        stats["seconds"] += time.monotonic() - tic
        rec = {"step":step,"loss":batch_loss_sum,"lr":lr,"grad_norm":float(grad),
               "depth":depth,"words":length,"seconds":stats["seconds"]}
        append(log, rec)
        if step % 500 == 0:
            metric = validation(model, tok, val, n=64)
            atomic(run / f"validation_{step:05d}.json", {"step":step, **metric})
        if step % 100 == 0 or step == end or STOP:
            save_checkpoint(ck, model, optimizer, step, stats)
            atomic(state, {**rec, "target_steps":UPDATES, "complete":step==UPDATES})
            print("checkpoint", run.name, step, "loss", round(batch_loss_sum, 4), flush=True)
    del model, optimizer
    torch.cuda.empty_cache()


def evaluate_all():
    test = rows(DATA / "test.jsonl")
    summary = []
    for cap,method in ARMS:
        run = HERE / "runs" / f"depth{cap}_{method}"
        assert read(run / "progress.json")["step"] == UPDATES
        predictions = run / "predictions.jsonl"
        if not predictions.exists():
            model,tok = load(spec("scratch","vt",method,SEED))
            restore(run / "checkpoint_last.pt",model)
            model.eval()
            temp = predictions.with_suffix(".tmp")
            with temp.open("w") as out:
                for row in test:
                    if STOP: raise KeyboardInterrupt
                    pred = prediction(model,tok,row)
                    out.write(json.dumps({k:pred[k] for k in ("id","hops","context_words","answer","prediction","correct")})+"\n")
            temp.replace(predictions)
            del model
            torch.cuda.empty_cache()
        recs = rows(predictions)
        assert [x["id"] for x in recs] == [x["id"] for x in test]
        cells = defaultdict(list)
        for rec in recs: cells[rec["hops"],rec["context_words"]].append(rec["correct"])
        assert len(cells)==14 and all(len(items)==64 for items in cells.values())
        for (h,n), corr in sorted(cells.items()):
            summary.append(dict(train_max_depth=cap, method=method, seed=SEED, test_depth=h,
                                context_words=n, correct=sum(corr), n=len(corr), exact_match=sum(corr)/len(corr)))
    tmp = HERE / "metrics.tmp"
    with tmp.open("w", newline="") as out:
        writer=csv.DictWriter(out, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    tmp.replace(HERE / "metrics.csv")


def main():
    job_lock = (HERE / "worker.lock").open("a")
    fcntl.flock(job_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for sig in (signal.SIGTERM,signal.SIGINT): signal.signal(sig,request_stop)
    set_precision()
    manifest = read(DATA.parent / "manifest.json")
    for name,file in manifest["files"].items():
        if digest(DATA / f"{name}.jsonl") != file["sha256"]: raise RuntimeError(f"Dataset changed: {name}")
    freeze(HERE / "protocol.json", dict(git=subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip(),
           scripts={p.name:digest(p) for p in (Path(__file__),HERE/"prepare.py")}, data_sha256=digest(DATA.parent/"manifest.json"),
           seed=SEED, steps=UPDATES, lr=LR, batch=BATCH, micro=MICRO, arms=[list(arm) for arm in ARMS],
           metric="unconstrained greedy exact match", r_binomial=8, device=torch.cuda.get_device_name(0),
           torch=str(torch.__version__), test_policy="final weights after all arms finish, shared 14x64 test"))
    overfit(rows(DATA / "tiny.jsonl"))
    pools = {}
    for cap in (4,8):
        pools[cap] = defaultdict(list)
        for row in rows(DATA / f"train_1to{cap}.jsonl"):
            pools[cap][row["hops"],row["context_words"]].append(row)
    val = rows(DATA / "validation.jsonl")
    for end in (16, *range(500,UPDATES+1,500)):
        for cap,method in ARMS:
            if STOP: return
            train_arm(cap,method,end,pools,val)
    if not STOP:
        evaluate_all()
        print("completed", HERE / "metrics.csv",flush=True)


if __name__=="__main__":
    main()
