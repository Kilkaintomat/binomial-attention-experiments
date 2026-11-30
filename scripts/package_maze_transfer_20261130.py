"""Build or verify the portable November 30 Maze research release."""
import argparse
import gzip
import hashlib
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path


OBS = "maze-transfer-observations.tar.gz"
FIX = "maze-fix-validation-evidence.tar.gz"
MANIFEST = "ARTIFACT_MANIFEST.json"


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def encoded(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def observations(root):
    folders = ("origin", "training", "data", "stock", "evaluations", "horizon_extension",
               "rank_source", "jobs")
    for folder in folders:
        for path in sorted((root / folder).rglob("*")):
            if not path.is_file() or path.suffix not in (".json", ".jsonl", ".npz", ".pt"):
                continue
            if path.relative_to(root).as_posix() == "horizon_extension/interlude.json":
                continue
            yield path
    for name in ("queue_state.json", "environment/backend_check.json", "environment/upstream_dgl_check.json",
                 "environment/initial_preflight.json", "smoke/test.json", "smoke/cuda_validation.json"):
        yield root / name


def portable_contents(name, source):
    if name.startswith("transfer_runs/rank_source/manifests/"):
        row = json.loads(source)
        row.pop("local_destination", None)
        return encoded(row)
    if name.startswith("transfer_runs/jobs/"):
        row = json.loads(source)
        row.pop("deadline_epoch", None)
        return encoded(row)
    if name == "transfer_runs/queue_state.json":
        row = json.loads(source)
        return encoded({k: row[k] for k in ("status", "completed_jobs", "utc")})
    return source


def build(runs, validation, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for p in observations(runs):
        relative = p.relative_to(runs)
        asset = OBS
        if p.suffix == ".pt":
            if relative.parts[0] == "origin":
                family = "restored"
            else:
                family = "sequence" if relative.parts[1].endswith("-seq") else "graph"
            asset = f"maze-weights-{family}.tar.gz"
        groups[asset].append((f"transfer_runs/{relative.as_posix()}", p))

    expected = {}
    for line in (validation / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        p = validation / name
        assert file_sha(p) == digest
        expected[name] = digest
    for name in [*expected, "SHA256SUMS"]:
        groups[FIX].append((f"transfer_runs/validation_fixes_20261130/{name}", validation / name))

    manifest = {}
    for asset, items in sorted(groups.items()):
        path = out / asset
        with path.open("wb") as output, gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0, compresslevel=3) as gz:
            with tarfile.open(fileobj=gz, mode="w|") as tar:
                for name, p in sorted(items):
                    assert name not in manifest and not p.is_symlink()
                    source = p.read_bytes()
                    content = portable_contents(name, source)
                    h = hashlib.sha256(content).hexdigest()
                    manifest[name] = dict(sha256=h, bytes=len(content), asset=asset)
                    if content != source:
                        manifest[name]["original_sha256"] = hashlib.sha256(source).hexdigest()
                    member = tarfile.TarInfo(name)
                    member.size = len(content)
                    member.mode = 0o644
                    tar.addfile(member, io.BytesIO(content))
    assert sum(n.endswith(".pt") for n in manifest) == 65
    assert sum(n.startswith("transfer_runs/evaluations/") and n.endswith("objects.npz") for n in manifest) == 370
    assert sum(n.startswith("transfer_runs/horizon_extension/evaluations/") and n.endswith("objects.npz") for n in manifest) == 120
    assert sum("/validation_fixes_20261130/predictions/" in n and n.endswith(".npz") for n in manifest) == 120
    (out / MANIFEST).write_bytes(encoded(manifest))
    names = sorted([*groups, MANIFEST])
    (out / "SHA256SUMS").write_text("".join(f"{file_sha(out / name)}  {name}\n" for name in names))


def verify(out):
    sums = {}
    for line in (out / "SHA256SUMS").read_text().splitlines():
        h, name = line.split("  ", 1)
        if Path(name).name != name or file_sha(out / name) != h:
            raise ValueError(f"Asset checksum failed for {name}")
        sums[name] = h
    manifest = json.loads((out / MANIFEST).read_text())
    assets = {v["asset"] for v in manifest.values()}
    assert set(sums) == assets | {MANIFEST}
    verified = set()
    for asset in sorted(assets):
        with tarfile.open(out / asset, "r|gz") as tar:
            for member in tar:
                name = member.name
                assert member.isfile() and name.startswith("transfer_runs/") and ".." not in Path(name).parts
                assert member.uid == member.gid == 0 and not member.uname and not member.gname
                expected = manifest[name]
                assert expected["asset"] == asset and member.size == expected["bytes"] and name not in verified
                h = hashlib.sha256()
                with tar.extractfile(member) as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        h.update(block)
                if h.hexdigest() != expected["sha256"]:
                    raise ValueError(f"File checksum failed for {name}")
                verified.add(name)
    assert verified == set(manifest)
    print(f"Verified {len(verified)} files in {len(assets)} archives")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build")
    make.add_argument("--runs", type=Path, required=True)
    make.add_argument("--validation", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("verify")
    check.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build(args.runs, args.validation, args.out)
    verify(args.out)
