"""Verify the common D32 comparison from the two 28 December snapshots."""
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1]
SEEDS = (11, 22, 33)
LABELS = {
    "ctrl": "Контроль LoRA",
    "1a": "1a · разметка до 8",
    "1b": "1b · цепочки до 8",
    "1c": "1c · перенос только при оценке",
    "2a": "2a · только ответы",
}


def rows(f):
    with (RESULTS / f).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare():
    counts = {}
    hashes = set()
    for path in ("qwen35_dory_20261228/vt_validation.csv", "vt_20261228_partial/vt_2a.csv"):
        for row in rows(path):
            if (row["depth"], row["order"], row["r"]) != ("32", "direct", "96"):
                continue
            key = row.get("arm", "2a"), int(row["seed"])
            assert key not in counts
            hashes.add(row["hash"])
            if "accuracy" in row:
                n = float(row["accuracy"]) * 512
                assert n.is_integer()
            else:
                n = int(row["correct_512"])
            assert 0 <= n <= 512
            counts[key] = int(n)
    expected = {(a, s) for a in LABELS for s in SEEDS} - {("2a", 33)}
    assert counts.keys() == expected
    assert len(hashes) == 1 and all(hashes)
    return counts


def table(counts):
    def score(arm, seed):
        n = counts.get((arm, seed))
        return "—" if n is None else f"{100 * n / 512:.2f}".replace(".", ",")

    return [[label, *(score(a, s) for s in SEEDS)] for a, label in LABELS.items()]


if __name__ == "__main__":
    counts = compare()
    report = (RESULTS.parent / "REPORT_20261228_COMBINED_RU.md").read_text(encoding="utf-8")
    for row in table(counts):
        line = "| " + " | ".join(row) + " |"
        print(line)
        assert line in report
    for s in (11, 22):
        delta = (counts["1a", s] - counts["2a", s]) * 100 / 512
        assert f"{delta:.2f}".replace(".", ",") + " п. п." in report
    print("Verified 14 measurements on one shared set of 512 questions.")
