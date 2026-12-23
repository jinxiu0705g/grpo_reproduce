"""Run records. No train-time dependencies needed to check results."""
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, stdev

CONDITIONS = {
    "base": (0.20, "sequence"), "high": (0.28, "sequence"),
    "token": (0.20, "token"), "high_token": (0.28, "token"),
}


def digest(file):
    with open(file, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_text(path, text):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(text, encoding="utf8")
    os.replace(pending, path)


def write_json(path, obj):
    atomic_text(path, json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def append(path, record):
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")
        f.flush()


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def trim_logs(folder, step):
    # Keep the prefix covered by the last committed checkpoint, including its eval.
    for name in ["eval", "train"]:
        path = folder / (name + ".jsonl")
        rows = []
        with path.open(encoding="utf8") as lines:
            for line in lines:
                if not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row["step"] <= step:
                    rows.append(line)
        if name == "train" and [json.loads(r)["step"] for r in rows] != list(range(1, step + 1)):
            raise ValueError("missing training records before checkpoint")
        atomic_text(path, "".join(rows))


def validate(folder, cond, seed):
    cfg = read_json(folder / "config.json")
    tr, ev = (records(folder / (key + ".jsonl")) for key in ["train", "eval"])
    end = cfg["steps"]
    if (cfg["high"], cfg["reduction"]) != CONDITIONS[cond] or cfg["seed"] != seed:
        raise ValueError(f"mismatched condition in {folder.name}")
    if [r["step"] for r in tr] != list(range(1, end + 1)):
        raise ValueError("incomplete or duplicated training steps")
    expected = [(0, "test"), (0, "dev")]
    expected += [(s, "dev") for s in range(1, end + 1) if s % cfg["eval_every"] == 0 or s == end]
    expected += [(end, "test")]
    if [(r["step"], r["split"]) for r in ev] != expected:
        raise ValueError("incomplete or duplicated evaluations")
    for r in ev:
        n = cfg["test_n"] if r["split"] == "test" else cfg["dev_size"]
        if n <= 0 or r["n"] != n or len(r["hits"]) != n or any(x not in "01" for x in r["hits"]):
            raise ValueError("evaluation denominator mismatch")
        if abs(r["acc"] - r["hits"].count("1") / n) > 1e-9:
            raise ValueError("inconsistent accuracy")
    return cfg, tr, ev


def verify_completed(folder, cond, seed):
    completion = read_json(folder / "complete.json")
    for file in ("train.jsonl", "eval.jsonl", "config.json"):
        if completion[file] != digest(folder / file):
            raise ValueError("modified run " + folder.name)
    return validate(folder, cond, seed)


def paired_effects(finals, seeds):
    """Percentage points. The interaction is a difference of differences."""
    rows = {}
    for s in seeds:
        a, b, c, d = (finals[(key, s)] for key in CONDITIONS)
        for name, value in {"clip | sequence": b-a, "clip | token": d-c,
                            "token | 1.20": c-a, "token | 1.28": d-b,
                            "interaction": (d-c)-(b-a)}.items():
            rows.setdefault(name, []).append(100 * value)
    return {name: {"paired_pp": nums, "mean_pp": mean(nums),
                   "sample_sd_pp": stdev(nums) if len(nums) > 1 else None}
            for name, nums in rows.items()}
