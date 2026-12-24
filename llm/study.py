"""Rebuild the reported GSM8K tables from archived numeric records, without torch."""
import argparse
import csv
import io
import math
from pathlib import Path
from statistics import mean, median, stdev

from llm.plot import summarize
from llm.records import CONDITIONS, read_json

ROOT = Path(__file__).resolve().parent / "results"
SEEDS = (0, 1, 2)


def load():
    cfg, runs, effects = summarize(ROOT / "records", SEEDS)
    if (cfg["steps"], cfg["dev_size"], cfg["test_n"]) != (150, 256, 1319):
        raise ValueError("Unexpected protocol")
    if read_json(ROOT / "effects.json") != {"seeds": list(SEEDS), "effects": effects}:
        raise ValueError("Archived effects do not match endpoints")
    for i in (0, 1):
        if len({ev[i]["hits"] for _, ev in runs.values()}) != 1:
            raise ValueError("Initial predictions changed")
    for seed in SEEDS:
        initial = set()
        for name in CONDITIONS:
            tr, ev = runs[name, seed]
            initial.add(tuple(tr[0][k] for k in ("reward", "len", "entropy", "truncated")))
            for r in tr + ev:
                if not all(math.isfinite(v) for k, v in r.items() if k not in ("hits", "split")):
                    raise ValueError(f"Nonfinite record in {name} seed {seed} step {r['step']}")
            for r in tr:
                if (r["token_visits"] != r["len"] * cfg["group"] * cfg["prompts"] * cfg["epochs"]
                        or not 0 <= r["band_tokens"] <= r["pos_tokens"] <= r["token_visits"]
                        or not 0 <= r["long_mass"] <= r["policy_mass"]):
                    raise ValueError(f"Inconsistent diagnostic counts in {name} seed {seed}")
        if len(initial) != 1:
            raise ValueError(f"First rollout metrics differ for seed {seed}")
    return cfg, runs


def flips(before, after):
    pairs = list(zip(before, after, strict=True))
    return pairs.count(("0", "1")), pairs.count(("1", "0"))


def condition_rows(runs):
    for name in CONDITIONS:
        rows = [runs[name, s] for s in SEEDS]
        scores = [100 * ev[-1]["acc"] for _, ev in rows]
        initial = 100 * rows[0][1][0]["acc"]
        def ratio(num, den):
            return mean(100 * sum(r[num] for r in tr) / sum(r[den] for r in tr) for tr, _ in rows)
        def tail(k):
            return mean(mean(r[k] for r in tr[-10:]) for tr, _ in rows)
        yield dict(condition=name, **{f"seed_{s}_pct": v for s, v in zip(SEEDS, scores)},
                   mean_pct=mean(scores), sample_sd_pp=stdev(scores), gain_pp=mean(scores)-initial,
                   relative_gain_pct=100 * (mean(scores) / initial - 1),
                   band_all_pct=ratio("band_tokens", "token_visits"),
                   band_positive_pct=ratio("band_tokens", "pos_tokens"),
                   long_pct=mean(100 * r["long_fraction"] for tr, _ in rows for r in tr),
                   long_mass_pct=ratio("long_mass", "policy_mass"),
                   final10_reward=tail("reward"), final10_tokens=tail("len"),
                   final10_entropy=tail("entropy"), final10_upper_clip_pct=100 * tail("clip_high"),
                   final10_truncated_pct=100 * tail("truncated"))


def contrast_rows(runs):
    """Work on within-seed differences in counts before dividing by test size."""
    comparisons = {"clip_sequence": ("base", "high"), "clip_token": ("token", "high_token"),
                   "token_1.20": ("base", "token"), "token_1.28": ("high", "high_token")}
    for s in SEEDS:
        final = {n: runs[n, s][1][-1]["hits"] for n in CONDITIONS}
        diffs = {}
        for label, (a, b) in comparisons.items():
            won, lost = flips(final[a], final[b])
            diffs[label] = 100 * (won - lost) / len(final[a])
            yield dict(contrast=label, seed=s, gained=won, lost=lost, delta_pp=diffs[label])
        for label, delta in [
            ("clip_average", (diffs["clip_sequence"] + diffs["clip_token"]) / 2),
            ("token_average", (diffs["token_1.20"] + diffs["token_1.28"]) / 2),
            ("interaction", diffs["clip_token"] - diffs["clip_sequence"]),
        ]:
            yield dict(contrast=label, seed=s, gained="", lost="", delta_pp=delta)


def spike_rows(runs):
    for (name, seed), (tr, _) in runs.items():
        for i, r in enumerate(tr):
            if r["kl"] > 1:
                yield dict(condition=name, seed=seed, step=r["step"], kl=r["kl"],
                           mean_preclip_norm=r["gnorm"], next_kl=tr[i+1]["kl"] if i+1 < len(tr) else "")


def table(rows):
    data = list(rows)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({k: f"{v:.8f}" if isinstance(v, float) else v for k, v in row.items()})
    return out.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="write derived tables elsewhere instead of checking published copies")
    args = p.parse_args()
    cfg, runs = load()
    for name, rows in [("conditions", condition_rows), ("contrasts", contrast_rows), ("spikes", spike_rows)]:
        data = table(rows(runs))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{name}.csv").write_bytes(data.encode())
        elif data != (ROOT / f"{name}.csv").read_text(encoding="utf8"):
            raise ValueError(f"Published {name} table differs")
    print(f"{len(runs)} complete runs, {cfg['steps']} steps each, {cfg['test_n']} test items")
    for r in condition_rows(runs):
        print(f"{r['condition']:12} {r['mean_pct']:.2f}% +/- {r['sample_sd_pp']:.2f} pp")
    contrasts = list(contrast_rows(runs))
    for label in dict.fromkeys(r["contrast"] for r in contrasts):
        xs = [r["delta_pp"] for r in contrasts if r["contrast"] == label]
        print(f"{label:14} {mean(xs):+.2f} +/- {stdev(xs):.2f} pp")
    kl = [r["kl"] for tr, _ in runs.values() for r in tr]
    print(f"Sampled KL median {median(kl):.5f}, max {max(kl):.3f}, {sum(v > 1 for v in kl)} steps above 1")


if __name__ == "__main__":
    main()
