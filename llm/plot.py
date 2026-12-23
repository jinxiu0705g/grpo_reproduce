"""Reject missing or partial pairs. Use held-out dev curves and fixed test endpoints."""
import argparse
from pathlib import Path
from statistics import mean
from llm.records import CONDITIONS, paired_effects, verify_completed, write_json, atomic_text


def summarize(root, seeds):
    runs, common, baselines = {}, None, {}
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("provide distinct seeds")
    for name in CONDITIONS:
        for seed in seeds:
            cfg, train, ev = verify_completed(root / f"{name}_s{seed}", name, seed)
            shared = {k: v for k, v in cfg.items() if k not in {"high", "reduction", "seed", "run", "out"}}
            if common is not None and shared != common:
                raise ValueError("Unpaired configs or data")
            common = shared
            start = ev[0]["hits"]
            if start != baselines.setdefault(seed, start):
                raise ValueError("Initial predictions differ within a seed, inspect before comparison")
            runs[name, seed] = train, ev
    finals = {k: v[1][-1]["acc"] for k, v in runs.items()}
    return common, runs, paired_effects(finals, seeds)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--out", type=Path, default=Path("llm/results"))
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    cfg, runs, effects = summarize(a.runs, seeds)
    a.out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = [f"# GSM8K · {cfg['steps']} rollout steps · {cfg['test_n']} test examples",
             "", "| Condition | Seed | Start | End | Gained | Lost | Reward¹ | Tokens¹ | Entropy¹ | Upper clip¹ | Mixed¹ | Truncated¹ | Band² | Long share² | Long mass² |",
             "| --- |" + " ---: |" * 14]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    colors = dict(zip(CONDITIONS, ["#236398", "#ce6115", "#137561", "#8a4a89"]))
    metrics = ["dev", "reward", "entropy", "len", "clip_high", "truncated"]
    for (name, seed), (tr, ev) in runs.items():
        last = tr[-10:]
        m = lambda k: mean(r[k] for r in last)
        total = lambda k: sum(r[k] for r in tr)
        flips = list(zip(ev[0]["hits"], ev[-1]["hits"], strict=True))
        band = total("band_tokens") / total("token_visits")
        mass = total("policy_mass")
        share = f"{total('long_mass')/mass:.2%}" if mass else "n/a"
        lines.append(f"| {name} | {seed} | {ev[0]['acc']:.2%} | {ev[-1]['acc']:.2%} | "
                     f"{flips.count(('0','1'))} | {flips.count(('1','0'))} | "
                     f"{m('reward'):.3f} | {m('len'):.0f} | {m('entropy'):.3f} | {m('clip_high'):.3%} | "
                     f"{m('mixed'):.2%} | {m('truncated'):.2%} | {band:.3%} | {mean(r['long_fraction'] for r in tr):.2%} | {share} |")
        for ax, key in zip(axes.flat, metrics):
            if key == "dev":
                pts = [(r["step"], r["acc"]) for r in ev if r["split"] == "dev"]
            else:
                pts = [(r["step"], mean(x[key] for x in tr[max(i-9, 0):i+1])) for i, r in enumerate(tr)]
            ax.plot(*zip(*pts), color=colors[name], alpha=0.8 if seed == seeds[0] else 0.42,
                    lw=1.5, marker="." if key == "dev" else None, label=name if seed == seeds[0] else None)
    lines.extend(["", "¹ Mean over the last ten steps or all steps for shorter runs.",
                  "² Whole run. Band counts positive-advantage ratios in (1.20, 1.28] over all token visits. "
                  "Long denotes more than 256 tokens. Mass is absolute policy loss derivative with respect to sampled log probabilities.",
                  "", "## Paired test differences (percentage points)", "", "| Contrast | Per seed | Mean | Sample SD |",
                  "| --- | --- | ---: | ---: |"])
    for name, item in effects.items():
        values = ", ".join(f"{x:+.2f}" for x in item["paired_pp"])
        sd = item["sample_sd_pp"]
        lines.append(f"| {name.replace(' | ', ' within ')} | {values} | {item['mean_pp']:+.2f} | "
                     + ("n/a" if sd is None else f"{sd:.2f}") + " |")
    titles = [f"Dev accuracy (n={cfg['dev_size']})", "Reward", "Entropy per token", "Completion length",
              "Upper clipping fraction", "Truncation fraction"]
    for ax, title in zip(axes.flat, titles):
        ax.set(title=title, xlabel="Rollout step")
        ax.grid(alpha=0.18)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Qwen2.5-0.5B-Instruct on GSM8K  /  Individual seeds, trailing 10 steps except dev")
    fig.savefig(a.out / "curves.svg", metadata={"Date": None})
    fig.savefig(a.out / "curves.png", dpi=150)
    atomic_text(a.out / "summary.md", "\n".join(lines) + "\n")
    write_json(a.out / "effects.json", {"seeds": seeds, "effects": effects})
    print("\n".join(lines))


if __name__ == "__main__":
    main()
