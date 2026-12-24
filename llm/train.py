"""Single-process Qwen GRPO ablation. Launch via llm/run_all.sh."""
import importlib.metadata
import platform
import re
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_USE_V1", "0")  # V0 keeps the model in-process for weight sync
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from objective import Config, objective  # noqa: E402
from llm.records import CONDITIONS, append, digest, read_json, trim_logs, validate, write_json
from llm.reward import gold_answer, reward  # noqa: E402
from llm.updates import clipped_update

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    p.add_argument("--data", default="data/raw", help="dir with train.jsonl / test.jsonl from openai/grade-school-math")
    p.add_argument("--out", default="runs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--prompts", type=int, default=32, help="questions per rollout step")
    p.add_argument("--group", type=int, default=8, help="samples per question")
    p.add_argument("--max-new", type=int, default=512)
    p.add_argument("--minibatch", type=int, default=8, help="questions per optimizer step")
    p.add_argument("--micro", type=int, default=2, help="questions per forward pass")
    p.add_argument("--epochs", type=int, default=2, help="passes over each rollout batch")
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--low", type=float, default=0.2)
    p.add_argument("--high", type=float, default=0.2)
    p.add_argument("--beta", type=float, default=0.04)
    p.add_argument("--reduction", choices=["sequence", "token"], default="sequence")
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-limit", type=int, default=0, help="0 = full test split")
    p.add_argument("--vllm-mem", type=float, default=0.18)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dev-size", type=int, default=256)
    p.add_argument("--checkpoint-every", type=int, default=25)
    p.add_argument("--save", action="store_true")
    return p.parse_args()


def chat(tok, question):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def pack(prompts, completions, pad_id, device):
    """Left-pad prompts, right-pad completions so every completion starts at column P."""
    P = max(map(len, prompts))
    T = max(map(len, completions))
    n = len(prompts)
    ids = torch.full((n, P + T), pad_id, dtype=torch.long)
    attn = torch.zeros((n, P + T), dtype=torch.long)
    mask = torch.zeros((n, T), dtype=torch.bool)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        ids[i, P - len(p):P] = torch.tensor(p)
        ids[i, P:P + len(c)] = torch.tensor(c)
        attn[i, P - len(p):P + len(c)] = 1
        mask[i, :len(c)] = True
    pos = (attn.cumsum(-1) - 1).clamp_min(0)
    return ids.to(device), attn.to(device), pos.to(device), mask.to(device), P


def token_logprobs(model, ids, attn, pos, P, entropy=False):
    """Log-prob of each completion token; optionally the full-vocabulary entropy."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, attention_mask=attn, position_ids=pos).logits
    logits = logits[:, P - 1:-1].float()
    lse = torch.logsumexp(logits, -1)
    lp = logits.gather(-1, ids[:, P:, None]).squeeze(-1) - lse
    if not entropy:
        return lp
    ent = lse - (logits.softmax(-1) * logits).sum(-1)
    return lp, ent


def sync_weights(llm, model):
    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    runner.model.load_weights((k, v.detach().to(torch.bfloat16)) for k, v in model.state_dict().items())


def evaluate(llm, tok, rows, split, step):
    params = SamplingParams(temperature=0, max_tokens=1024)
    outs = llm.generate([chat(tok, r["question"]) for r in rows], params, use_tqdm=False)
    hits = "".join(str(int(reward(o.outputs[0].text, r["gold"]))) for o, r in zip(outs, rows, strict=True))
    lens = [len(o.outputs[0].token_ids) for o in outs]
    return {"split": split, "step": step, "acc": hits.count("1") / len(hits), "n": len(hits),
            "len": sum(lens) / len(lens), "hits": hits}


def main():
    a = parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU via CUDA_VISIBLE_DEVICES")
    if (min(a.prompts, a.minibatch, a.micro, a.steps, a.dev_size, a.max_new, a.epochs,
            a.checkpoint_every, a.eval_every) < 1 or a.group < 2 or a.seed < 0 or a.eval_limit < 0
            or a.prompts % a.minibatch or a.minibatch % a.micro
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", a.run)):
        raise ValueError("Invalid batch geometry, schedule or run identifier")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out) / a.run
    cfg = Config(low=a.low, high=a.high, beta=a.beta, reduction=a.reduction)

    def read(split):
        rows = [json.loads(x) for x in open(f"{a.data}/{split}.jsonl", encoding="utf-8") if x.strip()]
        return [{"question": r["question"], "gold": gold_answer(r["answer"])} for r in rows]

    train, test = read("train"), read("test")
    if len(train) <= a.dev_size or a.eval_limit > len(test):
        raise ValueError("Invalid evaluation split size")
    # Keep the same dev examples across seeds. Never train on these rows.
    random.Random(42).shuffle(train)
    dev_rows, train = train[:a.dev_size], train[a.dev_size:]
    test = test[:a.eval_limit or len(test)]
    order = list(range(len(train)))
    random.Random(a.seed).shuffle(order)
    files = [Path(a.data) / (s + ".jsonl") for s in ("train", "test")]
    files += [Path(a.model) / f for f in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")]
    files += [ROOT / f for f in ("objective.py", "llm/train.py", "llm/reward.py", "llm/records.py", "llm/updates.py")]
    meta = {k: v for k, v in vars(a).items() if k != "resume"}
    meta.update(test_n=len(test), train_n=len(train), dev_seed=42, python=platform.python_version(),
                device=torch.cuda.get_device_name(), hashes={str(p.relative_to(ROOT) if p.is_absolute() and p.is_relative_to(ROOT) else p): digest(p) for p in files},
                versions={k: importlib.metadata.version(k) for k in ("torch", "transformers", "vllm", "numpy")})
    ckpt = out / "latest.pt"
    if a.resume:
        if (out / "complete.json").exists() or not ckpt.is_file() or read_json(out / "config.json") != meta:
            raise RuntimeError("Resume requires matching code, config, data and an unfinished checkpoint")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "config.json", meta)
        for key in ("train", "eval"):
            (out / (key + ".jsonl")).touch(exist_ok=False)

    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.vllm_mem,
              max_model_len=2048, seed=a.seed, enable_prefix_caching=False, generation_config="vllm")
    dev = torch.device("cuda")
    policy = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(dev)
    ref = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).to(dev).eval()
    ref.requires_grad_(False)
    if a.grad_ckpt:
        policy.gradient_checkpointing_enable()
        policy.config.use_cache = False
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)

    def do_eval(step, split):
        policy.eval()
        r = evaluate(llm, tok, test if split == "test" else dev_rows, split, step)
        append(out / "eval.jsonl", r)
        print(f"[{a.run}] {split} step {step}: acc={r['acc']:.4f} n={r['n']} len={r['len']:.0f}", flush=True)

    start = 0
    if a.resume:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        start = state["step"]
        policy.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        del state
        sync_weights(llm, policy)
        trim_logs(out, start)
    else:
        do_eval(0, "test")
        do_eval(0, "dev")
    cursor = start * a.prompts
    for step in range(start + 1, a.steps + 1):
        t0 = time.time()
        batch = []
        for _ in range(a.prompts):
            batch.append(train[order[cursor % len(order)]])
            cursor += 1
        params = [SamplingParams(n=a.group, temperature=1.0, top_p=1.0, top_k=-1,
                                 repetition_penalty=1.0, max_tokens=a.max_new,
                                 seed=a.seed * 10000019 + step * a.prompts + i)
                  for i in range(a.prompts)]
        outs = llm.generate([chat(tok, r["question"]) for r in batch], params, use_tqdm=False)
        t_gen = time.time() - t0

        prompts, comps, rewards, truncated = [], [], [], 0
        for o, r in zip(outs, batch, strict=True):
            if len(o.outputs) != a.group:
                raise RuntimeError("incomplete rollout group")
            row = []
            for c in o.outputs:
                prompts.append(list(o.prompt_token_ids))
                comps.append(list(c.token_ids) or [tok.eos_token_id])
                row.append(reward(c.text, r["gold"]))
                truncated += c.finish_reason == "length"
            rewards.append(row)
        R = torch.tensor(rewards, dtype=torch.float32, device=dev)  # [prompts, group]

        # Frozen log-probs of the sampling policy and of the reference, one micro-batch at a time.
        policy.eval()
        G = a.group
        old, refl, ents, ntok = {}, {}, [], 0
        with torch.no_grad():
            for q in range(0, a.prompts, a.micro):
                sl = slice(q * G, (q + a.micro) * G)
                ids, attn, pos, mask, P = pack(prompts[sl], comps[sl], tok.pad_token_id, dev)
                lp, ent = token_logprobs(policy, ids, attn, pos, P, entropy=True)
                old[q] = lp
                refl[q] = token_logprobs(ref, ids, attn, pos, P)
                ents.append((ent * mask).sum().item())
                ntok += mask.sum().item()

        policy.train()
        stats = {"clip_low": 0.0, "clip_high": 0.0, "kl": 0.0, "tok": 0, "loss": 0.0, "gnorm": []}
        stats.update(band=0, pos=0, long_mass=0., mass=0., long_count=0, length_count=0, max_kl=0.)
        mbs = list(range(0, a.prompts, a.minibatch))
        for epoch in range(a.epochs):
            random.Random(a.seed * 7919 + step * 31 + epoch).shuffle(mbs)
            for m in mbs:
                micros = list(range(m, m + a.minibatch, a.micro))
                mb_tok = sum(sum(len(c) for c in comps[q * G:(q + a.micro) * G]) for q in micros)
                opt.zero_grad(set_to_none=True)
                for q in micros:
                    sl = slice(q * G, (q + a.micro) * G)
                    ids, attn, pos, mask, P = pack(prompts[sl], comps[sl], tok.pad_token_id, dev)
                    new = token_logprobs(policy, ids, attn, pos, P)
                    shape = (a.micro, G, -1)
                    loss = objective(new.view(shape), old[q].view(shape), refl[q].view(shape),
                                     R[q:q + a.micro], mask.view(shape), cfg)
                    # objective() normalises within its input; rescale so the micro-batches sum
                    # to exactly the minibatch objective for either reduction.
                    w = mask.sum().item() / mb_tok if a.reduction == "token" else a.micro / a.minibatch
                    (loss * w).backward()
                    stats["loss"] += loss.item() * w / (len(mbs) * a.epochs)
                    with torch.no_grad():
                        adv = R[q:q + a.micro]
                        adv = ((adv - adv.mean(1, keepdim=True))
                               / adv.std(1, unbiased=False, keepdim=True).clamp_min(1e-8))
                        adv = adv.reshape(-1, 1).expand_as(new)
                        ratio = (new - old[q]).exp()
                        positive = (adv > 0) & mask
                        stats["pos"] += positive.sum().item()
                        stats["band"] += (positive & (ratio > 1.20) & (ratio <= 1.28)).sum().item()
                        # Absolute derivative w.r.t. sampled log p, policy term only, before grad norm clipping.
                        active = ((adv > 0) & (ratio <= 1 + a.high)) | ((adv < 0) & (ratio >= 1 - a.low))
                        scale = (w / mask.sum() if a.reduction == "token"
                                 else w / (mask.sum(1, keepdim=True) * mask.size(0)))
                        mass = (ratio * adv.abs() * scale).masked_fill(~(mask & active), 0).sum(1)
                        long = mask.sum(1) > 256
                        stats["mass"] += mass.sum().item()
                        stats["long_mass"] += (mass * long).sum().item()
                        stats["long_count"] += long.sum().item()
                        stats["length_count"] += len(long)
                        stats["clip_high"] += ((ratio > 1 + a.high) & (adv > 0) & mask).sum().item()
                        stats["clip_low"] += ((ratio < 1 - a.low) & (adv < 0) & mask).sum().item()
                        d = (refl[q] - new).masked_fill(~mask, 0)
                        sampled_kl = torch.expm1(d) - d  # padding has d=0
                        stats["kl"] += sampled_kl.sum().item()
                        stats["max_kl"] = max(stats["max_kl"], sampled_kl.max().item())
                        stats["tok"] += mask.sum().item()
                stats["gnorm"].append(clipped_update(policy, opt))
        sync_weights(llm, policy)

        groups_solved = (R.min(1).values == 1).float().mean().item()
        groups_failed = (R.max(1).values == 0).float().mean().item()
        rec = {
            "step": step, "reward": R.mean().item(), "all_correct": groups_solved,
            "all_wrong": groups_failed, "len": ntok / len(comps), "truncated": truncated / len(comps),
            "entropy": sum(ents) / ntok, "clip_high": stats["clip_high"] / stats["tok"],
            "clip_low": stats["clip_low"] / stats["tok"], "kl": stats["kl"] / stats["tok"],
            "loss": stats["loss"], "gnorm": sum(stats["gnorm"]) / len(stats["gnorm"]),
            "max_token_kl": stats["max_kl"], "max_gnorm": max(stats["gnorm"]),
            "grad_clip_fraction": sum(x > 1.0 for x in stats["gnorm"]) / len(stats["gnorm"]),
            "mixed": 1 - groups_solved - groups_failed,
            "clip_band": stats["band"] / stats["tok"], "pos_tokens": stats["pos"],
            "band_tokens": stats["band"], "token_visits": stats["tok"],
            "long_fraction": stats["long_count"] / stats["length_count"],
            "long_mass": stats["long_mass"], "policy_mass": stats["mass"],
            "t_gen": t_gen, "t_step": time.time() - t0,
            "mem_gb": torch.cuda.max_memory_allocated() / 2**30,
        }
        append(out / "train.jsonl", rec)
        if rec["kl"] > 1.0:
            print(f"[{a.run}] step {step} sampled KL alert mean={rec['kl']:.5g} "
                  f"max_token={rec['max_token_kl']:.5g} max_preclip_norm={rec['max_gnorm']:.5g}", flush=True)
        print(f"[{a.run}] step {step} reward={rec['reward']:.3f} ent={rec['entropy']:.3f} "
              f"clip_hi={rec['clip_high']:.4f} len={rec['len']:.0f} {rec['t_step']:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            do_eval(step, "dev")
        if step % a.checkpoint_every == 0 and step < a.steps:
            tmp = out / "pending.pt"
            torch.save({"model": policy.state_dict(), "optimizer": opt.state_dict(), "step": step,
                        "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, tmp)
            os.replace(tmp, ckpt)
            print(f"[{a.run}] checkpoint {step}", flush=True)

    do_eval(a.steps, "test")
    if a.save:
        policy.save_pretrained(out / "final", safe_serialization=True)
        tok.save_pretrained(out / "final")
    cond = a.run.rsplit("_s", 1)[0]
    if cond in CONDITIONS:
        validate(out, cond, a.seed)
    write_json(out / "complete.json", {f: digest(out / f) for f in ("config.json", "eval.jsonl", "train.jsonl")})
    ckpt.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
