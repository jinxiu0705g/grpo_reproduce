"""Two controlled probes and a tiny CPU training loop. No model downloads."""
import argparse
from dataclasses import replace
import math

import torch

from objective import Config, objective


def probes():
    # The good completion's ratio is 1.24, between the two clipping boundaries.
    old = torch.full((1, 2, 1), -1., dtype=torch.float64)
    new = old.clone()
    new[0, 1] += math.log(1.24)
    new.requires_grad_()
    rewards = torch.tensor([[0., 1.]])
    for high in (0.2, 0.28):
        loss = objective(new, old, old, rewards, torch.ones_like(new, dtype=torch.bool),
                         Config(high=high, beta=0))
        grad = torch.autograd.grad(loss, new)[0][0, 1, 0]
        print(f"upper={1 + high:.2f}   dL/dlogp(good)={grad.item():+.4f}")

    # Identical ratios, but the positive completion is three times longer.
    x = torch.full((1, 2, 3), -1.)
    mask = torch.tensor([[[True, False, False], [True, True, True]]])
    for reduction in ("sequence", "token"):
        loss = objective(x, x, x, rewards, mask, Config(reduction=reduction))
        print(f"{reduction:8s}     loss={loss.item():+.4f}")


def train(config, seed, rounds=24, group=12):
    """Each of four prompts has a different two-bit target, with independent logits."""
    rng = torch.Generator().manual_seed(seed)
    targets = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    logits = torch.nn.Parameter(torch.zeros(4, 2, 2))
    opt = torch.optim.Adam([logits], lr=0.08)
    mask = torch.ones(4, group, 2, dtype=torch.bool)
    ref = torch.full(mask.shape, -math.log(2))

    def selected(logp, samples):
        return logp.gather(2, samples.transpose(1, 2)).transpose(1, 2)

    def exact():
        p = logits.softmax(-1).gather(2, targets.unsqueeze(-1)).squeeze(-1)
        return p.prod(-1).mean().item()

    curve = [exact()]
    for _ in range(rounds):
        with torch.no_grad():
            snapshot = logits.log_softmax(-1)
            samples = torch.multinomial(snapshot.exp().view(-1, 2), group, replacement=True,
                                        generator=rng).view(4, 2, group).transpose(1, 2)
            rewards = (samples == targets[:, None, :]).all(-1).float()
            old = selected(snapshot, samples)
        # Reuse a snapshot so that importance ratios can move away from 1.
        # Four updates allow the initial binary policy to cross a ratio of 1.20.
        for _ in range(4):
            new = selected(logits.log_softmax(-1), samples)
            loss = objective(new, old, ref, rewards, mask, config)
            opt.zero_grad()
            loss.backward()
            opt.step()
        curve.append(exact())
    return curve


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--sweep", action="store_true", help="compare ten paired seeds, 0 through 9")
    args = parser.parse_args()
    torch.set_num_threads(1)
    probes()
    base = Config()
    print("Exact target probability   r0      r4      r8     r24")
    for name, cfg in [("symmetric", base), ("clip-higher", replace(base, high=0.28))]:
        curve = train(cfg, args.seed)
        print(f"{name:<24}" + "".join(f"{curve[i]:8.4f}" for i in (0, 4, 8, 24)))
    if args.sweep:
        differences = [train(replace(base, high=.28), i)[-1] - train(base, i)[-1]
                       for i in range(10)]
        print("Paired final differences, higher minus symmetric")
        print(" ".join(f"{v:+.6f}" for v in differences))
        print(f"mean={sum(differences) / len(differences):+.6f}")
