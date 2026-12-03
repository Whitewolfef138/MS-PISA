#!/usr/bin/env python3
"""Validation-only hyperparameter sweep (test split is never inspected)."""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bregman_admm.federated import Config, run


def slug(cfg: Config) -> str:
    bits = [cfg.dataset, f"s{cfg.labels_per_client}", cfg.method]
    if cfg.method in ("bpisa", "sisa", "pisa"):
        bits += [cfg.kernel, f"sig{cfg.sigma0:g}", f"g{cfg.gamma:g}", f"rho{cfg.rho:g}"]
    else:
        bits += [f"lr{cfg.lr:g}", f"ls{cfg.local_steps}"]
    return "_".join(bits)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="mnist")
    ap.add_argument("--labels", type=int, default=1)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=["admm", "baseline"], default="admm")
    ap.add_argument("--out", default="results/raw/tune")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    jobs = []
    if args.mode == "admm":
        for kernel in ("quadratic", "logcosh", "entropic"):
            for s0 in (2, 3, 5, 8, 12, 20):
                for rho in ((0.0, 1.0) if kernel == "quadratic" else (0.0,)):
                    jobs.append(
                        Config(
                            dataset=args.dataset,
                            labels_per_client=args.labels,
                            rounds=args.rounds,
                            seed=args.seed,
                            method="bpisa",
                            sigma0=s0,
                            gamma=0.9999,
                            kernel=kernel,
                            rho=rho,
                        )
                    )
    else:
        for method in ("fedavg", "fedprox", "fednova", "scaffold"):
            for lr in (0.01, 0.02, 0.05):
                for steps in (1, 5):
                    jobs.append(
                        Config(
                            dataset=args.dataset,
                            labels_per_client=args.labels,
                            rounds=args.rounds,
                            seed=args.seed,
                            method=method,
                            lr=lr,
                            local_steps=steps,
                        )
                    )

    for i, cfg in enumerate(jobs):
        path = os.path.join(args.out, slug(cfg) + ".json")
        if os.path.exists(path):
            continue
        hist = run(cfg)
        with open(path, "w") as fh:
            json.dump(hist, fh, indent=1)
        print(
            f"[{i + 1}/{len(jobs)}] {slug(cfg)} "
            f"val={hist['final_val_acc']:.4f} acc={hist['final_acc']:.4f} "
            f"wall={hist['wall'][-1]:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()

