"""Run the two nonlinear kernels and their quadratic control on Adult/a9a."""

import argparse
import csv
import math
from pathlib import Path

import torch

from bregman_admm import adult
from bregman_admm.geometry import Geometry
from bregman_admm.mirror import Consensus

METHODS = ("quadratic", "logcosh", "pseudohuber")
SEEDS = (0, 1, 2, 3, 4)
FIELDS = ("method", "seed", "round", "test_accuracy", "test_loss", "train_objective",
          "residual", "test_f1", "test_macro_f1", "train_accuracy", "mirror_residual",
          "relative_residual")


def run(method, seed, rounds, train, test):
    torch.manual_seed(seed)
    model = adult.make_model()
    indices = adult.partition(train[1], seed)
    splits = [(train[0][part], train[1][part]) for part in indices]
    weights = torch.tensor([len(labels) / len(train[1]) for _, labels in splits], dtype=torch.float64)
    pass_weights = [float(weight) * math.ceil(len(labels) / adult.BATCH_SIZE)
                    for weight, (_, labels) in zip(weights, splits)]
    batch_mass = sum(pass_weights)
    initial = torch.nn.utils.parameters_to_vector(model.parameters()).detach().double()
    sigma = adult.INITIAL_SIGMA
    state = Consensus(initial, weights, Geometry(method), sigma, adult.RIDGE)
    moment = torch.zeros_like(state.multipliers)

    def record(round_index, residual="", mirror_residual="", relative_residual=""):
        with torch.no_grad():
            torch.nn.utils.vector_to_parameters(state.model_vector.float(), model.parameters())
        test_metrics = adult.evaluate(model, test)
        objective, train_accuracy = "", ""
        if round_index % 25 == 0 or round_index == rounds:
            train_metrics = [adult.evaluate(model, split) for split in splits]
            weighted_loss = sum(weight * metrics.loss
                                for weight, metrics in zip(pass_weights, train_metrics))
            ridge = adult.RIDGE * float(state.model_vector.square().sum()) / 2
            objective = (weighted_loss + ridge) / batch_mass
            train_accuracy = sum(metrics.correct for metrics in train_metrics) / len(train[1])
        return (method, seed, round_index, test_metrics.accuracy, test_metrics.loss,
                objective, residual, test_metrics.f1, test_metrics.macro_f1, train_accuracy,
                mirror_residual, relative_residual)

    yield record(0)
    for epoch in range(rounds):
        gradients = torch.stack([adult.accumulated_gradient(model, *split) for split in splits]).double()
        direction = gradients + state.multipliers
        moment.mul_(adult.MOMENT_DECAY).addcmul_(direction, direction, value=1 - adult.MOMENT_DECAY)
        # Upstream updated_iteration remains 1 throughout the SISA branch.
        metric = adult.MOMENT_WEIGHT * ((moment / (1 - adult.MOMENT_DECAY)).sqrt() + adult.MOMENT_EPS)
        mirror_step = direction / (sigma + metric)
        mirror_residual = float((weights[:, None] * mirror_step.square()).sum().sqrt())
        model_norm = float(state.model_vector.norm())
        residual = state.advance(gradients, metric, sigma)
        if epoch % 10 == 0 and epoch > 0:
            sigma /= adult.PENALTY_DECAY
        # The unshuffled upstream test iterator consumes one CPU base seed.
        torch.empty((), dtype=torch.int64).random_()
        yield record(epoch + 1, residual, mirror_residual, residual / model_norm if model_norm else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/adult"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/benchmark/adult.csv"))
    parser.add_argument("--method", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seed", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.rounds < 1 or args.threads < 1:
        parser.error("rounds and threads must be positive")
    torch.set_num_threads(args.threads)
    train, test = adult.load_adult(args.data, args.download)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        for method in args.method:
            for seed in args.seed:
                for row in run(method, seed, args.rounds, train, test):
                    writer.writerow(row)
                    if row[2] % 50 == 0 or row[2] == args.rounds:
                        file.flush()
                        print(f"{method:11s} seed {seed} round {row[2]:3d} accuracy {100 * row[3]:.2f}%", flush=True)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
