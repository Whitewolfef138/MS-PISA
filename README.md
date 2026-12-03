# Mirror-Coupled PISA

This project accompanies an IEEE conference manuscript on a Bregman extension of PISA. The experiment uses the Adult/a9a one-label benchmark from Zhou et al. and compares quadratic SISA, log-cosh, and pseudo-Huber geometry over five paired seeds. The paper proves a stationarity result for client-specific kernels under a nonsummable inverse-penalty schedule.

## Reproduce

Run these commands from the project root. The experiment uses CPU PyTorch. The reference run used Python 3.9.6, PyTorch 2.8.0, NumPy 2.0.2, and one PyTorch thread per run on Apple Silicon. Small numerical differences across platforms and library builds are possible.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python -m scripts.benchmark_adult --download
    python -m scripts.report_adult
    python -m scripts.profile_adult

The benchmark reads two files under data/adult. The download option fetches missing files from the pinned PISA commit and verifies SHA-256 checksums. To use a local copy of the exact files, supply --data PATH. The default command runs 500 rounds for each kernel and seed. For a quick CLI check, use --rounds 3 --seed 0 --output /tmp/adult-smoke.csv. The report generator expects the complete run. Use --output on the benchmark command to preserve the supplied results/benchmark/adult.csv and --input on the report command to read a different full-run CSV.

The implementation preserves the public launcher's client sizes, data weighting, model, 500-round schedule, ridge, and moment parameters. Each round accumulates the source's sum of mini-batch means at one broadcast model. The last batch contributes its own mean. Training uses FP32 and optimizer state uses FP64. Fused complete batches preserve the objective algebra and change floating-point summation order. The CSV records test accuracy, cross-entropy, positive-class F1 (income above $50,000), macro-F1, and consensus diagnostics by round. Training accuracy and objective values are evaluated every 25 rounds and at the final round.

Published one-label baselines come from Table 2 of Zhou et al. Their loss and per-seed trajectories are unavailable. Additional published Adult results use centralized a9a or a separate IID client protocol. The locally run quadratic SISA control is the paired reference for the kernel comparison. The asymptotic theorem and the finite-budget Adult launcher use different penalty schedules.

- [Source paper](https://doi.org/10.1038/s42256-026-01182-3)
- [Pinned Adult protocol and implementation](https://github.com/Tracy-Wang7/PISA/tree/2752354f18bf7fb8808449795d651037bc6eeb1a/Data%20Heterogenerity)
- [Adult dataset](https://doi.org/10.24432/C5XW20)

## Build the IEEE manuscript

The source uses IEEEtran, BibTeX, and TikZ. It includes the generated figures and tables so it can compile before a fresh benchmark run.

    mkdir -p output/pdf
    (cd paper && latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=.build main.tex)
    cp paper/.build/main.pdf output/pdf/bregman-consensus-ieee.pdf

The consensus updates are in [mirror.py](bregman_admm/mirror.py). The [kernels](bregman_admm/geometry.py) and [Adult data and model protocol](bregman_admm/adult.py) are separate modules. The [runner](scripts/benchmark_adult.py) executes the experiment and the [report script](scripts/report_adult.py) regenerates the numerical tables and 600-dpi performance plots. The [data profile script](scripts/profile_adult.py) generates the 600-dpi dataset figure, appendix table, and [per-feature CSV](results/benchmark/adult-features.csv). The existing MNIST tuning code remains available through its original entry point.
