# Mirror-Coupled PISA

This project accompanies an IEEE conference manuscript on the mirror-coordinate multiplier update and exact server recurrence for PISA with client-specific Bregman kernels. On the Adult/a9a one-label benchmark from Zhou et al., we compare log-cosh and pseudo-Huber with the original quadratic SISA rerun and three larger quadratic step scales over five paired seeds.

## Reproduce Table III

Run these commands from the project root. The experiment uses CPU PyTorch. The reference run used Python 3.9.6, PyTorch 2.8.0, NumPy 2.0.2, and one PyTorch thread per run on Apple Silicon. Small numerical differences across platforms and library builds are possible.

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python -m scripts.report_adult --output /tmp/ms-pisa-table-iii

The report uses the archived [matched runs](results/benchmark/adult.csv) and [quadratic sweep](results/benchmark/adult-quadratic-sweep.csv). Each file contains 15 runs with 501 observations per run, including round 0. The Table III rows are in the `CrossingRows` macro in `/tmp/ms-pisa-table-iii/metrics.tex`.

To replay the matched runs and the quadratic sweep from scratch, run:

    python -m scripts.benchmark_adult --download --method quadratic logcosh pseudohuber --seed 0 1 2 3 4 --rounds 500 --threads 1 --output /tmp/ms-pisa-rerun/adult.csv
    python -m scripts.benchmark_adult --download --method quadratic --quadratic-step-scale 1.25 1.5 2 --seed 0 1 2 3 4 --rounds 500 --threads 1 --output /tmp/ms-pisa-rerun/adult-quadratic-sweep.csv
    python -m scripts.report_adult --input /tmp/ms-pisa-rerun/adult.csv --ablation /tmp/ms-pisa-rerun/adult-quadratic-sweep.csv --output /tmp/ms-pisa-rerun/report

The download option fetches missing files under data/adult from the pinned PISA commit and verifies SHA-256 checksums. To use a local copy of the exact inputs, supply --data PATH to both Adult commands. For a quick CLI check, add --rounds 3 --seed 0 --output /tmp/adult-smoke.csv to a single-method run.

The quadratic sweep uses constant curvature equal to the inverse step scale in the consensus penalty and the local preconditioner. The ridge, local work, and training objective stay fixed. The report derives each seed's first round at 80% test accuracy and the first start of 10 consecutive rounds at or above 80%. It marks a streak unconfirmed by round 500 as NR.

The implementation preserves the public launcher's client sizes, data weighting, model, 500-round schedule, ridge, and moment parameters. Each round accumulates the source's sum of mini-batch means at one broadcast model. The last batch contributes its own mean. Training uses FP32 and optimizer state uses FP64. Fused complete batches preserve the objective algebra and change floating-point summation order. The CSV records test accuracy, cross-entropy, positive-class F1 (income above $50,000), macro-F1, and consensus diagnostics by round. Training accuracy and objective values are evaluated every 25 rounds and at the final round.

Published one-label baselines come from Table 2 of Zhou et al. Their loss and per-seed trajectories are unavailable. Additional published Adult results use centralized a9a or a separate IID client protocol. The locally run quadratic SISA control is the paired reference for the kernel comparison. The asymptotic theorem and the finite-budget Adult launcher use different penalty schedules.

- [Source paper](https://doi.org/10.1038/s42256-026-01182-3)
- [Pinned Adult protocol and implementation](https://github.com/Tracy-Wang7/PISA/tree/2752354f18bf7fb8808449795d651037bc6eeb1a/Data%20Heterogenerity)
- [Adult dataset](https://doi.org/10.24432/C5XW20)

## Build from the manuscript source bundle

The manuscript source bundle uses IEEEtran, BibTeX, and TikZ and includes the generated figures and table rows. In that bundle, regenerate the additional figures and build the PDF with:

    python -m scripts.profile_adult
    python -m scripts.benchmark_schedules --figure paper/generated/logistic-schedules.png
    mkdir -p output/pdf
    (cd paper && latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir=.build main.tex)
    cp paper/.build/main.pdf output/pdf/bregman-consensus-ieee.pdf

The consensus updates are in [mirror.py](bregman_admm/mirror.py). The [kernels](bregman_admm/geometry.py) and [Adult data and model protocol](bregman_admm/adult.py) are separate modules. The [runner](scripts/benchmark_adult.py) executes the experiment and the [report script](scripts/report_adult.py) regenerates the numerical tables and 600-dpi performance plots. The [data profile script](scripts/profile_adult.py) also generates per-feature statistics. The existing MNIST tuning code remains available through its original entry point.
