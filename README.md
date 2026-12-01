# NeuralBandit under concept drift

Code for a study of how NeuralBandit (Allesiardo, Féraud, Bouneffouf, *A Neural Networks
Committee for the Contextual Bandit Problem*, arXiv:1409.8191) recovers from repeated concept drift.
We reproduce the algorithm, extend it with ReLU, tanh and leaky ReLU hidden units, study its two
exploration rates, and compare it with simple baselines on three datasets (Forest Cover Type,
MNIST, Statlog Shuttle).

**Setup of the experiments.** Each dataset is a classification problem turned into a contextual
bandit (rows = contexts, classes = actions, reward 1 for the correct class). Concept drift is
injected by rotating all class labels by one (modulo the number of classes) every 5,000 steps.
Runs have 100,000 steps (19 recoverable drifts) and use 5 seeds (123-127).

## Files

| File | Purpose |
|---|---|
| `neuralbandit3_original.py` | Reproduction of NeuralBandit (sigmoid hidden units) |
| `neuralbandit3_improvingactivation.py` | Our extension: configurable activation (`sigmoid`, `relu`, `tanh`, `leaky_relu`), several datasets, any number of classes, and optional forgetting (EXP3 discounting and a network window) |
| `datasets.py` | Loaders and preprocessing for the datasets other than Forest Cover Type (`python datasets.py` prints a summary table) |
| `baselines.py` | Baselines: random, majority-class oracle, context-free sliding window, LinUCB, sliding-window LinUCB |
| `run_experiments.py` | Runs all conditions, baselines and no-drift controls in parallel |
| `stationary_summary.py` | Compares the no-drift control with the runs with drift |
| `NeuralBandit_Metric_Mapping_readable.qmd` | Analysis report (Quarto/R): recovery detection, tables, figures |
| `results/<dataset>/` | One CSV per run: `<condition>_seed<seed>.csv` |
| `results_stationary/<dataset>/` | Runs without drift |
| `analysis/<dataset>/` | Summary tables written by the analysis report |
| `figures/<dataset>/` | Figures written by the analysis report |
| `neuralbandit_paper.tex`, `references.bib` | Paper source |

## Setup

```
pip install -r requirements.txt
```

The analysis report needs [Quarto](https://quarto.org), R, a LaTeX installation for PDF output
(for example TinyTeX), and the R packages `tidyverse`, `knitr` and `scales`.

Forest Cover Type is downloaded through scikit-learn (`fetch_covtype`); MNIST and Shuttle through
OpenML (`fetch_openml`). The first run needs an internet connection; the data are then cached.

## Reproducing the results

1. **Check the datasets** (optional): `python datasets.py`
2. **NeuralBandit experiments** (14 conditions x 3 datasets x 5 seeds, 100,000 steps each):
   `python run_experiments.py` (or name datasets: `python run_experiments.py mnist shuttle`).
   Time one run first; MNIST runs are the slowest. Finished runs are skipped, so the script can be
   restarted.
3. **Baselines:** `python run_experiments.py --baselines`
4. **Forgetting variants** (5 variants x 3 datasets x 5 seeds, built on tanh with gamma_model = 0.01): `python run_experiments.py --forgetting`
5. **No-drift control:** `python run_experiments.py --stationary` and then `python stationary_summary.py`
6. **Analysis report**, once per dataset (the dataset is chosen with an environment variable):

   Mac/Linux:
   ```
   NB_DATASET=covertype quarto render NeuralBandit_Metric_Mapping_readable.qmd --output report_covertype.pdf
   NB_DATASET=mnist     quarto render NeuralBandit_Metric_Mapping_readable.qmd --output report_mnist.pdf
   NB_DATASET=shuttle   quarto render NeuralBandit_Metric_Mapping_readable.qmd --output report_shuttle.pdf
   ```
   PowerShell:
   ```
   $env:NB_DATASET="covertype"; quarto render NeuralBandit_Metric_Mapping_readable.qmd --output report_covertype.pdf
   ```
   This writes `analysis/<dataset>/summary_by_condition.csv`, `summary_per_run.csv`,
   `paired_vs_default.csv`, `recoveries_all_runs.csv`, and the figures in `figures/<dataset>/`.

### Running a single experiment

```
python neuralbandit3_improvingactivation.py --dataset mnist --activation tanh \
    --gamma 0.005 --gamma-model 0.01 --steps 100000 --drift-every 5000 --seed 123 \
    --output results/mnist/tanh_gm_0.01_seed123.csv
```

Useful options: `--dataset {covertype,mnist,shuttle,...}`, `--activation`, `--gamma` (per-step
exploration, default 0.005), `--gamma-model` (exploration over network configurations, default 0.10),
`--models {small,full}` (committee of 4 or 15 configurations; all reported runs use `small`),
`--drift-every 0` (no drift), `--seed`, forgetting: `--exp3-forgetting` (rate lambda in [0,1] by which the EXP3 weights move back toward 1), `--exp3-forget-every` (steps between discounts), `--network-window` (window in steps; 0 = off), `--network-retrain-every`, `--network-blend` (1 = rebuild networks from scratch, 0.5 = soft reset), `--network-retrain-epochs`, `--network-min-samples`, `--reshuffle` (new data order on every pass; not used in
the reported runs).

## Conditions

Each dataset has 14 NeuralBandit conditions: four activations at default exploration; sigmoid with
gamma in {0.01, 0.05, 0.10}; sigmoid with gamma_model in {0.01, 0.05, 0.20, 0.30}; and ReLU, tanh and
leaky ReLU with gamma_model = 0.01. The default is sigmoid with gamma = 0.005 and gamma_model = 0.10.

## Metrics

A drift is *recovered* at the first logged step before the next drift at which the 1,000-step rolling
reward has increased at each of three consecutive logged points (every 500 steps), all after the drift.
Other metrics: mean rolling reward, cumulative regret (number of mistakes), and 95% t-intervals over
seeds; paired differences use the same seed (same data order). See the paper for details.

## Notes

- Results depend on the seed through the data order, the weight initialization and the exploration.
- TODO: add the Python and R versions used, and the license.
