"""Run NeuralBandit experiments for several datasets and seeds, in parallel.

Usage (from the folder containing neuralbandit3_improvingactivation.py and datasets.py):
    python run_experiments.py                    # every dataset listed in DATASETS_TO_RUN
    python run_experiments.py mnist shuttle      # only these datasets
    python run_experiments.py --stationary       # control runs WITHOUT concept drift
    python run_experiments.py --stationary mnist # control runs for one dataset
    python run_experiments.py --baselines        # random, majority-class, windowed and LinUCB baselines
    python run_experiments.py --baselines mnist  # baselines for one dataset

Each run writes results/<dataset>/<condition>_seed<seed>.csv (control runs without drift
are written to results_stationary/<dataset>/ instead). Finished runs are skipped,
so you can stop and restart the script safely.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT = "neuralbandit3_improvingactivation.py"
STEPS = 100_000
DRIFT_EVERY = 5_000
SEEDS = [123, 124, 125, 126, 127]   # 123 = the seed of your earlier single runs
MODELS = "small"                    # must match the grid used in your earlier runs
WORKERS = max(1, (os.cpu_count() or 2) // 2)
OUT = Path("results")

# (condition name, activation, gamma, gamma_model)
FULL_CONDITIONS = [
    ("sigmoid_default", "sigmoid",    0.005, 0.10),
    ("relu",            "relu",       0.005, 0.10),
    ("tanh",            "tanh",       0.005, 0.10),
    ("leaky_relu",      "leaky_relu", 0.005, 0.10),
    ("gamma_0.01",      "sigmoid",    0.01,  0.10),
    ("gamma_0.05",      "sigmoid",    0.05,  0.10),
    ("gamma_0.10",      "sigmoid",    0.10,  0.10),
    ("gm_0.01",         "sigmoid",    0.005, 0.01),
    ("gm_0.05",         "sigmoid",    0.005, 0.05),
    ("gm_0.20",         "sigmoid",    0.005, 0.20),
    ("gm_0.30",         "sigmoid",    0.005, 0.30),
    ("relu_gm_0.01",    "relu",       0.005, 0.01),
    ("tanh_gm_0.01",    "tanh",       0.005, 0.01),
    ("leaky_gm_0.01",   "leaky_relu", 0.005, 0.01),
]

FORGETTING_CONDITIONS = [
    # name, activation, gamma, gamma_model,
    # exp3_forgetting, network_window, network_retrain_every
    ("no_forgetting",       "tanh", 0.005, 0.01, 0.00, 0,    1000),
    ("exp3_forget_001",     "tanh", 0.005, 0.01, 0.01, 0,    1000),
    ("exp3_forget_005",     "tanh", 0.005, 0.01, 0.05, 0,    1000),
    ("exp3_forget_010",     "tanh", 0.005, 0.01, 0.10, 0,    1000),
    ("network_window_2000", "tanh", 0.005, 0.01, 0.00, 0,    1000),
    ("network_window_5000", "tanh", 0.005, 0.01, 0.00, 2000, 1000),
]

NETWORK_CONDITIONS = [
    ("network_no_forgetting", "tanh", 0.005, 0.01, 0.00, 0,    1000),
    ("network_window_2000",   "tanh", 0.005, 0.01, 0.00, 2000, 1000),
    ("network_window_5000",   "tanh", 0.005, 0.01, 0.00, 5000, 1000),
]

# Control runs without drift: a few key conditions are enough to show how well the model
# can learn each dataset when nothing changes.
STATIONARY_CONDITIONS = [c for c in FULL_CONDITIONS
                         if c[0] in ("sigmoid_default", "relu", "tanh", "leaky_relu", "tanh_gm_0.01")]

# Baselines (run by baselines.py, same data, drift and seeds as the NeuralBandit runs):
# (condition name, algorithm). Their CSV files go to results/<dataset>/ like the other conditions.
BASELINES = [
    ("baseline_random",        "random"),           # uniformly random actions
    ("baseline_majority",      "majority_oracle"),  # always plays the action of the current majority class
    ("baseline_windowed",      "windowed_greedy"),  # context-free sliding-window epsilon-greedy
    ("baseline_linucb",        "linucb"),           # LinUCB (stationary)
    ("baseline_linucb_window", "linucb_window"),    # LinUCB with a sliding window
]

# dataset -> conditions to run. "covertype" is the dataset you already ran.
DATASETS_TO_RUN = {
    "covertype": FULL_CONDITIONS,
    "mnist":     FULL_CONDITIONS,
    "shuttle":   FULL_CONDITIONS,
}
# Datasets with fewer rows than STEPS replay their rows; add "--reshuffle" for those
# (letter has 20,000 rows, so a 100,000-step run makes 5 passes).
RESHUFFLE = set()   # --reshuffle was not used for any dataset in the reported runs


def run_one(job):
    dataset, name, activation, gamma, gamma_model, exp3_forgetting, network_window, network_retrain_every, seed = job
    folder = OUT / dataset
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{name}_seed{seed}.csv"
    if output.exists():
        return f"skip  {dataset}/{output.name}"
    tmp = output.with_suffix(".partial")
    cmd = [
        sys.executable, SCRIPT,
        "--dataset", dataset,
        "--steps", str(STEPS),
        "--drift-every", str(DRIFT_EVERY),
        "--models", MODELS,
        "--activation", activation,
        "--gamma", str(gamma),
        "--gamma-model", str(gamma_model),
        "--seed", str(seed),
        "--output", str(tmp),
        "--exp3-forgetting", str(exp3_forgetting),
        "--exp3-forget-every", "1000",
        "--network-window", str(network_window),
        "--network-retrain-every", str(network_retrain_every),
    ]
    if dataset in RESHUFFLE:
        cmd.append("--reshuffle")
    # One CPU thread per run so parallel runs do not fight each other.
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        return f"FAIL  {dataset}/{output.name}\n{result.stderr[-500:]}"
    tmp.rename(output)  # only finished runs get the final name
    return f"done  {dataset}/{output.name}"


def run_baseline(job):
    dataset, name, algo, seed = job
    folder = OUT / dataset
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{name}_seed{seed}.csv"
    if output.exists():
        return f"skip  {dataset}/{output.name}"
    tmp = output.with_suffix(".partial")
    cmd = [
        sys.executable, "baselines.py",
        "--dataset", dataset,
        "--algo", algo,
        "--steps", str(STEPS),
        "--drift-every", str(DRIFT_EVERY),
        "--seed", str(seed),
        "--output", str(tmp),
    ]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        return f"FAIL  {dataset}/{output.name}\n{result.stderr[-500:]}"
    tmp.rename(output)
    return f"done  {dataset}/{output.name}"


if __name__ == "__main__":
    args = sys.argv[1:]
    stationary = "--stationary" in args
    baselines = "--baselines" in args
    wanted = [a for a in args if a not in ("--stationary", "--baselines")] or list(DATASETS_TO_RUN)
    unknown = [d for d in wanted if d not in DATASETS_TO_RUN]
    if unknown:
        sys.exit(f"Unknown dataset(s): {unknown}. Choose from {list(DATASETS_TO_RUN)}")

    if baselines:
        jobs = [(d, n, a, s) for d in wanted for (n, a) in BASELINES for s in SEEDS]
        print(f"{len(jobs)} baseline runs, {WORKERS} in parallel")
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for message in pool.map(run_baseline, jobs):
                print(message, flush=True)
        sys.exit(0)

    if stationary:
        OUT = Path("results_stationary")   # run_one reads these module-level settings
        DRIFT_EVERY = 0                     # 0 = no concept drift
        conditions_for = lambda d: STATIONARY_CONDITIONS
    else:
        conditions_for = lambda d: DATASETS_TO_RUN[d]

    jobs = [
        (d, n, a, g, gm, ef, nw, nr, s)
        for d in wanted
        for (n, a, g, gm, ef, nw, nr) in NETWORK_CONDITIONS
        for s in SEEDS
    ]
    print(f"{len(jobs)} runs, {WORKERS} in parallel" + (" (no drift)" if stationary else ""))
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for message in pool.map(run_one, jobs):
            print(message, flush=True)
