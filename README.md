
# CC-IFPS: Class-Conditioned Irredundant Feature Patch Selection (Proposed Method)

This repository contains the implementation of the **Class-Conditioned Irredundant Feature Patch Selection (CC-IFPS)** algorithm, a hybrid anomaly detection method combining Greedy Coreset Sampling and D2-Sampling for optimal memory efficiency and high performance.

## Structure

- `src/`: Core source code for PatchCore and the proposed CC-IFPS sampler.
- `bin/`: Executable scripts (e.g., `run_patchcore.py`).
- `docs/`: Documentation and experimental logs.
- `utils/`: Helper scripts for validation (memory efficiency, variance checks).
- `results/`: Directory for experiment outputs.
- `run_experiment.sh`: Main script to reproduce the "Golden Configuration" results.
- `analyze_results.py`: Script to analyze and summarize experiment results.

## Installation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   (Recommended: Use a virtual environment like Conda)

2. Install the package:
   ```bash
   pip install -e .
   ```

## Usage

### verify "Golden Configuration" (Reproduction)
To run the verified optimal configuration for all MVTec AD classes:

```bash
./run_experiment.sh
```
This script will:
- Execute the experiment for all 15 classes using the best sampler (Greedy or D2) and hyperparameters confirmed in our extensive testing.
- Run seeds 0, 1 and 2 for each class (see `SEEDS` in `run_experiment.sh`).
- Automatically analyze and display the results upon completion.


## Dataset
Please place the MVTec AD dataset in a `data/` directory or update the path in `run_experiment.sh`.

## Reported Results

| Method | Pixel AP | F1 | Mean stored features |
|---|---|---|---|
| Proposed | 0.6160 | 0.6317 | 13,482 |
| PatchCore | 0.5714 | 0.5953 | 18,967 |

Pixel AP and stored-feature counts come from separate experiment aggregations
(thesis Table 4.1; defense response Table 5). They were not achieved in a single run.

These are the figures reported in the thesis and the defense response. They were not regenerated from the logs in this repository: the Golden Configuration runs in `results/project/` (seeds 0, 1 and 2, all 15 classes) give a mean Pixel AP of about 0.607 with roughly 50k-55k stored features per class on average. Raw logs of the full per-class configuration search are not included.

## Known Limitations

Per-class settings were selected on the MVTec AD test split; a held-out validation split
is needed before applying them to new products.

## Reproducing

```bash
./run_experiment.sh
```

- Runs the fixed per-class configuration for all 15 MVTec AD classes with seeds 0, 1 and 2, then runs `analyze_results.py`.
- Reads MVTec AD from `data/` (`DATASET_PATH`) and writes to `results/` (`RESULTS_PATH`). The script uses `GPU_ID=1`; change it to match your machine.

## License
MIT License
