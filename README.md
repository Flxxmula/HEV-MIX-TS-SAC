# HEV-MIX-TS-SAC

Research code and driving-cycle data for **Mix-TS-SAC**, a feasibility-first, two-stage soft actor-critic controller for energy management of a third-generation Toyota Prius P410 power-split hybrid electric vehicle.

**Manuscript:** *Hybrid electric vehicle energy management with feedback on infeasible control requests and two-stage training*  
**Authors:** Yifei Shao, Jing Yang, Qinglai Wang, Xiaoyu Lian  
**Corresponding author:** Jing Yang, jing.yang@hfut.edu.cn

## Contents and scope

This release provides the reconstructed Mix-TS-SAC implementation, the Prius plant, all eight required speed profiles, automated implementation checks, and the final English manuscript with its figure files. The implementation follows the manuscript's mixed-cycle training protocol and uses equal checkpoint-selection weights of 0.25 for the four training cycles.

The original final training source was unavailable when this implementation was reconstructed. Historical trained checkpoints and standalone training programs for the SAC, SAC-Irr, TS-SAC, and DP comparison methods are not included in this release. The provided checks validate the implementation and data; the complete 540,000-step training protocol has not been rerun as part of packaging. This release therefore supports running the reconstructed complete method, rather than certifying exact reproduction of every numerical result in the manuscript.

```text
HEV-MIX-TS-SAC/
├── train_mix_ts_sac.py          # Complete-method training, selection, and frozen testing
├── model_prius3.py             # Prius Gen3 P410 quasi-static plant
├── test_recovered_training.py  # Short implementation and resume checks
├── requirements.txt
├── verify_package.py          # File-integrity check using standard-library Python
├── CITATION.cff
├── data/                      # Eight speed profiles and dataset metadata
├── docs/                      # Training protocol and package verification
└── paper/                     # Final English manuscript and 12 figures
```

## Installation

Python 3.10 is the tested Python version. You can first verify the downloaded files without installing dependencies:

```bash
python verify_package.py
```

Create an environment and install the dependencies:

```bash
python -m venv .venv
```

On Windows PowerShell, environment activation is optional; use the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_mix_ts_sac.py --check-data
.\.venv\Scripts\python.exe test_recovered_training.py
```

On Linux/macOS:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train_mix_ts_sac.py --check-data
.venv/bin/python test_recovered_training.py
```

The packaging checks used Python 3.10.11, PyTorch 1.13.1+cpu, NumPy 1.23.4, pandas 2.2.2, OpenPyXL 3.1.5, and Matplotlib 3.7.1. GPU execution requires a compatible PyTorch installation. Dependencies in `requirements.txt` are compatibility ranges, rather than an exact environment lock.

## Run training

In the commands below, `python` means the interpreter in your chosen environment.

```bash
python train_mix_ts_sac.py --check-data
python train_mix_ts_sac.py --device auto
```

This starts five independent seeds, `[0, 1, 2, 3, 4]`, each with a total budget of 540,000 environment interactions. Stage I, critic calibration, and mixed training all count toward that budget. Deterministic evaluations do not add transitions to replay.

Data and output paths are resolved relative to the script's directory, so the repository can be moved and the script can be launched from another working directory. No author-specific drive paths are required. By default, all output is placed under `results/`, which is excluded by `.gitignore`.

Useful options:

```bash
python train_mix_ts_sac.py --device cpu --no-plots
python train_mix_ts_sac.py --data-dir ./data --output-root ./results
python train_mix_ts_sac.py --check-data --report ./results/data_check_report.json
python train_mix_ts_sac.py --help
```

If HIGHWAY is stored separately, pass `--highway-path /path/to/HIGHWAY_372_1407_1s.csv`.

## Training and model selection

The standard SAC implementation uses uniform replay with capacity 100,000 and batch size 256 in both stages. It retains the original normalized policy actions in replay. Actor and critic networks use two 256-unit ReLU hidden layers; the discount factor is 0.99, the target-network coefficient is 0.005, and all three learning rates are 3e-4.

Stage I uses WLTC and the Irr penalty alone. Deterministic checks begin at episode 15 and recur every five episodes. Three consecutive zero-Irr checks trigger Stage II; at episode 45 the lowest-Irr Stage I checkpoint is used if the condition has not been met. The transition clears replay, rebuilds optimizers, and synchronizes target critics. The first two Stage II WLTC episodes update only the critics. Full SAC updates then resume.

After calibration, entire cycles are sampled with the following target **interaction-step shares**:

| Cycle | Control steps per full cycle | Target step share | Whole-cycle sampling probability |
|---|---:|---:|---:|
| WLTC | 1800 | 0.40 | 0.234398970 |
| CITY | 750 | 0.40 | 0.562557527 |
| MOUNTAIN | 1043 | 0.10 | 0.101130907 |
| HIGHWAY | 1035 | 0.10 | 0.101912596 |

The probabilities are computed as `p_i = (w_i / N_i) / sum_j(w_j / N_j)`. The target shares apply to mixed training after calibration and are expectations, not exact finite-run quotas. At the final interaction budget, a truncated cycle retains next-state bootstrapping unless it also ends naturally.

One final checkpoint is selected per seed using WLTC, CITY, MOUNTAIN, and HIGHWAY. Candidates satisfying zero Irr, zero unmet demand, and SOC within `[0.50, 0.70]` throughout every training cycle are preferred. Qualified candidates minimize the equal-weight mean of SOC-corrected fuel consumption, with weights `(0.25, 0.25, 0.25, 0.25)`. Ties favor earlier checkpoints. The fixed fallback order is cumulative Irr, unmet demand, SOC-bound violation integral, joint corrected fuel consumption, and checkpoint order.

NEDC, UDDS, HWFET, and US06 are external test cycles. They do not participate in training or checkpoint selection. The same frozen selected policy is evaluated on every reported cycle. See [the protocol](docs/PROTOCOL.md) for the remaining fixed settings.

## Data

All eight required files are included in [data/](data/). The loader converts speeds to m/s, validates finite values and strictly increasing time, and checks duration and distance against the manuscript. Already processed measured profiles must have exactly 1 s spacing. They are not smoothed or recropped by this release.

The HIGHWAY input is the author-confirmed `HIGHWAY_372_1407_1s.csv`, containing 1036 points, 1035 intervals, and 34.763046574 km. Its time column starts at zero. The full raw highway recording and the longer 315–1407 s alternative are not used.

See [data/README.md](data/README.md) for filenames, original speed units, preprocessing rules, and provenance. [data/dataset_manifest.json](data/dataset_manifest.json) records file hashes and processed trajectory hashes.

## Resume

Each run has a timestamped directory beneath `results/`. Resume the suite directory, not an individual seed folder:

```bash
python train_mix_ts_sac.py --resume --run-dir ./results/ACTUAL_RUN_DIRECTORY
```

Replace `ACTUAL_RUN_DIRECTORY` with the generated folder name. `latest_training.pt` stores network parameters, optimizers, replay, random states, and training progress at completed episode boundaries. Work performed after the last saved boundary is repeated after interruption. Selection candidates are separate snapshots and are not resume checkpoints.

For a run using a custom output root, also pass the same `--output-root`. If a saved run is moved between computers, `--data-dir` and `--highway-path` can point to relocated copies. Resume verifies identical dataset fingerprints, model content, and training protocol before continuing.

## Outputs

Training automatically performs selection and frozen-policy testing. Main suite outputs include:

| File | Contents |
|---|---|
| `Best_model_results.csv` | Eight-cycle results for every seed |
| `Best_external_test_results.csv` | NEDC, UDDS, HWFET, and US06 results |
| `Best_training_cycle_results.csv` | Four training-cycle reports |
| `Best_seed_summary.csv` | Five-seed means and sample standard deviations |
| `Best_joint_selection.csv` | Selected checkpoint and joint selection metrics |
| `suite_parameters.json` | Saved settings, data/model fingerprints, and sampling protocol |
| `*/seed_*/latest_training.pt` | Complete state for resuming training |
| `*/seed_*/best_model/checkpoint.pt` | Selected frozen model |

Short checks use synthetic speed profiles with the real Prius plant, reduced networks, and reduced budgets. They exercise stage switching, critic-only calibration, replay restoration, deterministic resume, candidate ranking, and five-seed report generation. They do not measure the paper's full-training performance.

## Manuscript and citation

The final English manuscript is in [paper/](paper/). Its figures and experimental values are preserved; its existing data/code URL placeholder is retained. Publication venue and DOI have not yet been assigned in this package.

Package-level checks are recorded in [docs/VERIFICATION.md](docs/VERIFICATION.md).

Use [CITATION.cff](CITATION.cff) for citation metadata. The manuscript can be cited as an unpublished manuscript until publication details are available:

```bibtex
@unpublished{shao2026hev,
  title = {Hybrid electric vehicle energy management with feedback on infeasible control requests and two-stage training},
  author = {Shao, Yifei and Yang, Jing and Wang, Qinglai and Lian, Xiaoyu},
  year = {2026},
  note = {Unpublished manuscript}
}
```
