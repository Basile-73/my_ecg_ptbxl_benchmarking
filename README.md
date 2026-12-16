# DR-net-Mamba: ECG denoising with a selective state-space bottleneck

Code for the preprint **"DR-net-MAMBA: Selective State-Space Modeling for Long-Range ECG Time-Series Denoising"** (`pdfs/2026_08_JBHI_mamba.pdf`, not tracked in git).

The paper proposes a 1D UNet with 3 Mamba-1 blocks at the bottleneck (`UNet-Mamba1-3B`). The model is optionally cascaded with a DR-net detail-restoration stage (`DR-net-Mamba1-3B`). It is benchmarked against UNet, IMUNet, DR-net-UNet, DR-net-IMUNet, DRNN, DAE and MECGE. The evaluation covers three datasets: synthetic ECGs, PTB-XL and European ST-T. It measures reconstruction, noise robustness and recording length, plus downstream 44-class PTB-XL classification with Inception1D and ResNet1D-Wang.

> **Status (December 2026):** the repo contains the code and the configs of the 88 trainings behind the paper, recovered from W&B. Trained weights, result files and the original environment are lost, so results have to be **retrained**. A few results have no script here yet (see [Reproducibility status](#reproducibility-status)). Paper and code are still being cross-checked; where they differ, the code and configs show what was run.

---

## Repository layout

```
denoising/                 1. Train denoisers, evaluate reconstruction (main pipeline)
  train_multiple.py        Train every model x data config of an experiment (stage 1 -> Mamba -> stage 2)
  evaluate_multiple.py     Evaluate the same experiment on the "eval" split -> results.csv
  train_evaluate.sh        nohup wrapper: train_multiple then evaluate_multiple
  run_experiment.py        Older curriculum runner (needs a train_configs/ folder)
  evaluate_record_level.py Record-level evaluation across split lengths (Fig. 5)
  evaluate_noise_study.py  Sweep input SNR per noise type (Fig. 4)
  trainer.py, evaluator.py, dataset.py
  experiments/             Configs of the 88 trainings behind the paper; README.md maps them to figures
  noise/configs/           light / default (= medium) / strong noise levels
  models/, losses/, utils/ utils/getters.py maps config "type" strings to models
  visualisation/           Plot/table scripts; maps.py = model names and colours

classification/            2. Train the PTB-XL classifiers (fork of helme/ecg_ptbxl_benchmarking, fastai 1.x)
  reproduce_results.py     Trains Inception1D, ResNet1D-Wang, ... -> classification/output/

downstream/                3. Does denoising help the classifiers?
  evaluate_downstream.py              AUROC / BCE / Brier (Fig. 6, IX, X; Tables 2, XII)
  evaluate_downstream_clf_metrics.py  Sensitivity / specificity / F1 (Tables 2, XIII-XVI)
  evaluate_noise_degradation.py       Classifier AUROC vs. input SNR, no denoising
  format_multi_class_latex_table.py   LaTeX tables from the downstream CSVs
  configs/                            Downstream configs (strong / medium noise)
  denoising_utils/                    Preprocessing, metrics, calibration

tests/                     test_noise.py produces Fig. IV; model forward passes; normalisation
requirements.txt           Unpinned starting-point environment (see below)
```

The repo was slimmed down and its folders renamed on 2026-12-16: `new_code/` → `denoising/`, `mycode/classification/` → `classification/`, `mycode/denoising/` → `downstream/`. Older commits, the W&B project and paths on the training server use the old names. The removed files are the old denoising pipeline, the scratch scripts, the dead submodules (`ECG-processing`, `my_MECG-E`), EDA, the ICBEB helpers and the outdated env files. They are all still in git history: `git checkout pre-cleanup -- <path>` restores any of them.

## External dependency: `ecg_noise_factory`

All noise is added by a separate package, **https://github.com/Basile-73/ecg-noise-factory** (v0.0.3, not on PyPI). It downloads the MIT-BIH NSTDB from PhysioNet on first use. Install it like this:

```bash
git clone https://github.com/Basile-73/ecg-noise-factory.git ecg_noise   # repo root; downstream/ adds ecg_noise/source to sys.path
pip install -e ecg_noise                                                # needed for denoising/
```

Noise configs are YAML files with an `SNR:` section (`bw`, `ma`, `em`, `AWGN` in dB). The paper uses three settings:

| setting | bw | ma | em | AWGN | used for |
|---|---|---|---|---|---|
| medium (`default.yaml` in the package) | 2.5 | 7.5 | 12.5 | 22.5 | denoiser training, reconstruction (Fig. 3), downstream under lower noise (appendix C.7) |
| strong | 0 | 5 | 10 | 20 | downstream (Fig. 6, Table 1/2) |
| light | 5 | 10 | 15 | 25 | noise validation (Fig. IV) |

The code reads noise files from `noise/data/` and configs from `noise/configs/` (`noise_paths.data_path` / `config_path`). Both are relative to `denoising/`; the three YAMLs are already there.

## Environment

The original env files (Python 3.8.6, torch 1.4, fastai 1.0.61, still at tag `pre-cleanup`) came from the helme benchmark. **They cannot run `denoising/`**, which needs `mamba-ssm` (CUDA, torch ≥ 2), Python ≥ 3.9 (`list[str]` hints) and `torch.use_deterministic_algorithms`. The paper's timings used **PyTorch 2.9 + CUDA 12.8 on an RTX A5000**. The exact environment was never recorded. `requirements.txt` holds the unpinned package list. A working starting point, not verified:

```bash
conda create -n ecg python=3.11 && conda activate ecg
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install mamba-ssm causal-conv1d --no-build-isolation   # Linux + NVIDIA GPU only
pip install -r requirements.txt
pip install -e ecg_noise
# downstream (classification) additionally needs fastai==1.0.61, which may need patching on torch 2.x
```

The plot scripts look for CMU Serif fonts in `fonts/cm-unicode-0.7.0/*.ttf` (git-ignored) and silently fall back to the default font.

Run the tests with `pytest -q tests/`. The GitHub workflow triggers on `main`, but the default branch is `master`, so CI never runs.

## Data

Paths are relative to the working directory of each script (see [Working directories](#working-directories)).

| dataset | source | expected path |
|---|---|---|
| PTB-XL 1.0.3 | `wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/` | `data/physionet.org/files/ptb-xl/1.0.3/` (repo root, for `classification/` and `downstream/`); `ptb_xl_params.data_path` in `denoising/` configs |
| European ST-T | `wget -r -N -c -np https://physionet.org/files/edb/1.0.0/` | `denoising/data/european_st_t/physionet.org/files/edb/1.0.0` |
| Synthetic | generated on the fly by `neurokit2.ecg_simulate` (ecgsyn/McSharry), deterministic seeds per split | cached in `denoising/data/` |
| NSTDB noise | downloaded automatically by `ecg_noise_factory` | `noise/data/` |

The datasets cache generated/filtered sample sets and the training **median/IQR scaler stats** under `denoising/data/<sampleset_name>*`. `Evaluator` needs the scaler file that training wrote.

**Splits as implemented:**

- European ST-T: records sorted, split 60/20/20 → 54/18/18.
- PTB-XL: `train` = folds 1–8 (first `n_folds_train`), `test` (used for early stopping) = **fold 10**, `eval` (reported numbers) = **fold 9**.
- Noise: train = NSTDB channel 0 (full), test = first half of channel 1, eval = second half of channel 1.

## How the `denoising/` pipeline works

An *experiment* is a folder `denoising/experiments/<EXP_NAME>/` with two subfolders. `train_multiple.py` takes the Cartesian product of their YAML files:

```
experiments/<EXP_NAME>/model_configs/*.yaml   # one per model
experiments/<EXP_NAME>/data_configs/*.yaml    # one per dataset / split length
```

```bash
cd denoising
mkdir -p model_weights logs outputs
python train_multiple.py    --exp_name <EXP_NAME>   # or: ./train_evaluate.sh <EXP_NAME> <CUDA_DEVICE>
python evaluate_multiple.py --exp_name <EXP_NAME>
```

- **`pairs.csv` (optional):** if `experiments/<EXP>/pairs.csv` exists (columns `model_config,data_config`, file names), `train_multiple.py`, `evaluate_multiple.py` and `evaluate_noise_study.py` run only those combinations instead of the full product. It is used e.g. for lead-specific PTB-XL models, where each model has its own `lead_index` data config.
- Training order: stage-1 models → Mamba models (`is_mamba: true`, `MambaTrainer`) → stage-2 DR-net models (`is_stage_2: true`). Stage 2 loads `model.stage_1_weights_path`.
- Weights: `model_weights/<EXP>_<dataset>_best_<split_length>_<model.name>.pth`.
- Results: `outputs/<EXP>/<dataset>/<split_length>_<model.name>/results.csv` (mean RMSE/SNR/PCC with bootstrap 95% CIs). Plot scripts expect this layout.
- With `training.wandb: true`, runs log to the W&B entity `basile-73-eth-zurich`, project `new_code`. Change the entity in `denoising/utils/wandb_utils.py` to log to your own account.

### Config schema

```yaml
# ---- data config ----
dataset: european_st_t            # synthetic | ptb_xl | european_st_t | mitbih_sinus | mitbih_arrhythmia
split_length: 14400               # samples per training window (40 s @ 360 Hz); 3600 = 10 s for PTB-XL
simulation_params:                # required for ALL datasets (sampling_rate, duration are read everywhere)
  sampling_rate: 360
  duration: 40                    # s; synthetic: +5 s warm-up is discarded automatically
  heart_rate: [60, 80]            # synthetic only: sampled uniformly
  means_ai: [...]; stds_ai: [...] # synthetic only: PQRST amplitudes/widths, paper Table III
  means_bi: [...]; stds_bi: [...]
data_volume:
  n_samples_train: 2048           # synthetic: 1024 / EU ST-T: 2048
  n_samples_test: 256
  n_folds_train: 8                # PTB-XL only
  n_folds_test: 1                 # PTB-XL only
  save_clean_samples: false
noise_paths:
  data_path: noise/data
  config_path: noise/configs/default.yaml
  random_subset: false
european_st_t_params: {data_path: ..., duration: 40, lowcut: 1.0, highcut: 45.0, alpha: ..., ma_window: null}
ptb_xl_params: {data_path: ..., original_sampling_rate: 500, lead_index: 0, select_best_lead: true, remove_bad_labels: true}

# ---- model config ----
model:
  name: drnet_mamba1_3blocks      # free label; used in weight file names and visualisation/maps.py
  type: drnet                     # see utils/getters.get_model: unet, imunet, unet_mamba_block, drnet, mecge, chiang_dae, ant_drnn, …
  is_mamba: false
  is_stage_2: true
  stage_1_type: unet_mamba_block
  stage_1_weights_path: model_weights/<...>.pth
  seed: 42
  mamba_params: {n_blocks: 3, d_state: 256, d_conv: 4, expand: 4, d_intermediate: 0,
                 mamba_type: Mamba1, channel_progression: [16, 32, 48], learnable_compression: 2}
training:
  batch_size: 32
  epochs: 500
  loss_function: MSE
  optimizer: Adam                 # or AdamW
  learning_rate: 1.0e-3
  scheduler: ReduceLROnPlateau    # or CosineAnnealingWithWarmup / ExponentialLR (extra keys: utils/getters.py)
  early_stopping_patience: 240    # paper runs: 120 or 240 (MECGE 15 or 30)
  ema: false
  wandb: false
```

The settings of every model are in `experiments/*/model_configs/`.

### Classifiers and downstream evaluation (`classification/`, `downstream/`)

1. Train the classifiers from the repo root: `python classification/reproduce_results.py` (PTB-XL 1.0.3, `exp0` = all 71 statements; edit the model list and output folder in the script).
2. Use or adapt `downstream/configs/report_{strong,medium}_8_ls.yaml`. The keys, read by `evaluate_downstream.py`, are: `experiment_name`, `outputfolder`, `classification_outputfolder`, `datafolder`, `val_fold`, `test_fold`, `sampling_frequency`, `noise_data_path`, `noise_config_path`, `bandpass`, `evaluation.bootstrap_samples`, `hardware.use_cuda`, and `models:` (list of `name`, `type`, `model_path`, `is_stage_2`, `stage_1_type`, `stage_1_weights_path`). For lead-specific models, `model_path` is a template resolving to `..._l{lead}.pth` for the 12 leads.
3. Run the evaluation:
   ```bash
   python downstream/evaluate_downstream.py --config <yaml> --base-exp exp0 --classification-fs 100 --classifiers all [-per_class]
   python downstream/evaluate_downstream_clf_metrics.py --config <yaml> ...
   ```
   Results go to `<outputfolder>/<experiment_name>/downstream_results/exp0/` (the paper used e.g. `report_strong_8_ls`).

### Working directories

- `denoising/*` scripts: run **from `denoising/`**. They use the relative paths `experiments/`, `data/`, `model_weights/` and `outputs/`, and `denoising/visualisation/*` expects `../outputs`.
- `classification/*` and `downstream/*`: run **from the repo root**.

## Reproducibility status

Legend: ✅ code present, needs re-run · ⚠️ code present but incomplete or broken · ❌ no code in repo.

| paper item | script(s) | status |
|---|---|---|
| Fig. 3 / VIII — SNR/RMSE on synthetic, PTB-XL, EU ST-T | `train_multiple.py`, `evaluate_multiple.py`, `visualisation/summary_performance_plot.py` | ✅ |
| Tables VII–IX — paired bootstrap vs. baselines (incl. MECGE window stitching) | — | ❌ |
| Table X — Mamba/DR-net/compression ablation grid with paired bootstrap | models via `learnable_compression`; no paired-bootstrap script | ⚠️ |
| Fig. I — compression ablation curves | `visualisation/training_loss_plot.py` (reads `outputs/training_data/compression.csv`, exported from W&B) | ⚠️ |
| Fig. II — GPU memory vs. length | `visualisation/memory_profile_plot.py` | ✅ |
| §5.1 inference time (11.9 ms, Table V) | — | ❌ |
| Fig. III, V, VI — training curves | `visualisation/training_loss_plot.py` (reads CSVs exported from W&B into `outputs/training_data/`) | ⚠️ |
| Fig. 4 — noise robustness | `evaluate_noise_study.py` (needs `experiments/noise_study/<cfg>.yaml`, writes `noise/configs/temp/…`), `visualisation/noise_study.py` | ✅ |
| Fig. 5 — recording length (curriculum 5→10→20→40 s) | `train_multiple.py` on `length_*` (starting weights are in the configs), `evaluate_record_level.py --exp_1 … --exp_2 …` | ✅ (`visualisation/length_experiment_plot.py` imports the lost `outputs/duration_plots.py` ⚠️) |
| Fig. VII — training data volume (folds) | `visualisation/folds_plot.py` (`outputs/reproduce_ptbxl_z_data_experiment/{2,4,6,8}_folds`) | ✅ |
| Fig. IV / Table IV — noise pipeline validation | `tests/test_noise.py` (settings: `tests/noise_test_config.yaml`) | ✅ re-run 2026-12-16; expected RMSEs match the original figure to within 0.0002 |
| Fig. 6, IX, X; Tables 2, XII — downstream AUROC/BCE/Brier | `downstream/evaluate_downstream.py` | ✅ |
| Tables XIII–XVI — sens./spec./F1 | `downstream/evaluate_downstream_clf_metrics.py`, `format_multi_class_latex_table.py` | ✅ |
| Fig. 7, XI — per-class AUROC trees | `visualisation/tree_visualisation.py` | ✅ (hard-coded paths) |
| Table 1 — classifier *trained on noisy* PTB-XL (AUC 0.613) | — | ❌ |
| Lead-specific UNet-Mamba (12 models) | `denoising/` with `ptb_xl_params.lead_index: 0…11`, consumed via `_l{lead}` paths | ✅ (no driver script) |

**Lost artefacts** (git-ignored, never pushed): the noise-study and original downstream YAMLs, `denoising/outputs/`, `classification/output/`, `downstream/output/`, `model_weights/*.pth`, `data/`, `ecg_noise/`, `logs/`, `fonts/`, `denoising/outputs/duration_plots.py`, `denoising/outputs/training_data/*.csv`.

Seeds are set and `use_deterministic_algorithms(warn_only=True)` is on, but the Mamba CUDA kernels are not bit-deterministic. Expect small numeric differences even with identical configs.

## Where the configs come from

The original config files were lost. Those in `denoising/experiments/` were rebuilt from the settings logged to W&B during training: 26 experiments, 88 trainings, all matching the logged values. `denoising/experiments/README.md` lists which experiment belongs to which figure or table.

**Training order.** Within an experiment, `train_multiple.py` orders stage 1 before stage 2. Across experiments, train those providing weights first: `reproduce_ptbxl` before `reproduce_ptbxl_selected` and `_8`; `*_stability*` before `*_stage_2_best*`; `length_syn`/`length_eu` before their `_mamba_no_comp` versions.

**Not logged, so filled in:** the dataset-specific blocks (`european_st_t_params`, `ptb_xl_params`). For European ST-T they were recovered by recomputing the RMS of the normalised clean test set, which equals `test/RMSE × 10^(test/SNR/20)`, from the public data. For PTB-XL they are confirmed the same way or set from the paper, as noted at the top of each data config. The code defaults for European ST-T differ from the configs, so always set these keys explicitly.

The files in `downstream/configs/` are reassembled, with sampling rate, classifier output path and bandpass guessed. The noise-study YAML still has to be written by hand.

### Other sources

- **The training server**: hard-coded paths point to `/local/home/bamorel/my_ecg_ptbxl_benchmarking/` (e.g. `visualisation/results_table.py`, `evaluate_downstream.py`). If that machine still exists, it probably holds `denoising/experiments`, `model_weights`, `outputs` and `downstream/output/report_strong_8_ls`.
- **The paper's LaTeX source** (figures under `figures/…`) holds the final numbers to compare against.


## Licence

See `LICENSE`. The classification code is derived from [helme/ecg_ptbxl_benchmarking](https://github.com/helme/ecg_ptbxl_benchmarking), and MECGE from [khhungg/MECG-E](https://github.com/khhungg/MECG-E).
