# PyTorch 2x2 MIMO PDSCH Neural Receiver

[中文使用说明](README_zh.md)

This repository implements an adaptive **2x2 MIMO 5G NR PDSCH** neural receiver
in PyTorch that integrates directly with an existing MATLAB link-level PDSCH
chain. One checkpoint covers variable MCS, modulation orders
(`Qm ∈ {2, 4, 6, 8, 10}`, up to 1024-QAM), and dynamic RB allocations
(`1..275` RBs).

The network consumes only the raw received resource grid (`rx_grid`), known
layer-specific DM-RS (`dmrs_grid`, `dmrs_mask`), data mask (`data_mask`),
complex noise variance (`noise_var`), and scheduling parameters (`qm`,
`code_rate`, `num_rbs`). Neither traditional channel estimates (`channel_est`)
nor LMMSE/traditional equalized outputs (`traditional_eq`) enter the neural
forward path. It jointly outputs:

- `equalized_symbols`: neural equalized constellation symbols (`[B, S, K, 2, 2]`, optional on `rb_axial_bilstm_v1` via `model.use_symbol_head`);
- `bit_logits`: coded-bit soft logits for up to 1024-QAM (`[B, S, K, 2, 10]`, **positive means bit 1**);
- `log_symbol_var`: per-symbol log-variance estimate (`[B, S, K, 2]`, optional on `rb_axial_bilstm_v1` via `model.use_symbol_head`);
- `refined_channel`: RMS-rescaled internal effective channel estimate (`[B, S, K, 2, 2, 2]`).

Standards-sensitive downstream stages (rate recovery, LDPC decoding,
descrambling, and CRC) deliberately remain in MATLAB.

## Supported Model Architectures

Both receiver architectures share the same 8-input / 4-output contract, enforce
zero CSI leakage, use sparse per-modulation routing (`state_inits`,
`symbol_heads`, `bit_heads`) across `Qm ∈ {2, 4, 6, 8, 10}` so unrouted
branches are skipped at inference and receive `None` gradients during training,
and support **per-iteration shared readout deep supervision with free
inference-time depth truncation**.

| Architecture ID | CLI `--model` Aliases | Preset Config | Class & Module | Default Config Params | Core Backbone | Default Iterations | Architecture Diagram |
| :--- | :--- | :--- | :--- | ---: | :--- | :---: | :--- |
| `rb_axial_bilstm_v1` *(default)* | `bilstm`, `lstm`, `rb_axial_bilstm_v1` | `config/default_2x2.json` | `AxialRBLSTMReceiver` (`neural_rx_pytorch/lstm_receiver.py`) | 1,505,550 (1.506 M) | 32-aligned tri-axial BiLSTM (`64/32/64/96/64`) + refined V5 targeted hybrid local DSConv (`use_local_conv=true`, zero-copy NHWC): data-isolated pilot entry (pointwise base + 2-layer `3×3` DSConv residual) → 65ch evidence → pointwise MLP `state_inits` → `TimeAxisBiLSTM` (`64`) + RB-level `FrequencyRBBiLSTM` (`96`, with full-resolution `1×3` local freq DSConv bypass) + per-RE `LayerAxisBiLSTM` (`64`, Bi-SIC) → `3×3` DSConv `channel_head`, pointwise MLP `bit_heads`, and `STHSymbolHead` (`use_symbol_sth=true`, training-only STH+residual / zero-cost eval bypass; set `use_local_conv=false` for pure zero-Conv2d BiLSTM) | `num_blocks = 3` (`1..3` truncatable) | [doc/axial_rb_lstm_architecture.html](doc/axial_rb_lstm_architecture.html) |
| `joint_dmrs_cgnn_v1` *(legacy-compatible)* | `cgnn`, `cnn`, `joint_dmrs_cgnn_v1` | `config/joint_dmrs_cgnn_2x2.json` | `NeuralPDSCHReceiver` (`neural_rx_pytorch/model.py`) | 334,010 (0.334 M) | Depthwise-separable dilated 2D Conv CGNN: `PilotEncoder` (`d=1,2,4`) → 63ch evidence → `ReceiverIteration` (`d=1,2,4,1,2,4`) + `STHSymbolHead` (`use_symbol_sth=true`, training-only STH+residual / zero-cost eval bypass) | `num_iterations = 6` (`1..6` truncatable) | [doc/joint_dmrs_cgnn_architecture.html](doc/joint_dmrs_cgnn_architecture.html) |

Key design highlights of the default `rb_axial_bilstm_v1` model:
- **32-aligned tri-axial BiLSTM with refined V5 targeted hybrid local convolutions (`use_local_conv`)**: each `AxialRBLSTMBlock` scans along the OFDM time axis (`TimeAxisBiLSTM`, `64`), the 12-subcarrier RB frequency axis (`FrequencyRBBiLSTM`, `96`), and the MIMO spatial layer axis (`LayerAxisBiLSTM`, `64`, `L = 2`, bidirectional gated Bi-SIC). All five BiLSTM hidden sizes in `config/default_2x2.json` are 32-aligned (`64/32/64/96/64`) to avoid cuDNN FP16 Tensor Core RNN kernel corruption on non-32-aligned dimensions (such as `48`/`80`), reinforced by a startup `verify_amp_fp32_consistency` check in `train.py` with automatic `force_fp32_lstm` fallback. With `use_local_conv: true` (refined V5, zero-copy `channels_last` NHWC DSConvs): `pilot_encoder` strictly masks out non-pilot `rx_features` via `dmrs_mask` before a pointwise base + 2-layer masked `3×3` DSConv residual (`LocalConvPilotInProj`) to prevent random data-symbol leakage into DM-RS; `FrequencyRBBiLSTM` runs a parallel full-resolution `(1, 3)` local frequency DSConv residual bypass around the RB compression bottleneck; and `channel_head` uses a masked `3×3` DSConv (`LocalConvHead`), while `state_inits`, `symbol_heads`, and `bit_heads` remain pure pointwise MLPs to preserve crisp per-RE symbol boundaries. The constructor defaults to `use_local_conv=False` for full backward compatibility with legacy pure-BiLSTM checkpoints.
- **Strict arbitrary-bandwidth generalization (`1..275` RBs)**: fixed-scale pilot distances (`Δt/14`, `Δf/12`), periodic intra-RB subcarrier encoding (`k mod 12`), pointwise `LayerNorm`, per-layer convolution masking, `use_num_rbs_condition=false` by default, and `pack_padded_sequence` (with a mathematically equivalent contiguous fast path for homogeneous RB/symbol buckets) prevent padding pollution in both forward and backward passes.
- **Optional equalized symbol head ablation switch (`model.use_symbol_head`, default `true`)**: set `"use_symbol_head": false` in config (or pass `--no-use-symbol-head` to `train.py`) to disable `symbol_heads` (and automatically disable STH) for ablation experiments without touching loss config. Disabling it removes all 5 routed symbol heads (`1,505,550` → `1,483,130` params, `-22,420`; or `1,505,545` without STH), omits `equalized_symbols` and `log_symbol_var` from forward outputs, automatically zeros `symbol_loss` in `ReceiverLoss` and omits `neural_evm` in training/validation logs & `summary.json`, records `use_symbol_head: false` in `summary.json` and `use_symbol_head = 0` in `infer.py` `.mat` outputs, and fails fast in `export_constellation.py`.
- **Training-only SNR-adaptive, upper-bounded STH + Residual anti-jail-window symbol head (`model.use_symbol_sth`, default `true` in presets; both models)**: inspired by *MMSE-Driven Signal Constellation Scatterplot Using Neural Networks-Based Nonlinear Equalizers* (Sotomayor et al., JLT 2024), `STHSymbolHead` (`neural_rx_pytorch/sth.py`) mitigates MSE-induced constellation "jail-window" contraction while preventing wide-SNR variance inflation and outer-ring constellation expansion.
  - During `train()`, applies exact separable 1D PAM Soft-Thresholding (3GPP TS 38.211 unit-average-power square $M$-QAM) fused with a scale-preserving convex residual $r_3 = \alpha r_2 + (1-\alpha)\mathcal{S}_{\mathcal{X}}(r_2; \sigma_{\text{eff}}^2)$ strictly in FP32 (AMP-safe) on I/Q channels (`ch 0..1`), while `log_symbol_var` (`ch 2`) passes through untouched. Under the preset SNR-adaptive + upper-bounded mode (`model.symbol_sth_snr_adaptive: true`, `model.symbol_sth_max_sigma2_ratio: 1.0`, `model.symbol_sth_noise_scale: 2.0`), each sample's effective variance is $\sigma_{\text{eff}}^2(b) = \operatorname{clamp}(s_{Q_m}\cdot\tilde{n}_0(b),\, 10^{-5},\, \text{ratio}\cdot(d_{\min}/2)^2)$, where $\tilde{n}_0 = \text{noise\_var}/\text{rms}^2$ is RF-gain invariant and $s_{Q_m}$ is a per-modulation learnable positive scale (**+5 parameters** total across `Qm ∈ {2, 4, 6, 8, 10}`). Capping at $(d_{\min}/2)^2 = \frac{3}{2(2^{Q_m}-1)}$ prevents low-SNR batches from inflating high-QAM variance and zeros gradient on saturated low-SNR samples; setting `symbol_sth_snr_adaptive: false` falls back to global per-modulation `log_sigma2` (optionally still capped by `symbol_sth_max_sigma2_ratio`).
  - During `eval()` (validation, `best.pt` selection, `validate.py`, `export_constellation.py`, `infer.py`), STH is automatically bypassed at **zero extra compute**, returning the undistorted pre-STH symbol $r_2$ directly. Both model constructors default to `use_symbol_sth=False` and `symbol_sth_snr_adaptive=False` for full backward compatibility with legacy checkpoints.
- **Per-iteration shared readout & free truncation (both models)**:
  - During training (`model.deep_supervision = true`), every iteration passes through the **shared** readout heads (`symbol_heads`, `bit_heads`, `channel_head`, **0 extra parameters**) and returns `iteration_outputs`.
  - `ReceiverLoss` accumulates the multi-task masked loss across all iterations (default `loss.iteration_loss_reduction = "sum"`, also supporting `"mean"` and custom `loss.iteration_loss_weights`) and logs per-iteration losses `iter_1_loss..iter_T_loss` in `history.csv`.
  - At inference or evaluation (`model.eval()`), pass `num_iterations=k` (`1 <= k <= max_iterations`) in Python or `--num-iterations k` on the CLI to execute only the first `k` iterations, skip all subsequent blocks, and invoke the readout heads once at step `k`.

Inspect exact parameter counts for either model preset or any custom config:

```bash
python count_model_params.py --model bilstm --breakdown
python count_model_params.py --model cgnn --breakdown
python count_model_params.py --config config/default_2x2.json --breakdown
```

## Installation

Python 3.10+ (tested on Python 3.13 + PyTorch 2.9 + CUDA 13.0) is recommended.
From this directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`. Install the PyTorch wheel
matching your CUDA version for GPU training.

## Prepare MATLAB Data

Read [DATA_FORMAT.md](DATA_FORMAT.md) (and [DATA_COLLECTION_GUIDE_zh.md](DATA_COLLECTION_GUIDE_zh.md)),
then export HDF5 shards from MATLAB:

```matlab
writeNeuralRxH5('capture_0001.h5', data);
```

Multiple `.h5` shards can be placed in one directory and streamed lazily without
loading the entire dataset into RAM.

- **Required inference inputs**: `rx_grid`, `dmrs_grid`, `dmrs_mask`,
  `data_mask`, `noise_var`, `qm`, `code_rate`, `num_rbs`.
- **Required training targets**: `tx_symbols`, `coded_bits`, `ideal_channel`
  (plus `mcs_index`, and optionally `snr_db` for SNR-stratified splits and
  reporting).
- **Optional evaluation-only baselines**: `traditional_eq` and `channel_est`
  (never passed to the neural model).

Audit the dataset before training:

```bash
python inspect_dataset.py --data dataset_h5/*.h5 --output dataset_report.json
```

## Train & Resume

Select either model via the `--model` (or `--architecture`) switch (`bilstm`/`lstm`/`rb_axial_bilstm_v1` or `cgnn`/`cnn`/`joint_dmrs_cgnn_v1`), or pass a preset/custom `--config` file directly (preset and custom configs support JSON5 syntax—including `//`, `/* ... */` comments, and trailing commas—parsed natively with zero extra dependencies). When `--config` is omitted, `--model` automatically loads the matching preset (`config/default_2x2.json` for `rb_axial_bilstm_v1` with `max_rbs_per_batch: 2730`, or `config/joint_dmrs_cgnn_2x2.json` for `joint_dmrs_cgnn_v1` with `max_rbs_per_batch: 1200` tailored to CGNN's higher per-RB activation footprint; both enable `deep_supervision: true`, `iteration_loss_reduction: "sum"`, `max_batch_size: 128`, and `auto_vram_budget: true`). When both `--config` and `--model` are supplied, shared model hyperparameters are preserved while architecture-specific fields are adapted automatically.

On CUDA devices, `train.py` first runs a lightweight `verify_amp_fp32_consistency` check before epoch 1 when `amp: true` (verifying per-LSTM and end-to-end AMP FP16 vs FP32 parity and automatically enabling `force_fp32_lstm=True` if an incompatible driver/dimension triggers cuDNN FP16 RNN drift). Dynamic RB batching then performs a lightweight pre-training GPU VRAM probe (`auto_vram_budget: true`, `vram_budget_fraction: 0.80`) that measures actual MB/RB for the active architecture and automatically clamps `max_rbs_per_batch` to fit free GPU memory without modifying model weights; if a runtime CUDA OOM still occurs mid-epoch, `run_epoch` automatically splits the batch into micro-batches with weighted gradient accumulation and shrinks the sampler budget for subsequent epochs.

```bash
# Train default Axial RB BiLSTM model (rb_axial_bilstm_v1)
python train.py --data dataset_h5/*.h5 --model bilstm --output-dir runs/rb_lstm_2x2 --device cuda

# Ablation: train Axial RB BiLSTM without the equalized symbol output head
python train.py --data dataset_h5/*.h5 --model bilstm --no-use-symbol-head --output-dir runs/rb_lstm_no_sym --device cuda

# Ablation: disable STH+residual on the symbol head (or tune SNR-adaptive cap / residual weight)
python train.py --data dataset_h5/*.h5 --model bilstm --no-use-symbol-sth --output-dir runs/rb_lstm_no_sth --device cuda
python train.py --data dataset_h5/*.h5 --model bilstm --symbol-sth-snr-adaptive --symbol-sth-max-sigma2-ratio 1.0 --symbol-sth-noise-scale 2.0 --symbol-sth-residual-weight 0.5 --output-dir runs/rb_lstm_sth_custom --device cuda

# Train Dilated Conv CGNN model (joint_dmrs_cgnn_v1)
python train.py --data dataset_h5/*.h5 --model cgnn --output-dir runs/cgnn_2x2 --device cuda
```

Override dynamic RB budget, auto VRAM probing, or fixed batch settings from the CLI without editing
JSON:

```bash
# Pure auto-probed GPU VRAM budget (--max-rbs-per-batch 0)
python train.py --data dataset_h5 --model cgnn --output-dir runs/cgnn_2x2 \
  --epochs 50 --max-rbs-per-batch 0 --vram-budget-fraction 0.80 --device cuda

# Explicit dynamic RB budget cap (still auto-clamped unless --no-auto-vram-budget is passed)
python train.py --data dataset_h5 --output-dir runs/rb_lstm_2x2 \
  --epochs 50 --max-rbs-per-batch 2730 --max-batch-size 128 \
  --num-workers 12 --prefetch-factor 4 --device cuda

# Fixed batch size (disables max_rbs_per_batch unless also specified)
python train.py --data dataset_h5 --output-dir runs/rb_lstm_2x2 \
  --epochs 80 --batch-size 16 --num-workers 8 --device cuda
```

Outputs include `best.pt`, `last.pt`, `history.csv` (including
`train_iter_1_loss..train_iter_T_loss`, `validation_iter_1_loss..validation_iter_T_loss`,
and `sth_noise_scale_qm2..sth_noise_scale_qm10` in SNR-adaptive mode or `sth_sigma2_qm2..sth_sigma2_qm10` in global STH mode),
`loss.png`, `config.json`, `splits.npz`, and `split_report.json`.

Resume training from `last.pt` (if `--config` is omitted, the training config stored inside the checkpoint is loaded automatically; passing a mismatched `--model` raises an error):

```bash
python train.py --data dataset_h5 --output-dir runs/rb_lstm_2x2 \
  --resume runs/rb_lstm_2x2/last.pt --device cuda
```

Do not add, remove, or reorder dataset shards when resuming or evaluating:
`splits.npz` stores a dataset fingerprint and rejects mismatches.

## Validate and Test (Full Depth & Truncated Depth)

Evaluate on the held-out validation or test split at full depth. Passing `--model` (`bilstm` or `cgnn`) selects and verifies the target model architecture against the checkpoint; if `--config` is omitted, the exact config saved inside `--checkpoint` is loaded automatically:

```bash
# Evaluate BiLSTM checkpoint
python validate.py --data dataset_h5 \
  --model bilstm \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --splits runs/rb_lstm_2x2/splits.npz \
  --split validation --output-dir results/validation_bilstm

# Evaluate CGNN checkpoint
python validate.py --data dataset_h5 \
  --model cgnn \
  --checkpoint runs/cgnn_2x2/best.pt \
  --splits runs/cgnn_2x2/splits.npz \
  --split test --output-dir results/test_cgnn

# Optional: override per-modulation constellation target SNR (dB) from CLI
# (defaults come from CONSTELLATION_SNR_BY_QM at the top of validate.py, fixed at 20 dB)
python validate.py --data dataset_h5 \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --splits runs/rb_lstm_2x2/splits.npz \
  --split test --output-dir results/test_bilstm \
  --constellation-snr QPSK=15 16QAM=20 64QAM=20 256QAM=25 1024QAM=30
```

Evaluate the **same checkpoint** at a truncated iteration depth
(`1..max_iterations`, e.g. `1` or `2` blocks for `rb_axial_bilstm_v1`, or `1..6`
iterations for `joint_dmrs_cgnn_v1`) to trade off compute vs. accuracy:

```bash
python validate.py --data dataset_h5 \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --splits runs/rb_lstm_2x2/splits.npz \
  --config runs/rb_lstm_2x2/config.json \
  --split test --num-iterations 1 --output-dir results/test_iter1
```

`summary.json` reports `architecture`, `use_symbol_head`, `use_symbol_sth`,
`symbol_sth_snr_adaptive`, `symbol_sth_max_sigma2_ratio`,
`num_iterations`, `max_iterations`,
aggregate loss, coded-bit BER, exact bit error/count, zero-error 95% BER upper
bound, neural EVM, traditional EVM, and a `constellations` metadata summary.
`metrics_by_scenario.csv` provides `(mcs_index, qm, num_rbs, snr_db)` breakdowns.
In addition, `validate.py` automatically renders per-modulation constellation
comparison plots (`constellation_qm02_QPSK_snr20dB.png`, ...,
`constellation_qm10_1024QAM_snr20dB.png`) plus a multi-modulation summary grid
(`constellation_overview.png`) in `--output-dir`, showing reference Tx symbols,
neural equalized outputs, and traditional/LMMSE baseline outputs with full-set
EVM annotations. Target SNR per modulation defaults to `20 dB` and can be
configured directly in `CONSTELLATION_SNR_BY_QM` at the top of `validate.py`
(or overridden per run via `--constellation-snr`, capped with
`--constellation-max-points`, or disabled with `--no-constellation`; checkpoints
with `use_symbol_head=False` or splits without matching SNR samples skip
constellation rendering gracefully). Post-LDPC BLER should be measured by
feeding the logits back into the MATLAB decoder.

## Export Constellation Points

`export_constellation.py` also supports `--model` (`bilstm`/`cgnn`) and automatic config loading from `--checkpoint` when `--config` is omitted:

```bash
python export_constellation.py --data dataset_h5 \
  --model bilstm \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --splits runs/rb_lstm_2x2/splits.npz \
  --split test --output results/constellation.mat

# Optional: truncate iteration depth during constellation export
python export_constellation.py --data dataset_h5 \
  --model cgnn \
  --checkpoint runs/cgnn_2x2/best.pt \
  --splits runs/cgnn_2x2/splits.npz \
  --split test --num-iterations 2 --output results/constellation_iter2.mat
```

The `.mat` and `.npz` outputs contain `reference`, `neural`, and `traditional`
complex points, EVM percentages, and MCS/RB/layer metadata.

## Inference & Calling from MATLAB

Run standalone inference from the CLI (supports `--model` selection/verification, automatic config loading from `--checkpoint`, and `--num-iterations` truncation):

```bash
python infer.py --input capture_infer.h5 \
  --model bilstm \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --output results/infer_out.mat --device cuda --num-iterations 2
```

Or invoke directly in Python with runtime depth control:

```python
model.eval()
with torch.no_grad():
    # Truncate to the first k iterations (1 <= k <= model.max_iterations)
    outputs = model(
        rx_grid, dmrs_grid, dmrs_mask, noise_var,
        data_mask, qm, code_rate, num_rbs,
        num_iterations=2,
    )
```

For MATLAB integration, see [matlab/exampleCallNeuralRx.m](matlab/exampleCallNeuralRx.m).
It writes an HDF5 batch, invokes `infer.py`, and loads `equalized_symbols`,
`refined_channel`, `bit_llr_positive_one` (positive = bit 1; negate in MATLAB if
your LDPC decoder expects positive = bit 0), `log_symbol_variance`, `data_mask`,
and `num_iterations`. For high-throughput production links, keep a persistent
Python service or export the model after validating the file-based reference
path.

## Smoke Tests

Run the self-contained end-to-end test suite (no MATLAB or RF captures needed):

```bash
python -m unittest discover -s tests -v
```

## Practical Acceptance Criteria

Before deployment, evaluate held-out channels for every supported MCS, RB
allocation, and target truncation depth:

1. coded-bit BCE/BER and pre-decoder EVM;
2. post-LDPC BER/BLER and CRC in MATLAB;
3. traditional and neural receivers evaluated on the same received grids and
   transmitted references (only the traditional branch uses its estimator);
4. unseen SNR, RB counts, Doppler, delay profiles, and RF impairments;
5. runtime and memory across truncation depths (`1..max_iterations`) at maximum
   RB allocation.
