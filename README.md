# physionet2026-edge-sleep-benchmark

[![PhysioNet Challenge 2026](https://img.shields.io/badge/PhysioNet_Challenge-2026-0F2942?style=flat-square)](https://moody-challenge.physionet.org/2026/)
[![Release Type](https://img.shields.io/badge/Release-Results--Only-0D9488?style=flat-square)](#research--confidentiality-notice)
[![Target](https://img.shields.io/badge/Target-CPU_Edge_Inference-475569?style=flat-square)](#benchmark-protocol)

**Results-only public benchmark showcase** evaluating low-memory, streaming CPU edge inference for cognitive impairment screening from overnight polysomnography (PSG) recordings on the [**George B. Moody PhysioNet Challenge 2026**](https://moody-challenge.physionet.org/2026/) holdout test cohort (`N = 111` subjects).

---

## Competition Background & Objective

The [**George B. Moody PhysioNet Challenge 2026: Screening for Cognitive Impairment During Sleep Studies**](https://moody-challenge.physionet.org/2026/) invites researchers to develop open-source algorithms that detect or predict **cognitive impairment** from routine overnight clinical **polysomnography (PSG)** recordings. While sleep studies are conventionally acquired to diagnose sleep disorders such as sleep apnea or insomnia, overnight sleep physiology carries rich neurological biomarkers capable of supporting earlier, scalable cognitive screening—evaluated using **Age-Conditioned AUROC ($\delta = 2$ years)** so that clinical discrimination reflects genuine sleep-based signal rather than patient age alone.

**Goal of this project:** While challenge models often rely on GPU workstations or high-RAM full-night batch loading, real-world screening takes place on resource-constrained clinical hardware. This benchmark investigates whether a compact streaming quantized edge model can deliver strong clinical screening performance entirely on **2 CPU threads** with strictly bounded memory (`<250 MB` Peak RSS) and sub-megabyte model storage.

### Official Challenge & Dataset Links

- **Official Challenge Website:** [George B. Moody PhysioNet Challenge 2026](https://moody-challenge.physionet.org/2026/)
- **Dataset (Small Version, evaluated in this benchmark):** [PhysioNet Challenge 2026 Data on Kaggle (`physionet/physionetchallenge2026data`)](https://www.kaggle.com/datasets/physionet/physionetchallenge2026data)
- **Dataset (Full / Large Version):** [PhysioNet Challenge 2026 Large Dataset on Kaggle (`physionet/physionetchallenge2026datalargeversion`)](https://www.kaggle.com/datasets/physionet/physionetchallenge2026datalargeversion)
- **Official Baseline & Evaluation Toolkit:** [physionetchallenges/python-example-2026](https://github.com/physionetchallenges/python-example-2026)

---

## Key Benchmark Highlights

| Metric | Final Quantized Edge Model | Improvement vs. Official Baseline | Improvement vs. Reference FP32 Teacher |
| :--- | :---: | :---: | :---: |
| **Age-Conditioned AUROC ($\delta=2$)** | **`0.8029`** | `+0.3686` (`0.4343` → `0.8029`) | `+0.1095` (`0.6934` → `0.8029`) |
| **Positive Case Recall (Sensitivity)** | **`100.0%` (`9 / 9`)** | `+100.0 pp` (`0/9` → `9/9`) | `+22.2 pp` (`7/9` → `9/9`) |
| **Official Challenge Reward** | **`+1.158`** | `+1.172` (`-0.014` → `+1.158`) | `+0.029` (`+1.129` → `+1.158`) |
| **Peak Process RAM (Peak RSS)** | **`217.8 MB`** | **`11.3x` lower** (`2,464.3 MB` → `217.8 MB`) | **`3.1x` lower** (`683.6 MB` → `217.8 MB`) |
| **Peak Streaming Buffer (`tracemalloc`)** | **`2.08 MB`** | **`639x` lower** (`1,330.76 MB` → `2.08 MB`) | `1.1x` lower (`2.29 MB` → `2.08 MB`) |
| **Full-Night CPU Latency (2 Threads)** | **`3.18 s / night`** | `1.07x` faster (`3.41 s` → `3.18 s`) | **`4.1x` faster** (`12.95 s` → `3.18 s`) |
| **Per-Window CPU Latency (30 s Window)** | **`1.15 ms` P50 / `3.35 ms` P95** | Streaming (vs. batch full-night) | **`8.2x` faster P50** (`9.40 ms` → `1.15 ms`) |
| **Serialized Model Footprint** | **`0.481 MB`** | Sub-megabyte quantized edge binary | **`15.5x` smaller** (`7.478 MB` → `0.481 MB`) |

---

## Problem Statement: Edge Deployment Constraints in Overnight PSG Screening

Overnight polysomnography (PSG) recordings span 6 to 10 hours of continuous multi-channel physiological signals per patient. Deploying automated cognitive impairment screening outside cloud data centers—such as on bedside sleep monitors, portable home-sleep acquisition units, or standard CPU-only clinic workstations—introduces strict systems engineering bottlenecks:

1. **Memory Ceiling (`RAM`):** Loading an entire overnight recording into memory for batch processing causes peak process RAM to surge past `2.4 GB` (`>1.3 GB` in Python heap allocation alone), leading to out-of-memory failures on constrained edge hardware.
2. **CPU Compute Budget:** Clinical point-of-care devices typically lack discrete GPUs and allocate limited CPU concurrency (e.g., 2 CPU threads). Uncompressed multi-million-parameter floating-point models require `~13 seconds` per night and `~684 MB` of resident memory under isolated 2-thread CPU execution.
3. **Clinical Screening Sensitivity:** In first-line screening cohorts with low positive prevalence (`8.1%`, `9/111`), failing to flag impaired subjects produces unacceptable clinical miss rates (`0/9` recall on the official baseline).

This benchmark evaluates a **Compact Streaming Edge Model (Quantized ONNX)** engineered for strictly bounded memory and fast per-window CPU execution against the Official Challenge Baseline, an Uncompressed Reference Teacher, and its unquantized FP32 streaming counterpart.

---

## Main Benchmark Results

All systems were evaluated on the exact same **`N = 111` patient-level holdout test split** (`9` positive, `102` negative; zero subject overlap with development splits) inside isolated single-node CPU subprocesses restricted to **`OMP_NUM_THREADS=2`** (no GPU acceleration).

| System | Runtime / Mode | Age-Cond. AUROC | Positive Recall | Official Reward | AUPRC | Params | Size (MB) | Window P50 / P95 (ms) | Night Latency (s) | Peak RSS (MB) | Peak Alloc (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official PhysioNet 2026 Baseline** | Full-Night Batch (Random Forest) | `0.4343` | `0.0000` (`0/9`) | `-0.014` | `0.1703` | `4,091*` | `0.073` | N/A (Batch) | `3.41` | `2,464.3` | `1,330.76` |
| **Reference Uncompressed Teacher** | Streaming PyTorch FP32 | `0.6934` | `0.7778` (`7/9`) | `+1.129` | `0.1685` | `1,947,102` | `7.478` | `9.40` / `22.86` | `12.95` | `683.6` | `2.29` |
| **Compact Streaming Model** | Streaming PyTorch FP32 | `0.7883` | `1.0000` (`9/9`) | `+1.138` | `0.2163` | `390,861` | `1.552` | `4.78` / `11.25` | `7.33` | `659.3` | `2.07` |
| **Final Quantized Edge Model** | **Streaming Quantized ONNX** | **`0.8029`** | **`1.0000` (`9/9`)** | **`+1.158`** | **`0.2155`** | **`388,946`** | **`0.481`** | **`1.15` / `3.35`** | **`3.18`** | **`217.8`** | **`2.08`** |

*\*The Official Baseline executes the unmodified [`python-example-2026`](https://github.com/physionetchallenges/python-example-2026) starter template (scikit-learn Random Forest over full-night recordings); `4,091*` denotes equivalent decision-tree node parameters plus imputer statistics (`model.sav` = `0.073 MB`).*

### System Efficiency Highlights

- **Sub-220 MB End-to-End Resident Memory:** By combining streaming 30-second window execution with a lightweight quantized ONNX runtime, Peak RSS drops from `2,464.3 MB` (Official Baseline) and `683.6 MB` (Reference Teacher) down to **`217.8 MB`** (`11.3x` and `3.1x` reductions, respectively), while peak Python streaming buffer allocation stays flat at **`2.08 MB`** (`639x` lower than batch loading).
- **Real-Time Edge Throughput on 2 CPU Threads:** Median inference latency is **`1.15 ms` per 30-second window** (`3.35 ms` at P95), delivering over **`26,000x` real-time headroom** and processing an entire overnight study in **`3.18 s`**—`4.1x` faster than the Reference Teacher (`12.95 s`) and faster than the Official Baseline (`3.41 s`) without batch memory spikes.
- **Zero Accuracy Degradation Under Compression:** The Final Quantized Edge Model retains `100%` positive screening recall (`TP=9, FP=62, FN=0, TN=40`; Accuracy `0.4414`, F1 `0.2250`) and improves Age-Conditioned AUROC to **`0.8029`** (Age-Weighted AUROC `0.7892`, Standard AUROC `0.7364`, Official Reward `+1.158`) inside a **`0.481 MB`** model binary (`15.5x` smaller than the Reference Teacher).

---

## Benchmark Protocol

- **Evaluation Split:** Patient-level holdout test cohort of `N = 111` independent subjects (`9` cognitively impaired, `102` cognitively unimpaired).
- **CPU Isolation:** Each evaluated system runs in a clean isolated Python subprocess pinned to `OMP_NUM_THREADS=2` on CPU so memory watermarks and wall-clock latencies reflect cold-to-steady deployment conditions without cross-model allocator interference.
- **Telemetry Definitions:**
  - *Peak RSS (MB):* Maximum OS-reported Resident Set Size across the full holdout inference pass.
  - *Peak Alloc (MB):* Maximum Python heap allocation tracked via `tracemalloc`, isolating in-memory signal buffering overhead.
  - *Window P50 / P95 (ms):* Median and 95th-percentile forward-pass latency per 30-second physiological window.
  - *Night Latency (s):* Mean end-to-end processing time per complete overnight recording.

---

## Repository Contents

| File | Description |
| :--- | :--- |
| [`README.md`](./README.md) | Executive overview, edge deployment problem statement, and consolidated holdout benchmark tables. |
| [`benchmark_report.pdf`](./benchmark_report.pdf) | Publication-quality 4-page technical benchmark report with clinical/system comparison tables and 3 high-DPI evaluation figures. |
| [`predictions.csv`](./predictions.csv) | Fully anonymized binary holdout confusion-matrix predictions (`id,predict,actual` for `sample_001`–`sample_111`, matching `TP=9, FP=62, FN=0, TN=40`; zero patient or site identifiers). |
| [`.gitignore`](./.gitignore) | Repository safeguards blocking raw clinical recordings, patient metadata, model weights, and credentials. |

---

## Research & Confidentiality Notice

> **Results-Only Public Release:** This repository provides verified benchmark metrics, visual evaluation reports, and anonymized binary holdout summaries only. Training pipelines, model architecture specifications, feature processing, optimization methodology, model checkpoints, and full ablation studies are **withheld pending peer-reviewed manuscript submission and thesis defense**.
>
> All clinical data usage complies with the PhysioNet Challenge 2026 data use guidelines. No raw physiological recordings, patient identifiers, clinical site identifiers, or recording timestamps are stored or distributed in this repository.
