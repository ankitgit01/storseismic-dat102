# StorSeismic: Reproduction & Extended Experiments (DAT-102)

PyTorch implementation, reproduction, and extended experimental evaluation of **StorSeismic** (*Harsuko & Alkhalifah, 2022*) for self-supervised seismic pre-training and downstream geophysical tasks. This repository evaluates the framework on **OpenFWI** (synthetic) and **Mobil AVO Viking Graben Line 12** (field) datasets, alongside the upstream SNIST reproduction notebooks.

---

## Key Experimental Findings (Track B Highlights)

| Experiment / Task | Baseline / From Scratch | StorSeismic (Pre-Trained) | Key Finding & Geophysical Takeaway |
| :--- | :---: | :---: | :--- |
| **A1: Denoising (10% Labels / 40 Gathers)** | -0.83 dB (Scratch) | **+9.17 dB** (StorSeismic) | **+10.00 dB gain**: Pre-training prevents failure in low-data regimes. |
| **A1: Velocity MAE (10% Labels)** | 388.2 m/s (Scratch) | **315.1 m/s** (StorSeismic) | **73.1 m/s error reduction** using only 40 training gathers. |
| **A2: Partial Layer Freezing ($k=2$)** | 15.05 dB (Full FT, $k=0$) | **16.18 dB** (Frozen, $k=2$) | Freezing 2 layers retains/improves synthetic accuracy while protecting backbone features. |
| **B2: Zero-Shot Mobil Trace Interp. (20%)** | -2.71 dB (Linear Interp.) | **+0.09 dB** (StorSeismic) | Outperforms classical linear/cubic interpolation zero-shot on missing field traces. |
| **Synthetic-to-Field Domain Gap** | $r = 0.9849$ (Synthetic Fit) | $r \approx 0.00$ (Field Gather) | Supervised denoiser discards real field reflections; requires self-supervised field loss. |

---

## Repository Structure

```text
storseismic/
├── nb0_1_data_prep_pretrain.ipynb    # Track A: SNIST pre-training data preparation
├── nb0_2_data_prep_finetune.ipynb    # Track A: SNIST fine-tuning data preparation
├── nb1_pretraining.ipynb             # Track A: Masked trace pre-training (SNIST)
├── nb2_1_finetuning_denoising.ipynb  # Track A: Denoising fine-tuning (SNIST)
├── nb2_2_finetuning_velpred.ipynb    # Track A: Velocity prediction fine-tuning (SNIST)
├── nb3_mobil_openfwi.ipynb           # Track B: Stage 1 pre-training & Stage 2 fine-tuning (OpenFWI + Mobil AVO)
├── nb4_storseismic_experiments.ipynb # Track B: Extended ablations (A1–A5) & interpretability (B2, B5)
├── storseismic/                      # Core neural network modules used by Track A
├── data/                             # Input datasets (gitignored)
│   ├── mobil/seismic.segy            # Mobil AVO Line 12 field shot gathers
│   └── openfwi/
│       ├── data1.npy                 # OpenFWI synthetic shot gathers
│       └── model1.npy                # OpenFWI 2D velocity models
└── results/
    ├── mobil_openfwi_section4/       # nb3 checkpoints (.pt), history (.npz), and diagnostic figures
    └── nb4_experiments/              # nb4 ablation checkpoints, JSON metrics, and comparison figures
```

---

## Setup & Dependencies

Requires **Python 3.10+** and a CUDA-enabled GPU (tested on NVIDIA RTX / T4 / A100):

```bash
# Clone the repository
git clone <repository-url>
cd storseismic

# Set up virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install torch numpy scipy segyio matplotlib jupyter
```

> **Note:** Track A reproduction notebooks (`nb0_1`–`nb2_2`) additionally require `transformers` and `scikit-learn`:
> ```bash
> pip install transformers scikit-learn
> ```

---

## Dataset Acquisition

Place data files under `data/` (excluded from version control):
- **Mobil AVO Viking Graben Line 12:** `data/mobil/seismic.segy` (SEG-Y marine field shot gathers).
- **OpenFWI Benchmark:** `data/openfwi/data1.npy` and `data/openfwi/model1.npy` (Vel-Family synthetic gathers & $V_p$ velocity models).
- **SNIST (Track A only):** Extract raw files into `SNIST/raw/`.

---

## Execution Guide

### Track B: Field Framework & Extended Experiments (Core Contributions)

Both Track B notebooks come configured with **`RUN_TRAINING = False`** by default so that all metrics, plots, and figures can be re-evaluated instantly from cached checkpoints.

1. **Baseline Field Workflow (`nb3_mobil_openfwi.ipynb`):**
   - **Stage 1:** Self-supervised masked trace pre-training (`BERT_MINI`: $L=4, H=256, A=4$) on a 50/50 mix of OpenFWI and Mobil field gathers.
   - **Stage 2:** Supervised fine-tuning for **Denoising** and **1D Velocity Profile Prediction** with partial layer freezing ($k=2$).
   - **Diagnostics:** Generates 2D frequency–wavenumber ($f-k$) amplitude spectra, continuous 2D inverted velocity cross-sections, and $V_p$ parity scatter plots ($R^2 = 0.6917$).
   - *Toggle:* Set `RUN_TRAINING = True` to train models from scratch and export checkpoints to `results/mobil_openfwi_section4/`.

2. **Ablations & Interpretability (`nb4_storseismic_experiments.ipynb`):**
   - Loads baseline models from `nb3` and runs systematic ablations:
     - **A1:** Pre-training vs. scratch sample efficiency (`10%`, `25%`, `50%`, `100%` labels).
     - **A2:** Partial layer freezing sweep ($k \in \{0, 1, 2, 3, 4\}$).
     - **A3:** Pre-training corpus mix ablation (`100% OpenFWI`, `50/50 Mix`, `100% Mobil`).
     - **A5:** Model capacity scaling (`BERT_TINY`, `BERT_MINI`, `BERT_SMALL`).
     - **B2:** Zero-shot dead-trace interpolation on Mobil field gathers vs. classical linear/cubic interpolation.
     - **B5:** Full 16-head attention dissection ($4 \text{ Layers} \times 4 \text{ Heads}$), attention rollout, and layer-4 task drift.
   - *Toggle:* Set `RUN_TRAINING = False` (and `FORCE_RETRAIN = False`) to load cached results from `results/nb4_experiments/`.

### Track A: Upstream SNIST Reproduction

Run the notebooks in sequential order:
`nb0_1_data_prep_pretrain.ipynb` → `nb0_2_data_prep_finetune.ipynb` → `nb1_pretraining.ipynb` → `nb2_1_finetuning_denoising.ipynb` and `nb2_2_finetuning_velpred.ipynb`

---

## Pre-Trained Checkpoints

- All fine-tuned models (`.pt`) and evaluation bundles (`.npz`) are stored in `results/mobil_openfwi_section4/` and `results/nb4_experiments/checkpoints/`.
- If cloning without checkpoints, set `RUN_TRAINING = True` on the initial run to generate all models locally.

---

## References

- Harsuko, R., & Alkhalifah, T. A. (2022). *StorSeismic: A New Paradigm in Deep Learning for Seismic Processing*. IEEE Transactions on Geoscience and Remote Sensing, 60, 1–15.
- Original Repository: [swag-kaust/storseismic](https://github.com/swag-kaust/storseismic)
