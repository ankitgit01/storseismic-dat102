# StorSeismic: Reproduction & Multi-Dataset Field Study (DAT-102)

PyTorch implementation, reproduction, and extended experimental evaluation of **StorSeismic** (*Harsuko & Alkhalifah, 2022*) for self-supervised seismic pre-training and downstream geophysical processing. Alongside the upstream **SNIST** reproduction notebooks (Track A), this repository evaluates the framework across four synthetic–field dataset pairs (**Mobil AVO**, **USGS Alaska Line 31-81**, **Stratton 3D**, and **Volve 3D OBC**, paired with **OpenFWI CurveVel-A** and **SEG/EAGE 3-D Salt**) plus systematic ablations in `nb4` (Track B).

---

## Key Experimental Findings (Track B)

### 1. Multi-Dataset Field Workflow (`nb3_1`–`nb3_4`)

| Notebook | Synthetic + Field Pair | Denoise SNR / MSE (Synth) | Field Denoising ($r$ / Rem. Energy) | 1D Velocity MAE / $R^2$ |
| :--- | :--- | :---: | :---: | :---: |
| **`nb3_1_mobil_openfwi.ipynb`** | OpenFWI + Mobil AVO (2D Marine) | `16.18 dB` / `4.45e-5` | $r = -0.0008$ (`100.82%`)* | `307.0 m/s` / `0.6917` |
| **`nb3_2_alaska_openfwi.ipynb`** | OpenFWI + Alaska 31-81 (2D Land) | `9.67 dB` / `1.59e-4` | $r = 0.5890$ (`65.67%`) | `296.0 m/s` / `0.7141` |
| **`nb3_3_stratton_segsalt.ipynb`** | SEG Salt + Stratton 3D (3D Land) | `4.49 dB` / `1.69e-2` | $r = 0.8243$ (`32.03%`) | `170.9 m/s` / `0.6387` |
| **`nb3_4_volve_segsalt.ipynb`** | SEG Salt + Volve 3D OBC (3D Marine) | `4.69 dB` / `1.69e-2` | $r = 0.7276$ (`47.08%`) | **`137.6 m/s`** / **`0.7423`** |

*\*`nb3_1` trains Stage 2A denoising purely on synthetic OpenFWI gathers, illustrating synthetic-to-field collapse ($r \approx 0$); `nb3_2`–`nb3_4` add 25% field-preservation mixing during Stage 2A to retain field reflections.*

### 2. Ablations & Interpretability (`nb4` on Mobil + OpenFWI)

| Experiment / Task | Baseline / From Scratch | StorSeismic (Pre-Trained) | Key Finding & Geophysical Takeaway |
| :--- | :---: | :---: | :--- |
| **A1: Denoising (10% Labels / 40 Gathers)** | -0.83 dB (Scratch) | **+9.17 dB** (StorSeismic) | **+10.00 dB gain**: Pre-training prevents failure in low-data regimes. |
| **A1: Velocity MAE (10% Labels)** | 388.2 m/s (Scratch) | **315.1 m/s** (StorSeismic) | **73.1 m/s error reduction** using only 40 training gathers. |
| **A2: Partial Layer Freezing ($k=2$)** | 15.05 dB (Full FT, $k=0$) | **16.18 dB** (Frozen, $k=2$) | Freezing 2 layers retains accuracy while protecting backbone features. |
| **B2: Zero-Shot Mobil Trace Interp. (20%)** | -2.71 dB (Linear Interp.) | **+0.09 dB** (StorSeismic) | Outperforms classical linear/cubic interpolation zero-shot on missing field traces. |

---

## Repository Structure

```text
storseismic/
├── nb0_1_data_prep_pretrain.ipynb    # Track A: SNIST pre-training data preparation
├── nb0_2_data_prep_finetune.ipynb    # Track A: SNIST fine-tuning data preparation
├── nb1_pretraining.ipynb             # Track A: Masked trace pre-training (SNIST)
├── nb2_1_finetuning_denoising.ipynb  # Track A: Denoising fine-tuning (SNIST)
├── nb2_2_finetuning_velpred.ipynb    # Track A: Velocity prediction fine-tuning (SNIST)
├── nb3_1_mobil_openfwi.ipynb         # Track B: OpenFWI + Mobil AVO (2D Marine)
├── nb3_2_alaska_openfwi.ipynb        # Track B: OpenFWI + USGS Alaska Line 31-81 (2D Land)
├── nb3_3_stratton_segsalt.ipynb      # Track B: SEG/EAGE 3-D Salt + Stratton 3D (3D Land)
├── nb3_4_volve_segsalt.ipynb         # Track B: SEG/EAGE 3-D Salt + Volve 3D OBC (3D Marine)
├── nb4_storseismic_experiments.ipynb # Track B: Ablations (A1, A2, A3, A5) & analyses (B2, B5)
├── storseismic/                      # Core neural network modules used by Track A
├── data/                             # Input datasets (gitignored)
│   ├── mobil/seismic.segy            # Mobil AVO Line 12 (2D Marine)
│   ├── alaska_31_81.segy             # USGS Alaska Line 31-81 (2D Land)
│   ├── Stratton3D_32bit.sgy          # Stratton 3D (3D Land)
│   ├── volve_3d.segy                 # Volve 3D OBC (3D Marine)
│   ├── openfwi/{data1,model1}.npy    # OpenFWI CurveVel-A gathers & velocity models
│   └── Salt_Model_3D/                # SEG/EAGE 3-D Salt ClassicA SEG-Y & SALTF.ZIP velocity grid
└── results/
    ├── mobil_openfwi_section4/       # nb3_1 checkpoints, history, metrics, and figures
    ├── alaska_openfwi/               # nb3_2 checkpoints, history, metrics, and figures
    ├── stratton_segsalt/             # nb3_3 checkpoints, history, metrics, and figures
    ├── volve_segsalt/                # nb3_4 checkpoints, history, metrics, and figures
    └── nb4_experiments/              # nb4 ablation checkpoints, JSON metrics, and 300-DPI figures
```

---

## Setup & Dependencies

Requires **Python 3.10+** and a CUDA-enabled GPU (tested on NVIDIA RTX / T4 / A100):

```bash
git clone <repository-url>
cd storseismic

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

pip install torch numpy scipy segyio matplotlib jupyter
```

> **Note:** Track A reproduction notebooks (`nb0_1`–`nb2_2`) additionally require `transformers` and `scikit-learn`:
> ```bash
> pip install transformers scikit-learn
> ```

---

## Dataset Acquisition

Place data files under `data/` (excluded from version control):
- **Mobil AVO Viking Graben Line 12:** `data/mobil/seismic.segy`
- **USGS Alaska Line 31-81:** `data/alaska_31_81.segy`
- **Stratton 3D:** `data/Stratton3D_32bit.sgy`
- **Volve 3D OBC:** `data/volve_3d.segy`
- **OpenFWI (CurveVel-A):** `data/openfwi/data1.npy` and `data/openfwi/model1.npy`
- **SEG/EAGE 3-D Salt Model:** `data/Salt_Model_3D/3-D_Salt_Model/ClassicA/salt-a1.segy` and `VEL_GRIDS/SALTF.ZIP`
- **SNIST (Track A only):** Extract raw files into `SNIST/raw/`.

---

## Execution Guide

### Track B: Field Framework & Extended Experiments (Core Contributions)

Track B notebooks use **`RUN_TRAINING = False`** by default to reload cached checkpoints and regenerate all metrics and figures without retraining. Set `RUN_TRAINING = True` on an initial run if regenerating checkpoints locally.

1. **Multi-Dataset Field Workflows (`nb3_1`–`nb3_4`):**
   - **Stage 1:** Self-supervised masked trace pre-training (`BERT_MINI`: $L=4, H=256, A=4, d_{\text{ff}}=1024$) on a 50/50 synthetic–field mix (with inverse-energy balancing for SEG Salt + 3D field pairs).
   - **Stage 2:** Supervised fine-tuning with partial layer freezing ($k=2$) for **Denoising** (MSE) and **1D Velocity Profile Prediction** (L1, sigmoid-bounded in `nb3_3`–`nb3_4`).
   - **Stage 3:** Generates $f-k$ spectra, 2D inverted velocity cross-sections, $V_p$ parity scatter plots, zero-shot dead-trace interpolation, and 16-head attention visualizations.

2. **Ablations & Interpretability (`nb4_storseismic_experiments.ipynb`):**
   - Reuses `nb3_1` checkpoints and evaluates: **A1** (sample efficiency `10%`–`100%`), **A2** (layer freezing $k \in \{0..4\}$), **A3** (pre-training corpus mix), **A5** (model capacity scaling), **B2** (zero-shot dead-trace interpolation), and **B5** (16-head attention dissection, rollout, and layer-4 task drift).
   - Keep `RUN_TRAINING = False` and `FORCE_RETRAIN = False` to load cached results from `results/nb4_experiments/`.

### Track A: Upstream SNIST Reproduction

Run sequentially: `nb0_1_data_prep_pretrain.ipynb` → `nb0_2_data_prep_finetune.ipynb` → `nb1_pretraining.ipynb` → `nb2_1_finetuning_denoising.ipynb` and `nb2_2_finetuning_velpred.ipynb`.

---

## References

- Harsuko, R., & Alkhalifah, T. A. (2022). *StorSeismic: A New Paradigm in Deep Learning for Seismic Processing*. IEEE Transactions on Geoscience and Remote Sensing, 60, 1–15.
- Original Repository: [swag-kaust/storseismic](https://github.com/swag-kaust/storseismic)
