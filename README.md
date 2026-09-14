# TPHH: A long-term (1901–2023) high-resolution (1/30°) near-surface humidity dataset for the Tibetan Plateau generated via spatial downscaling based on hybrid-structure deep learning

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) [![DOI](https://img.shields.io/badge/DOI-10.5194/essd--18--6763--2026-blue)](https://doi.org/10.5194/essd-18-6763-2026) [![Zenodo](https://img.shields.io/badge/Zenodo-10.5281/zenodo.22690805-blue)](https://doi.org/10.5281/zenodo.22690805)

Official PyTorch implementation and code repository for the TPHH dataset. TPHH provides a monthly 1/30° gridded reconstruction of near-surface air temperature, specific humidity, and surface pressure over the Tibetan Plateau spanning 1901–2023.

> **Paper:** Jin, Z., Chen, Z., You, Q., Liu, Z., Zhang, J., Hu, H., Chen, P., Liu, X., Wang, Z., Wang, K., Lian, S., and Kang, S. (2026). TPHH: A long-term (1901–2023) high-resolution (1/30°) near-surface humidity dataset for the Tibetan Plateau generated via spatial downscaling based on hybrid-structure deep learning. *Earth System Science Data*, 18(9), 6763–6781. https://doi.org/10.5194/essd-18-6763-2026

---

## Repository Structure

The repository is organized into three main directories:

- **stat/** — Pre-computed normalization statistics (mean and standard deviation) for CRU TS variables, TPMFD variables, and digital elevation data, stored as Python pickle files.
- **training and validation/** — Model definition (TibetNet V2), training scripts with 9-fold cross-validation, inference on held-out folds, 1901–1978 reconstruction, and final dataset assembly.
- **data processing and visualization/** — Raw data conversion, WebDataset construction, spatial metrics, Taylor diagrams, trend analysis, station validation, and all publication figure-generation scripts.

## Dataset Description

| Property | Details |
|---|---|
| Output variables | Near-surface air temperature (temp, K), specific humidity (shum, kg/kg), surface pressure (pres, Pa) |
| Input variables | 10 CRU TS v4.08 variables (cld, dtr, frs, pet, pre, tmn, tmp, tmx, vap, wet) + DEM(Optional) |
| Spatial domain | Tibetan Plateau, 25.75 to 41.2 N, 72.04 to 105.65 E |
| Spatial resolution | 0.033 degrees, 464 x 1008 grid cells |
| Temporal coverage | January 1901 to December 2023 (monthly) |
| Training target | TPMFD (Third Pole Meteorological Forcing Dataset) |
| Training period | 1979–2023 |
| Reconstruction period | 1901–1978 |

---

## Requirements

The codebase is built on Python 3.10+ and PyTorch 2.x with CUDA support. Key dependencies:

- torch, timm — deep learning framework & optimizer/scheduler
- webdataset — efficient tar-based streaming data loading
- xarray, rioxarray, rasterio, regionmask — geospatial data I/O
- numpy, scipy, pandas, scikit-learn — numerical computation
- geopandas, shapely, cartopy — vector geometry & map projections
- matplotlib, cftime — visualization & CF-time handling

All training and inference is GPU-accelerated (multi-GPU via torch.nn.DataParallel).

---

## Complete Workflow

The pipeline consists of five sequential stages:

    Stage 1: Raw data conversion to standardized monthly NetCDFs
    Stage 2: Build WebDataset tar shards with 9-fold cross-validation split
    Stage 3: Train TibetNet V2 model on each fold
    Stage 4: Run inference and evaluate on held-out folds + reconstruct 1901-1978
    Stage 5: Assemble final 1901-2023 dataset and generate publication figures

---

## Stage 1: Data Preparation

### 1.1 Source data requirements

The following external datasets are required (not included in this repository):

- **CRU TS v4.08** (monthly, 0.5 deg): Available from the Climatic Research Unit (https://crudata.uea.ac.uk/cru/data/hrg/). Download all 10 variables for 1901–2023.
- **TPMFD** (Third Pole Meteorological Forcing Dataset, monthly, 0.033 deg): The high-resolution target dataset for training supervision (1979–2023). Available from the National Tibetan Plateau Data Center (https://data.tpdc.ac.cn/).
- **NASA DEM**: Digital elevation model covering the Tibetan Plateau.
- **Tibetan Plateau boundary shapefile**: Used for spatial masking during evaluation.
- **CMA station observations** (optional): SURF_CLI_CHN_MON_HOMO/ — used for independent station-level validation.

### 1.2 Convert raw data to standardized monthly NetCDFs

    cd "data processing and visualization"
    python convert_data.py

Reads raw CRU TS NetCDFs, TPMFD monthly files, and the DEM GeoTIFF; reprojects and interpolates all data to the common 464x1008 grid. Outputs: ncdata/cru/, ncdata/tpmfd/, ncdata/dem.nc.

For the 1901–1978 reconstruction, place full-period CRU TS files under ncdata/cru_1901-2023/.

### 1.3 Generate the TP boundary mask

    python create_mask.py

Produces tp_mask.npy (a 464x1008 boolean array).

### 1.4 Compute normalization statistics

    python prepare_data.py --operation calculate_cru
    python prepare_data.py --operation calculate_tpmfd

Calculates per-variable mean and std over 1979–2023. Pre-computed statistics are already provided in stat/.

---

## Stage 2: Build Training Datasets

### 2.1 Build 9-fold WebDataset (1979–2023)

    cd "data processing and visualization"
    python build_dataset.py

This script:
1. Loads all 540 monthly samples (45 years x 12 months)
2. Normalizes CRU and TPMFD variables using stat/ statistics
3. Concatenates DEM as an additional input channel
4. Splits data into 9 folds via GroupKFold (grouped by year, seed 42)
5. Writes WebDataset tar shards to build_dataset/<magic><fold>/

Each fold trains on ~40 years and tests on 5 held-out years.

### 2.2 Build WebDataset for 1901–1978 reconstruction

    python build_testset.py

Prepares input-only WebDataset shards for the 1901–1978 period (936 months).

---

## Stage 3: Model Training

### Model architecture: TibetNet V2

TibetNet V2 is a hybrid deep learning model:

**AFNONet** (Adaptive Fourier Neural Operator Network): A vision-transformer backbone operating in the Fourier domain, adapted from the [OpenCastKit](https://github.com/hfailab/opencastkit) (FourCastNet) architecture. Uses 8x8 patch embedding (projecting to 768-dim), 12 transformer-style blocks, and a bilinear-upsampling decoder head. Each block: LayerNorm -> 2D FFT -> learned complex linear transforms -> IFFT -> LayerNorm -> MLP, with residual connections.

**UNet** (optional): A 5-level encoder-decoder with VGG-style convolutional blocks and skip connections.

Three AFNO block variants are available:

| Variant | Description |
|---|---|
| FFT | Baseline — standard Fourier-domain feature transformation |
| Gate_FFT | Learnable sigmoid gate for adaptive frequency-mode selection |
| Fusion_FFT | Spatial-frequency fusion gate blending Fourier features with residuals |

### Run training

    cd training
    bash train.sh

train.sh loops over 9 folds (kfold-idx 1–9). Per-fold invocation:

    python train_cru_dem_2_tpmfd_V2.py \
        --batch-size 32 \
        --kfold-idx <1-9> \
        --magic "cru_dem_2_tpmfd_3var_grid_norm/" \
        --model-name "cru_2_tpmfd_3var_grid_norm_V2.1/" \
        --BLOCK-TYPE "FFT" \
        --cru-vars cld dtr frs pet pre tmn tmp tmx vap wet \
        --tpmfd-vars temp shum pres \
        --finetune-epochs 0

Key training details:
- Optimizer: AdamW (lr=5e-4, weight decay 0.05, betas=(0.9, 0.95))
- LR schedule: Cosine decay with 5-epoch warmup (timm.scheduler)
- Precision: Mixed-precision training with AMP (torch.amp.GradScaler)
- Loss: Mean Squared Error (MSE)
- Multi-GPU: DataParallel across up to 8 GPUs
- Checkpoints: Best model saved as backbone.pt; latest as pretrain_latest.pt
- Output directory: build_model/tibetnet/<model_name><kfold_idx>/

---

## Stage 4: Inference & Evaluation

### 4.1 Evaluate on 1979–2023 test folds

    cd training
    bash test.sh

For each fold, the script:
1. Loads the trained backbone.pt checkpoint
2. Runs inference on the held-out test WebDataset
3. Applies the TP boundary mask during metric computation
4. De-normalizes outputs and converts units
5. Saves per-sample predictions to compare/y_<idx>.nc and compare/out_<idx>.nc
6. Reports RMSE, R2, MAE, and IOA (Index of Agreement)

Alternative evaluation scripts:
- test_cru_dem_2_tpmfd_4metrics_V2_Mask.py — detailed 4-metric masked evaluation
- test_cru_dem_2_tpmfd_4metrics_V2_Mask_monthly.py — monthly-stratified results
- calc_global_metrics_from_nc.py — global (all-fold) metrics from saved outputs

### 4.2 Reconstruct 1901–1978

    python test_cru_dem_2_tpmfd_1901-1978.py

Runs inference on 1901–1978 inputs using all 9 trained models, producing one NetCDF per fold.

Then compute the ensemble mean:

    cd "data processing and visualization"
    python create_ensemble_mean.py

Averages the 9 fold outputs into reconstructed_1901-1978_ensemble_mean_<model_name>.nc.

---

## Stage 5: Assemble Final Dataset & Generate Figures

### 5.1 Assemble the complete 1901–2023 dataset

    cd training
    python generate_1901-2023-output_and_1979-2023-metrics.py

Produces three outputs:
1. **TPHH_9folds_metrics_1979_2023.csv** — per-fold RMSE/R2/MAE/IOA table
2. **TPHH_monthly_output_and_tpmfd_maps_1979_2023.nc** — 1979–2023 predictions & targets
3. **TPHH_1901_2023.nc** — the final 1901–2023 TPHH dataset (main product)

### 5.2 Out-of-fold stitching (standalone)

    cd "data processing and visualization"
    python 1979-2023-OOF.py

Independently stitches the 9-fold compare/out_*.nc files into a time-ordered NetCDF.

### 5.3 Generate publication figures

All visualization scripts run from data processing and visualization/:

**Validation & comparison:**

    python spatial_metrics.py          # Per-pixel RMSE/R2/MAE/IOA maps
    python taylor_diagram*.py          # Taylor diagrams (multi-product comparison)
    python scatter_validation.py       # Predicted vs. observed scatter plots
    python timeseries_validation.py    # Station-level time series (CMA observations)

**Trend & change analysis:**

    python plot_trend_stippling_30yr.py       # 30-year sliding window trend maps
    python plot_metrics_30yr_windows.py       # 30-year window metrics panels
    python calc_pettitt.py                    # Pettitt mutation test

**Overview figures:**

    python fig_01_study_area.py        # Study area map
    python vis1901-2023.py             # 1901–2023 climatology

Most subdirectories contain combine_png.py or sup_figs.py scripts that assemble multi-panel figures for the manuscript.

---

## Key Design Decisions

### 9-fold cross-validation

The 45-year training period (1979–2023) is partitioned into 9 folds, each holding out 5 years. This yields out-of-sample predictions for the entire period. The fold assignment is deterministic (GroupKFold, seed 42) and encoded in fold_years_map in the assembly scripts.

### WebDataset format

WebDataset stores samples as tar archives (up to 100 per shard), enabling efficient streaming and shuffling without loading the full dataset into memory.

### Coordinate & unit conventions

- **Latitude**: stored descending (41.2 N to 25.75 N); reversed via [::-1] when ascending is needed.
- **Temperature**: K in model output; converted to C (-273.15) for visualization and station validation.
- **Specific humidity**: kg/kg in model output; converted to g/kg (x1000) for visualization.
- **Pressure**: Pa in model output; converted to hPa (/100) only for external product comparisons.
- **Time**: all NetCDF time coordinates aligned to month-start (MS frequency) for safe concatenation.

---

## Reproducibility

- Random seeds are fixed throughout (Python 42, NumPy 42, PyTorch 42)
- The 9-fold split is deterministic and hardcoded in assembly scripts
- Pre-computed normalization statistics are provided in stat/
- cudnn.benchmark = True for performance; mixed-precision results may have minor hardware-dependent variation

---

## Data Availability

| Dataset | Source |
|---|---|
| CRU TS v4.08 | https://crudata.uea.ac.uk/cru/data/hrg/ |
| TPMFD | https://data.tpdc.ac.cn/ |
| NASA DEM | https://earthdata.nasa.gov/ |
| CMA Station Data | http://data.cma.cn/ |

The final TPHH dataset (1901–2023) is publicly available at Zenodo: https://doi.org/10.5281/zenodo.22690805

---

## Acknowledgments

This project builds upon the [OpenCastKit](https://github.com/hfailab/opencastkit) codebase developed by HFAiLab. The model architecture (`AFNONet`), training utilities (`utils/params.py`, `utils/tools.py`), and training pipeline (`train_cru_dem_2_tpmfd_V2.py`) are adapted from OpenCastKit. We thank the OpenCastKit authors for making their implementation publicly available.

## Citation

If you use this code or the TPHH dataset, please cite:

> Jin, Z., Chen, Z., You, Q., Liu, Z., Zhang, J., Hu, H., Chen, P., Liu, X., Wang, Z., Wang, K., Lian, S., and Kang, S. (2026). TPHH: A long-term (1901–2023) high-resolution (1/30°) near-surface humidity dataset for the Tibetan Plateau generated via spatial downscaling based on hybrid-structure deep learning. *Earth System Science Data*, 18(9), 6763–6781. https://doi.org/10.5194/essd-18-6763-2026

BibTeX:

```bibtex
@article{jin2026tphh,
  title={TPHH: A long-term (1901--2023) high-resolution (1/30°) near-surface humidity dataset for the Tibetan Plateau generated via spatial downscaling based on hybrid-structure deep learning},
  author={Jin, Zheng and Chen, Zezhou and You, Qinglong and Liu, Zhaoxiang and Zhang, Jintao and Hu, Huan and Chen, Ping and Liu, Xiang and Wang, Zipeng and Wang, Kai and Lian, Shiguo and Kang, Shichang},
  journal={Earth System Science Data},
  volume={18},
  number={9},
  pages={6763--6781},
  doi={10.5194/essd-18-6763-2026},
  url={https://essd.copernicus.org/articles/18/6763/2026/},
  year={2026},
  publisher={G{\"o}ttingen, Germany}
}
```

---

## License

This project is licensed under the MIT License — see LICENSE for details.
