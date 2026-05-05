# Test4 Submission Package

This folder contains the highest-accuracy `test4.py` version and all key artifacts needed to reproduce the same training workflow on another device.

## Included Files

- `test4.py`  
  Main training script for the Test4 feature set and XGBoost model.
- `model_test4.pkl`  
  Trained model produced by `test4.py`.
- `requirements.txt`  
  Python package requirements for this version (including `geopandas` used by zone loading).
- `extra/`  
  Extra geospatial support files used by `test4.py` (`extra/taxi_zones/...`).

## Expected Project Data Layout

`test4.py` expects these files relative to this `submission` folder:

- `data/train.parquet`
- `data/dev.parquet`
- `extra/taxi_zones/taxi_zones/taxi_zones.shp` (and companion files)

If `data/` is not present, copy it from the main project before running.

## Setup on Another Device

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure `data/` and required `extra/taxi_zones` shapefile files exist.
4. Run training:

```bash
python test4.py
```

The script prints train/dev counts, training time, and Dev MAE, then saves `model_test4.pkl`.

## Notes

- This package focuses on the Test4 training pipeline and trained artifact.
- Existing baseline submission interface (`predict.py` + `model.pkl`) is not included here because this folder is dedicated to the Test4 model variant.
