# Inventory

## Important Files Found

- Source code:
  - `src/three_param_sweep.py` (renamed from `3paramsweep.py`)
- Notebooks:
  - `notebooks/MinimalModel.ipynb`
  - `notebooks/MinimalModelv2.ipynb`
  - `notebooks/Prediction_Market_Model.ipynb`
- Reports and project documents:
  - `reports/Math_199_Report.pdf`
  - `reports/minimal_model_research_progress.pdf`
  - `reports/Hybrid_Model.pdf`
  - `reports/Main_Model.pdf`
  - `reports/Paper_Model.pdf`
- Figures and output artifacts:
  - `figures/1pct_outlier_results.pdf`
  - `figures/25pct_outlier_results.pdf`
  - `figures/abm_results_5run_70_30.pdf`
  - `figures/abm_results_10run_70_30.pdf`
  - `figures/beta(.3,.7)_results.pdf`
  - `figures/skew_bimodal_results.pdf`
  - `figures/skewed_bimodal_results.pdf`
  - `figures/sym_bimodal_results.pdf`
  - `figures/Temp_0,_1_results.pdf`
  - `figures/Temp_outlier1_results.pdf`
  - `figures/Temp_outlier25_results.pdf`
  - `figures/S_dissipation_check_B(.5,.5).pdf`
  - `figures/log-decay_tildaS_n.png`
  - `figures/refined_bound_comparison.png`
  - `figures/skewed_bimodal_bounds.png`
  - `figures/sym_bimodal_bounds.png`
  - `figures/S_dissipation_check.png`

## Files Moved

- Moved code into `src/`
- Moved notebooks into `notebooks/`
- Moved report and paper-style PDFs into `reports/`
- Moved result PDFs and PNG plot outputs into `figures/`
- Removed `desktop.ini` as Windows system junk

## Files Left Ambiguous

- `figures/S_dissipation_check_B(.5,.5).pdf`
  - Placed in `figures/` because it reads like an output artifact, but it may deserve a different home if it functions as a writeup appendix
- All `_results.pdf` files
  - Placed in `figures/` for this first pass, but some may later be better split into an `outputs/` or experiment-specific folder

## Possible Duplicates Or Overlapping Files

- `notebooks/MinimalModel.ipynb` and `notebooks/MinimalModelv2.ipynb`
  - Likely related versions of the same notebook lineage
- `figures/skew_bimodal_results.pdf` and `figures/skewed_bimodal_results.pdf`
  - Similar naming suggests possible duplication or separate runs with inconsistent naming

## Recommended Next Cleanup Steps

- Inspect the two `MinimalModel` notebooks and decide whether to consolidate or retain version history
- Standardize naming for generated outputs once the important artifacts are identified
- Add a short methods summary describing how `src/three_param_sweep.py` relates to the notebooks
- If more outputs accumulate, consider adding a dedicated `outputs/` folder separate from curated figures
