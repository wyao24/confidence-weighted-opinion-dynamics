# Confidence-Weighted Opinion Dynamics

A research repository for **agent-based opinion dynamics** where each agent carries both a belief and a confidence level, and aggregate market belief is confidence-weighted.

This codebase is organized for quantitative research workflows: mathematical specification, simulation sweeps, diagnostic metrics, and report-linked interpretation.

---

## 1) Research Focus

The central question is how micro-level pairwise interactions produce macro-level behavior such as:

- consensus vs persistent dispersion,
- confidence accumulation vs confidence dissipation,
- sensitivity to update rates and interaction geometry,
- dependence on initial-condition families (bimodal, skewed, outlier, beta-like).

The repository currently combines:

- a confidence-weighted predictive-market-style ABM implementation,
- exploratory notebooks for minimal/variant models,
- report artifacts documenting model development and analysis phases,
- figure outputs from parameter sweeps and targeted experiments.

---

## 2) Mathematical Model (Core ABM)

For each agent \(i = 1,\dots,N\):

- belief/probability \(p_i \in [0,1]\)
- confidence \(c_i \in [0,1]\)

### Aggregate signal

The aggregate belief is the confidence-weighted mean:

\[
 m = \frac{\sum_i c_i p_i}{\sum_i c_i}
\]

with fallback to \(\frac{1}{N}\sum_i p_i\) when \(\sum_i c_i\) is numerically near zero.

### Pair interaction rule

At each step, sample two distinct agents \((i,j)\) uniformly.

1. **Same-side interaction** (both beliefs on same side of \(m\)):
   - confidence increases saturatingly
   - \(c \leftarrow c + \alpha(1-c)\)

2. **Opposite-side interaction**:
   - beliefs move toward each other, with movement damped by confidence
   - \(\Delta p_i = \beta(1-c_i)(p_j-p_i)\), \(\Delta p_j = \beta(1-c_j)(p_i-p_j)\)
   - confidence decays proportionally
   - \(c \leftarrow c(1-\gamma)\)

Parameters:

- \(\alpha\): confidence reinforcement rate,
- \(\beta\): belief adaptation rate,
- \(\gamma\): confidence decay rate.

---

## 3) Recorded Diagnostics

The simulation tracks both trajectory-level and terminal statistics, including:

- \(m_t\): confidence-weighted aggregate belief,
- mean belief and mean confidence,
- average absolute belief step size \(|\Delta p|\),
- fraction of agents below aggregate belief,
- agreement/disagreement event history,
- belief variance \(V_t = \frac{1}{N}\sum_i (p_i - \bar p)^2\),
- max belief gap \(G_t = \max_i p_i - \min_i p_i\).

For decay analysis, log-linear fits are used on \(\log(V_t + \varepsilon)\) to estimate decay slope \(\lambda\), characteristic time \(\tau=-1/\lambda\), and fit quality \(R^2\).

---

## 4) Repository Structure (Research-Oriented)

- `src/three_param_sweep.py`  
  Core model, multi-run harness, and 2D/3D parameter sweeps over \((\alpha,\beta,\gamma)\).

- `notebooks/MinimalModel.ipynb`  
  Minimal-model exploration and epsilon-consensus analysis tooling.

- `notebooks/MinimalModelv2.ipynb`  
  Variant ABM experiments with structured initial-condition generators and plotting/export helpers.

- `notebooks/Prediction_Market_Model.ipynb`  
  Notebook counterpart of predictive-market ABM with ensemble/sweep experimentation.

- `reports/`  
  Project reports and paper-style writeups documenting model evolution and findings:
  - `Math_199_Report.pdf`
  - `minimal_model_research_progress.pdf`
  - `Main_Model.pdf`
  - `Hybrid_Model.pdf`
  - `Paper_Model.pdf`

- `figures/`  
  Output artifacts from sweeps and experiment families (bimodal, skewed, outlier, variance/bound diagnostics, ABM runs).

---

## 5) How to Run the Core Sweep Script

From repo root:

```bash
python src/three_param_sweep.py
```

The default script entrypoint runs a dense 3-parameter grid and plots heatmaps by fixed \(\beta\)-slices for metrics such as terminal variance, terminal confidence, agreement rate, and time-to-\(\varepsilon\)-consensus.

> Note: default values are computationally heavy (`N=1000`, `T=10000`, 10×10×10 grid, multiple runs per cell). For exploratory passes, reduce grid resolution, horizon, and runs-per-cell.

---

## 6) Reproducibility and Quant Workflow Notes

- **Seed handling:** sweep cells and per-run streams are deterministically offset from a base seed.
- **Shared initial states:** within a parameter cell, runs are initialized from shared \((p_0,c_0)\) samples to isolate stochastic path effects.
- **Consensus proxy:** first hitting time where \(V_t\le \varepsilon\) (configurable threshold).
- **Cross-run aggregation:** cell statistics use run averages (`nanmean` safeguards for missing trajectories).

Recommended quantitative workflow:

1. Run coarse global sweep to identify regimes.
2. Refine grid around transition boundaries.
3. Increase replicates for uncertainty estimation.
4. Export to tabular format (as done in notebook workflows) for downstream inference/visualization.

---

## 7) Research Asset Guide by Use Case

- **If you want formal project narrative and writeups:** start in `reports/`.
- **If you want executable model logic:** start in `src/three_param_sweep.py`.
- **If you want exploratory/iterative experiment design:** start in `notebooks/`.
- **If you want visual diagnostics and prior outputs:** inspect `figures/`.

A practical reading order for new quantitative collaborators:

1. `reports/Math_199_Report.pdf`
2. `reports/minimal_model_research_progress.pdf`
3. `reports/Main_Model.pdf`
4. `reports/Hybrid_Model.pdf`
5. `reports/Paper_Model.pdf`
6. `src/three_param_sweep.py`
7. Notebook experiments in `notebooks/`

---

## 8) Suggested Next Extensions

For a stronger research-to-production quantitative pipeline, consider adding:

- explicit `requirements.txt` or `pyproject.toml`,
- experiment config files (YAML/JSON) decoupled from code,
- standardized artifact directories (`outputs/raw`, `outputs/processed`, `figures/final`),
- automated batch runners and CSV/Parquet metric export,
- confidence intervals / bootstrap uncertainty layers on heatmaps,
- unit tests for update operators and invariant checks (`p,c \in [0,1]`).

---

## 9) Citation / Attribution

If you use this repository for research, cite the repository and the relevant report PDF(s) and notebook/script artifacts that produced your figures or tables.
