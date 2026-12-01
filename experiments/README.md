# Reproduce the paper

Run the commands from the repository root after `pip install -e .`. The two prepared datasets are in `data/`. The fractional models use conditional Gaussian likelihood with `d` in `[-2, 2]`. All forecast scores use held-out observations.

## Draw the figures from the published-run forecasts

```sh
python -m experiments.manuscript_figures
python -m experiments.plot_m5_relative_improvements --output output/figures/m5_relative_improvements.pdf
```

The first command draws the predictor pulse response (Figure 1), the daily electricity forecasts and CRPS (Figure 5), and CRPS by half-hour (Figure S1). It reads the two automatic models’ 1,536 forecast rows from `results/electricity_forecasts.csv`. The second uses Matias Quiroz’s Figure 3 plotting code with the per-level and overall scores in `results/m5_scores.csv`.

Figures 2 and 4 were typeset in TikZ. To reproduce those panels with a TeX installation, run:

```sh
mkdir -p output/figures
pdflatex -halt-on-error -output-directory=output/figures experiments/figures/validation_windows.tex
pdflatex -halt-on-error -output-directory=output/figures experiments/figures/electricity_order_selection.tex
```

## Refit the M5 comparison

```sh
python -m experiments.m5 --workers 4
python -m experiments.plot_m5_relative_improvements --scores output/m5/m5_scores.csv --output output/figures/m5_relative_improvements.pdf
```

Five methods forecast each of 154 series at 13 origins. Each fit uses 1,095 training days and forecasts 28 days. The reported overall RMSSE and CRPS give equal weight to the 2,002 series–origin scores per method. The runner saves the individual scores and Figure 3 input under `output/m5/`. Completed origins can be reused when inputs and fitting settings match.

## Refit the electricity comparison

```sh
python -m experiments.electricity --workers 4
python -m experiments.manuscript_figures --forecasts output/electricity/forecasts.csv
```

Each of the seven models forecasts 48 half-hours on days 98–113, using the preceding 28 days and the same 32 calendar and trend predictors. `output/electricity/overall_summary.csv` gives Table 3’s RMSSE, CRPS, and 95% coverage. `order_selection.csv` gives the candidate validation scores and one-SE threshold used for Figure 4 (origin 102). Model forecasts and scores at each origin are also saved. The data and predictor-definition tables are descriptive.

The reference runs used Python 3.12, NumPy 2.4.6, SciPy 1.15.3, JAX and jaxlib 0.11.2, StatsForecast 2.1.1, pandas 2.3.3 and Matplotlib 3.10.9. Worker count controls the number of independent evaluations run in parallel.
