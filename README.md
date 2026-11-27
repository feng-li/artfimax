# artφmax

**ARTΦMAX** is the Python implementation accompanying *Probabilistic forecasting with exogenous predictors and tempered fractional dynamics*. It estimates seasonal and nonseasonal ARTFIMA-X models by conditional Gaussian maximum likelihood and produces joint Gaussian forecasts conditional on a supplied future predictor path.

## Install

From the repository root:

```sh
pip install -e .
```

## Fit and forecast

```python
from artfimax import ARTFIMAX, AutoARTFIMAX

model = ARTFIMAX(order=(1, 1), seasonal_order=(0, 0), season_length=7)
model.fit(y, X=X_train)
forecast = model.predict(h=28, X=X_future, level=[80, 95])

auto = AutoARTFIMAX(season_length=7, max_p=2, max_q=2, max_P=1, max_Q=1)
auto.fit(y, X=X_train)
```

`order=(p,q)` specifies the regular AR and MA orders. `seasonal_order=(P,Q)` specifies the seasonal orders. Setting `P=Q=0` gives the nonseasonal model. The fractional exponent and tempering parameter are estimated jointly. Omit `X` for a model without predictors, or use `predictor_mode="dlr"` for regression with ARTFIMA errors.

`AutoARTFIMAX` selects orders by stepwise AIC. The electricity application also evaluates shortlisted orders on rolling validation windows using CRPS and the one-standard-error rule.

The [paper experiments](experiments/README.md) reproduce the M5 and electricity comparisons and figures from the [prepared datasets](data/README.md).
