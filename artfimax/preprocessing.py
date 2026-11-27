"""Training-only transformations shared by the estimator interface."""

import numpy as np

from .model import validate_data


def validate_series(y, X=None):
    """Accept an optional predictor matrix; never impute missing observations."""
    y = np.asarray(y, dtype=float)
    if X is None:
        X = np.empty((len(y) if y.ndim else 0, 0))
    y, X = validate_data(y, X)
    if not np.isfinite(y.std()) or y.std() <= 0:
        raise ValueError("Require a varying response.")
    return y.copy(), X.copy()


def fit_preprocessing(y, X, standardize=True):
    """Fit centering, scaling and predictor rank screening on these rows only.

    ``standardize=False`` preserves every input column and its original units.
    This is the compatibility path for callers that already preprocess data.
    """
    if not isinstance(standardize, (bool, np.bool_)):
        raise ValueError("standardize must be a boolean.")
    if standardize:
        xmean, xscale = X.mean(axis=0), X.std(axis=0)
        columns = np.flatnonzero(xscale > 1e-10)
        z = (X[:, columns] - xmean[columns]) / xscale[columns]
        keep = []
        for j in range(len(columns)):
            if np.linalg.matrix_rank(z[:, keep + [j]]) > len(keep):
                keep.append(j)
        columns = columns[keep]
        mean, scale = float(y.mean()), float(y.std())
    else:
        columns = np.arange(X.shape[1])
        xmean, xscale = np.zeros(X.shape[1]), np.ones(X.shape[1])
        mean, scale = 0., 1.
        if X.shape[1] and np.linalg.matrix_rank(X) < X.shape[1]:
            raise ValueError("Require full-column-rank X when standardize=False.")
    return dict(y_mean=mean, y_scale=scale, columns=columns,
                X_mean=xmean[columns], X_scale=xscale[columns], n_features=X.shape[1])


def transform_X(X, preprocessing, n):
    """Apply stored columns/scales, requiring the original predictor layout."""
    m = preprocessing['n_features']
    if X is None:
        if m:
            raise ValueError(f"X is required with shape ({n}, {m}).")
        X = np.empty((n, 0))
    X = np.asarray(X, dtype=float)
    if X.shape != (n, m) or not np.isfinite(X).all():
        raise ValueError(f"X must be finite with shape ({n}, {m}).")
    return ((X[:, preprocessing['columns']] - preprocessing['X_mean'])
            / preprocessing['X_scale'])
