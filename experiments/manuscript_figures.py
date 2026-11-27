"""Generate manuscript Figures 1, 5 and S1 from known predictors and Gaussian forecasts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.signal import lfilter

from artfimax.model import filter_coefficients, physical_polynomials
from artfimax.scoring import gaussian_crps

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREEN, GREY = "#2166ac", "#d95f02", "#148575", "#65717d"
plt.rcParams.update({
    "font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif",
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .7, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# Match the typography of the M5 relative-improvements figure for these panels.
COMPARISON_STYLE = {
    "font.family": "DejaVu Sans", "font.weight": "normal",
    "axes.labelweight": "normal", "axes.titleweight": "normal",
    "mathtext.fontset": "dejavusans",
    "axes.titlesize": 9, "axes.labelsize": 8.8,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 9,
}
TEXT_WIDTH = 15.6 / 2.54  # inches, matching the manuscript's full text width


def save(fig, path):
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def theta(**updates):
    result = dict(phi=np.array([.3]), psi=np.array([]), Phi=np.array([]),
                  Theta=np.array([]), s=7, d=.35, **{"lambda": .04},
                  beta=np.array([1.]), sigma_eps=.35)
    result.update(updates)
    return result


def response(parameters, length):
    pulse = np.eye(1, length).ravel()
    coefficients = filter_coefficients(parameters, length - 1)
    result = lfilter([parameters["beta"][0]], coefficients, pulse)
    # Independent inverse-fractional recurrence, then inverse AR filtering.
    fractional = np.ones(length)
    for k in range(1, length):
        fractional[k] = (np.exp(-parameters["lambda"]) *
                         (k - 1 + parameters["d"]) / k * fractional[k-1])
    ar, _ = physical_polynomials(parameters)
    expected = parameters["beta"][0] * lfilter([1.], ar, fractional)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-13)
    return result


@plt.rc_context(COMPARISON_STYLE)
def predictor_response(out):
    length = 43
    lag = np.arange(length)
    direct = np.eye(1, length).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.0), sharey=True,
                             layout="constrained")
    for ax in axes:
        ax.axhline(0, color=".85", lw=.6)
        ax.plot(lag, direct, ":", color=".25", marker="s", markevery=7,
                markersize=3.2, markerfacecolor="white", markeredgewidth=.8,
                label="ARTFIMA-X (DLR)", lw=1.2)
        ax.set(xlabel="Lag", xlim=(-.6, 42.6),
               xticks=np.arange(0, 43, 7), ylim=(-.025, 1.06))
    axes[0].set(ylabel="Model-implied response", title="(a) Effect of tempering")
    for lam, color, style, marker in [(.04, BLUE, "-", "o"), (.25, ORANGE, "--", "^")]:
        values = response(theta(**{"lambda": lam}), length)
        axes[0].plot(lag, values, color=color, linestyle=style, marker=marker,
                     markevery=7, markersize=3.5, markerfacecolor="white",
                     markeredgewidth=.9, label=rf"ARTFIMA-X ($\lambda={lam}$)")
    axes[1].set(title="(b) Seasonal propagation")
    for p, color, style, marker, label in [(0, BLUE, "-", "o", r"ARTFIMA-X ($P=0$)"),
                                          (1, GREEN, "-.", "D", r"ARTFIMA-X ($P=1$, $s=7$)")]:
        values = response(theta(Phi=np.array([.45]) if p else np.array([])), length)
        axes[1].plot(lag, values, color=color, linestyle=style, marker=marker,
                     markevery=7, markersize=3.5, markerfacecolor="white",
                     markeredgewidth=.9, label=label)
    for ax in axes:
        ax.legend(loc="upper right", frameon=False, handlelength=2.4)
    save(fig, out / "artfimax_predictor_response.pdf")


@plt.rc_context(COMPARISON_STYLE)
def electricity_examples(forecasts, out):
    """Plot the two automatic forecasts on each of the 16 matched evaluation days."""
    baseline, proposed = "AutoARIMA-X (DLR)", "AutoARTFIMA-X (one-SE)"
    actual_color, thin_width = "#777777", .8
    specifications = [(baseline, ORANGE, "-", thin_width), (proposed, BLUE, "-.", thin_width)]
    origins = np.arange(98, 114)
    frame = pd.read_csv(forecasts, float_precision="round_trip")
    frame = frame[frame.model.isin([baseline, proposed])]
    points = frame.set_index(["model", "origin", "horizon"]).sort_index()
    expected = pd.MultiIndex.from_product([[baseline, proposed], origins, range(1,49)],
                                          names=points.index.names).sort_values()
    if not points.index.equals(expected):
        raise ValueError("Expected two models with 48 half-hours on every evaluation day (98–113).")
    if not points.loc[baseline, "actual"].equals(points.loc[proposed, "actual"]):
        raise ValueError("The forecasts must be scored against the same demand observations.")
    if points.groupby("origin").nonwork.nunique(dropna=False).ne(1).any() or not points.nonwork.isin([False, True]).all():
        raise ValueError("Each day must have one workday classification.")
    points["crps"] = gaussian_crps(points.actual, points["mean"], points.sd)
    daily = points.crps.groupby(["origin", "model"]).mean().unstack()
    profile = points.crps.groupby(["horizon", "model"]).mean().unstack()
    nonworking = points.nonwork.groupby("origin").first()

    fig, (ax_demand, ax_daily) = plt.subplots(
        2, 1, sharex=True, figsize=(TEXT_WIDTH, 4.1), layout="constrained",
        gridspec_kw={"height_ratios": [1.5, 1.], "hspace": .10})
    supplement, ax_hour = plt.subplots(figsize=(TEXT_WIDTH, 2.65), layout="constrained")
    for ax in (ax_demand, ax_daily, ax_hour):
        ax.set_axisbelow(True)
        ax.grid(axis="y", which="major", color=".92", lw=.5, linestyle="-")
    model_handles = [Line2D([], [], color=color, ls=style, lw=linewidth, label=label)
                     for label, color, style, linewidth in reversed(specifications)]
    # Matplotlib fills columns first. Put demand and the one-SE forecast on the first row.
    handles = [Line2D([], [], color=actual_color, lw=thin_width, label="Observed demand"),
               model_handles[1], model_handles[0], Patch(facecolor=".85", alpha=.55, label="Non-workday")]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False)

    # Keep the original dates as data keys. Display day 1 at the first rolling origin.
    days = np.arange(1, len(origins) + 1)
    for day, origin in zip(days, origins):
        if nonworking.loc[origin]:
            for ax in (ax_demand, ax_daily):
                ax.axvspan(day-.5, day+.5, color=".85", alpha=.55, lw=0, zorder=0)
        t = day-.5+(np.arange(48)+.5)/48
        # Each saved path is a separate one-day forecast, refitted at its origin.
        ax_demand.plot(t, points.loc[(baseline, origin), "actual"], color=actual_color,
                       ls="-", lw=thin_width, zorder=1)
        for model, color, style, linewidth in specifications:
            ax_demand.plot(t, points.loc[(model, origin), "mean"], color=color, ls=style,
                           lw=linewidth, zorder=3 if model == proposed else 2)
    ax_demand.set(title="(a) Observed and forecast demand", ylabel="Electricity demand")
    ax_demand.tick_params(axis="x", bottom=False, labelbottom=False)

    for model, color, style, linewidth in specifications:
        ax_daily.plot(days, daily.loc[origins, model], color=color, ls=style,
                      lw=linewidth, zorder=3 if model == proposed else 2)
        p = profile[model]
        ax_hour.plot(p.index, p.values, color=color, ls=style, lw=linewidth,
                     zorder=3 if model == proposed else 2)
    ax_daily.set_yscale("log", base=10)
    ax_daily.set(title="(b) Mean CRPS by forecast day", ylabel="Mean CRPS",
                 xlabel="Forecast day", xticks=days, xlim=(.5, len(days)+.5), ylim=(40, 500))
    ax_daily.set_yticks([50, 100, 200, 300], labels=["50", "100", "200", "300"])
    ax_daily.minorticks_off()
    ax_hour.set(ylabel="Mean CRPS", xlabel="Half-hour of day",
                xticks=[1, 12, 24, 36, 48], xlim=(1, 48), yticks=[0, 50, 100, 150], ylim=(0, None))
    supplement.legend(handles=model_handles, loc="outside upper center", ncols=2, frameon=False)
    save(fig, out / "electricity_forecast_examples.pdf")
    save(supplement, out / "electricity_crps_by_half_hour.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts", type=Path,
                        default=ROOT / "experiments/results/electricity_forecasts.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "output/figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    predictor_response(args.out)
    electricity_examples(args.forecasts, args.out)


if __name__ == "__main__":
    main()
