"""Render the README trajectory-first illustration.

Generates a two-panel figure showing how every metric in a plotsim run
reads from the same archetype-driven trajectory:

  - Top panel: the underlying trajectory position (0 -> 1) over 24
    months for a single "growth" customer.
  - Bottom panel: four metrics on the same x-axis, each normalized to
    [0, 1] for shape comparison. Positive-polarity metrics
    (engagement, mrr) track the trajectory rising; negative-polarity
    metrics (support_tickets, churn_risk) track its inverse.

Outputs (both rendered each run):
  - ``docs/site/assets/trajectory-first.png`` — light theme
  - ``docs/site/assets/trajectory-first-dark.png`` — dark theme

The README references both via raw.githubusercontent.com inside a
``<picture>`` block so GitHub swaps based on the viewer's color scheme.

Re-run after any change that affects engine output:
    python examples/render_trajectory_plot.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plotsim import create
from plotsim.tables import generate_tables_with_state


ASSETS_DIR = Path(__file__).resolve().parent.parent / "docs" / "site" / "assets"
LIGHT_OUTPUT = ASSETS_DIR / "trajectory-first.png"
DARK_OUTPUT = ASSETS_DIR / "trajectory-first-dark.png"

# Picked so the curve has clear early/middle/late phases at README width.
# Seed 11 / entity 1 produces the cleanest "all four metrics track the
# trajectory" visual across a 0..50 seed sweep — see the script's git
# history for the criteria. Re-tune if the engine output drifts.
SEED = 11
ENTITY_INDEX = 1


LIGHT_PALETTE = {
    "bg": "white",
    "fg": "#1f2a44",
    "trajectory": "#1f2a44",
    "engagement": "#2e7dd7",
    "mrr": "#27a59b",
    "support_tickets": "#e0833b",
    "churn_risk": "#c9466b",
    "grid_alpha": 0.4,
    "fill_alpha": 0.08,
}

# Tuned for GitHub's dark canvas (#0d1117) — the chart background uses the
# same canvas so the image edge dissolves into the page rather than sitting
# in a bright rectangle. Metric hues are shifted lighter for contrast.
DARK_PALETTE = {
    "bg": "#0d1117",
    "fg": "#e6edf3",
    "trajectory": "#e6edf3",
    "engagement": "#79b8ff",
    "mrr": "#56d4c8",
    "support_tickets": "#ffab70",
    "churn_risk": "#ff7b9c",
    "grid_alpha": 0.25,
    "fill_alpha": 0.18,
}


def render(period_labels, trajectory, rows, palette, output_path: Path) -> None:
    fig, (ax_top, ax_bot) = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(11, 5.6),
        gridspec_kw={"height_ratios": [1, 2]},
        sharex=True,
    )

    bg = palette["bg"]
    fg = palette["fg"]
    fig.patch.set_facecolor(bg)

    # --- Top panel: the trajectory itself --------------------------------
    ax_top.set_facecolor(bg)
    ax_top.plot(
        period_labels,
        trajectory,
        color=palette["trajectory"],
        linewidth=2.2,
        marker="o",
        markersize=4,
    )
    ax_top.fill_between(
        period_labels,
        0,
        trajectory,
        color=palette["trajectory"],
        alpha=palette["fill_alpha"],
    )
    ax_top.set_ylabel("Trajectory\nposition", fontsize=10, color=fg)
    ax_top.set_ylim(-0.05, 1.05)
    ax_top.set_yticks([0.0, 0.5, 1.0])
    ax_top.grid(axis="y", linestyle=":", alpha=palette["grid_alpha"], color=fg)
    ax_top.set_title(
        "One trajectory drives every metric",
        fontsize=13,
        fontweight="semibold",
        pad=12,
        color=fg,
    )

    # --- Bottom panel: four metrics, normalized for shape comparison ----
    ax_bot.set_facecolor(bg)
    metric_specs = [
        ("engagement", palette["engagement"], "engagement (positive)"),
        ("mrr", palette["mrr"], "mrr (positive)"),
        ("support_tickets", palette["support_tickets"], "support_tickets (negative)"),
        ("churn_risk", palette["churn_risk"], "churn_risk (negative)"),
    ]
    for metric, color, label in metric_specs:
        values = rows[metric].to_numpy(dtype=float)
        vmin, vmax = values.min(), values.max()
        normalized = (values - vmin) / (vmax - vmin) if vmax > vmin else values * 0
        ax_bot.plot(
            period_labels,
            normalized,
            color=color,
            linewidth=1.8,
            marker="o",
            markersize=3.5,
            label=label,
        )

    ax_bot.set_ylabel("Metric value\n(min-max normalized)", fontsize=10, color=fg)
    ax_bot.set_xlabel("Month", fontsize=10, color=fg)
    ax_bot.set_ylim(-0.05, 1.05)
    ax_bot.set_yticks([0.0, 0.5, 1.0])
    ax_bot.grid(axis="y", linestyle=":", alpha=palette["grid_alpha"], color=fg)
    legend = ax_bot.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        fontsize=9,
    )
    for text in legend.get_texts():
        text.set_color(fg)

    # Sparser x labels — every 3 months. Restyle spines + tick labels for theme.
    for ax in (ax_top, ax_bot):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for spine_name in ("left", "bottom"):
            ax.spines[spine_name].set_color(fg)
        ax.tick_params(axis="x", which="both", length=0, colors=fg)
        ax.tick_params(axis="y", colors=fg)
    visible = [lbl if i % 3 == 0 else "" for i, lbl in enumerate(period_labels)]
    ax_bot.set_xticks(range(len(period_labels)))
    ax_bot.set_xticklabels(visible, rotation=0, fontsize=9)

    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=128, bbox_inches="tight", facecolor=bg)
    plt.close(fig)
    print(f"Wrote {output_path}  ({output_path.stat().st_size // 1024} KB)")


def main() -> None:
    config = create(
        about="SaaS customers",
        unit="customer",
        window=("2023-01", "2024-12", "monthly"),
        metrics=[
            {"name": "engagement", "type": "score", "polarity": "positive"},
            {"name": "mrr", "type": "amount", "polarity": "positive", "range": [200, 5000]},
            {"name": "support_tickets", "type": "count", "polarity": "negative"},
            {"name": "churn_risk", "type": "score", "polarity": "negative"},
        ],
        segments=[
            {"name": "growth_co", "count": 3, "archetype": "growth"},
        ],
        seed=SEED,
    )

    rng = np.random.default_rng(config.seed)
    tables, gen_state = generate_tables_with_state(config, rng)

    entity_id = sorted(gen_state.trajectories.keys())[ENTITY_INDEX]
    trajectory = gen_state.trajectories[entity_id]

    fct = tables["fct_customer"]
    customer_col = "customer_id"
    target_customer = sorted(fct[customer_col].unique())[ENTITY_INDEX]
    rows = fct[fct[customer_col] == target_customer].sort_values("date_key").reset_index(drop=True)
    period_labels = [f"{str(k)[:4]}-{str(k)[4:6]}" for k in rows["date_key"].tolist()]

    render(period_labels, trajectory, rows, LIGHT_PALETTE, LIGHT_OUTPUT)
    render(period_labels, trajectory, rows, DARK_PALETTE, DARK_OUTPUT)


if __name__ == "__main__":
    main()
