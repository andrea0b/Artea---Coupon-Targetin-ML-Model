"""plotting.py — Artea targeting analysis: reusable chart functions."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def coupon_lift_bars(df, group_col, ax, title):
    """Grouped bar chart: mean revenue by coupon status per segment group."""
    grp = (
        df.groupby([group_col, "test_coupon"], observed=True)["revenue_after"]
        .mean()
        .unstack()
    )
    grp.columns = ["No Coupon", "Coupon"]
    grp["Lift"] = grp["Coupon"] - grp["No Coupon"]

    x, w = np.arange(len(grp)), 0.35
    ax.bar(x - w / 2, grp["No Coupon"], w, label="No Coupon", color="#4C72B0")
    ax.bar(x + w / 2, grp["Coupon"],    w, label="Coupon",    color="#DD8452")

    for i, (_, row) in enumerate(grp.iterrows()):
        ypos = max(row["No Coupon"], row["Coupon"]) + 0.5
        ax.annotate(
            f"{row['Lift']:+.1f}",
            xy=(x[i], ypos),
            ha="center", fontsize=8,
            color="#2ecc71" if row["Lift"] > 0 else "#e74c3c",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(grp.index, rotation=30, ha="right")
    ax.set_title(title)
    ax.legend(fontsize=8)


def plot_segment_grid(df):
    """2×3 grid of revenue lift bar charts for key categorical/binary segments."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    coupon_lift_bars(df, "minority",      axes[0, 0], "Minority Status")
    coupon_lift_bars(df, "non_male",      axes[0, 1], "Gender (non-male=1)")
    coupon_lift_bars(df, "channel_acq",   axes[0, 2], "Acquisition Channel")
    coupon_lift_bars(df, "shopping_cart", axes[1, 0], "Shopping Cart")
    axes[1, 1].set_visible(False)
    axes[1, 2].set_visible(False)
    plt.suptitle(
        "Revenue: Coupon vs No Coupon by Segment  (annotation = lift)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    return fig


def plot_correlation_matrix(df, cols, title="Correlation Matrix"):
    """Lower-triangle heatmap of pairwise Pearson correlations.

    Parameters
    ----------
    cols : list of column names to include
    """
    corr = df[cols].corr().round(2)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # hide upper triangle
    fig, ax = plt.subplots(figsize=(max(6, len(cols) * 0.85), max(5, len(cols) * 0.75)))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, linewidths=0.4, ax=ax, annot_kws={"fontsize": 8},
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    return fig


def plot_quantile_effects(df, col_label_pairs):
    """Line chart of avg revenue by quintile for continuous variables.

    Parameters
    ----------
    col_label_pairs : list of (col_name, display_label) tuples
    """
    n = len(col_label_pairs)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (col, label) in zip(axes, col_label_pairs):
        bins = pd.qcut(df[col], q=5, duplicates="drop")
        grp = (
            df.groupby([bins, "test_coupon"], observed=True)["revenue_after"]
            .mean()
            .unstack()
        )
        grp.columns = ["No Coupon", "Coupon"]
        # Replace interval index with readable Q1..Qn labels before plotting
        grp.index = [f"Q{i + 1}" for i in range(len(grp))]
        grp.plot(ax=ax, marker="o")
        ax.set_title(label)
        ax.set_xlabel("Quintile")
        ax.set_ylabel("Avg Revenue")
        ax.tick_params(axis="x", rotation=45)

    plt.suptitle(
        "Revenue by Quintile — Coupon vs No Coupon",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    return fig


def plot_interaction_coefs(int_coefs, title="Coupon Effect Modifiers — Final Model"):
    """Horizontal bar chart of coupon×feature interaction coefficients.

    Parameters
    ----------
    int_coefs : pd.Series  (index = feature names, values = coefficients)
    """
    colors = ["#2ecc71" if c > 0 else "#e74c3c" for c in int_coefs]
    fig, ax = plt.subplots(figsize=(8, max(3, len(int_coefs) * 0.6)))
    int_coefs.plot(kind="barh", ax=ax, color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Interaction coefficient (coupon × feature)")
    ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_lift_comparison(lift_tgt, lift_ntgt, lift_all, title="Revenue Lift: Targeted vs Non-targeted vs Blanket"):
    """Bar chart comparing empirical revenue lift across targeting strategies."""
    lift_comp = pd.Series(
        {"Targeted": lift_tgt, "Non-targeted": lift_ntgt, "Blanket (all)": lift_all}
    )
    colors = ["#2ecc71" if v > 0 else "#e74c3c" for v in lift_comp]
    fig, ax = plt.subplots(figsize=(6, 4))
    lift_comp.plot(kind="bar", ax=ax, color=colors, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Empirical Revenue Lift ($)")
    ax.set_title(title)
    ax.set_xticklabels(lift_comp.index, rotation=0)
    for bar, val in zip(ax.patches, lift_comp):
        ax.annotate(
            f"${val:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4), textcoords="offset points",
            ha="center", fontsize=10,
        )
    plt.tight_layout()
    return fig


def plot_covariate_lift(df):
    """Horizontal bar chart: empirical coupon revenue lift per subgroup across all covariates.

    Covers binary flags, acquisition channel, and quantile bins (purch/spend/weeks/browse).
    """
    rows = []

    def _lift(sub):
        return (sub[sub['test_coupon'] == 1]['revenue_after'].mean()
                - sub[sub['test_coupon'] == 0]['revenue_after'].mean())

    # Binary covariates
    for col, lbl in [('minority', 'Minority'), ('non_male', 'Non-Male'),
                     ('shopping_cart', 'Shopping Cart')]:
        if col not in df.columns:
            continue
        for val in [0, 1]:
            sub = df[df[col] == val]
            rows.append({'Feature': f'{lbl}={val}', 'Lift': _lift(sub)})

    # Acquisition channel
    if 'channel_acq' in df.columns:
        for val in sorted(df['channel_acq'].unique()):
            sub = df[df['channel_acq'] == val]
            rows.append({'Feature': f'Channel={val}', 'Lift': _lift(sub)})

    # Quantile bins
    for col, lbl in [('purch_bin', 'Purchases'), ('spend_bin', 'Spend'),
                     ('weeks_bin', 'Weeks Since Visit'), ('browse_bin', 'Browse Mins')]:
        if col not in df.columns:
            continue
        for val in sorted(df[col].unique()):
            sub = df[df[col] == val]
            rows.append({'Feature': f'{lbl} {val}', 'Lift': _lift(sub)})

    df_lift = pd.DataFrame(rows).sort_values('Lift').reset_index(drop=True)
    colors  = ['#2ecc71' if v > 0 else '#e74c3c' for v in df_lift['Lift']]

    fig, ax = plt.subplots(figsize=(9, max(5, len(df_lift) * 0.45)))
    bars = ax.barh(df_lift['Feature'], df_lift['Lift'],
                   color=colors, edgecolor='black', linewidth=0.4)
    ax.axvline(0, color='black', linewidth=0.8)
    for bar, val in zip(bars, df_lift['Lift']):
        ax.annotate(
            f'{val:+.2f}',
            xy=(val, bar.get_y() + bar.get_height() / 2),
            xytext=(3 if val >= 0 else -3, 0), textcoords='offset points',
            ha='left' if val >= 0 else 'right', va='center', fontsize=7,
        )
    ax.set_xlabel('Revenue Lift — Coupon vs No Coupon ($)')
    ax.set_title('Coupon Lift by Covariate Subgroup', fontsize=12, fontweight='bold')
    plt.tight_layout()
    return fig


def plot_qini_curves(qini_A, qini_B):
    """Plot Qini curves for two models on a single axis.

    Parameters
    ----------
    qini_A, qini_B : dicts with keys 'pct', 'cum_gain', 'qini_coef', 'label'
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for q, c in [(qini_A, '#4C72B0'), (qini_B, '#DD8452')]:
        ax.plot(q['pct'], q['cum_gain'], color=c,
                label=f"{q['label']} (Qini={q['qini_coef']:.2f})")
    # random baseline
    ax.plot([0, 1], [0, qini_A['cum_gain'].iloc[-1]], '--', color='grey',
            label='Random', linewidth=0.8)
    ax.set_xlabel('Fraction of customers targeted (ranked by predicted uplift)')
    ax.set_ylabel('Cumulative incremental revenue ($)')
    ax.set_title('Qini Curves — Model Comparison', fontsize=12, fontweight='bold')
    ax.legend()
    ax.axhline(0, color='black', linewidth=0.5)
    plt.tight_layout()
    return fig


def plot_uplift_deciles(dec_A, dec_B):
    """Side-by-side bar chart of empirical uplift per decile for two models.

    Parameters
    ----------
    dec_A, dec_B : pd.Series indexed by decile 1..10, values = empirical lift
    """
    x, w = np.arange(1, 11), 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w/2, dec_A.values, w, label='Model A (raw)',
           color='#4C72B0', edgecolor='black', linewidth=0.4)
    ax.bar(x + w/2, dec_B.values, w, label='Model B (engineered)',
           color='#DD8452', edgecolor='black', linewidth=0.4)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f'D{i}' for i in x])
    ax.set_xlabel('Decile of predicted uplift (D1 = highest)')
    ax.set_ylabel('Empirical revenue lift ($)')
    ax.set_title('Uplift by Decile — Model Comparison', fontsize=12, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    return fig


def plot_model_comparison(res_A, res_B):
    """Side-by-side bar chart comparing Model A vs Model B lift metrics.

    Parameters
    ----------
    res_A, res_B : dicts with keys 'lift_tgt', 'lift_ntgt', 'lift_all'
    """
    metrics = ["Targeted", "Non-targeted", "Blanket"]
    vals_A  = [res_A["lift_tgt"], res_A["lift_ntgt"], res_A["lift_all"]]
    vals_B  = [res_B["lift_tgt"], res_B["lift_ntgt"], res_B["lift_all"]]
    x, w = np.arange(len(metrics)), 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    bars_A = ax.bar(x - w / 2, vals_A, w, label="Model A (raw)",
                    color="#4C72B0", edgecolor="black", linewidth=0.5)
    bars_B = ax.bar(x + w / 2, vals_B, w, label="Model B (engineered)",
                    color="#DD8452", edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{m} lift" for m in metrics])
    ax.set_ylabel("Revenue Lift ($)")
    ax.set_title("Model A vs Model B — Targeting Lift Comparison")
    ax.legend()
    for bars in [bars_A, bars_B]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"${h:.2f}",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8)
    plt.tight_layout()
    return fig
