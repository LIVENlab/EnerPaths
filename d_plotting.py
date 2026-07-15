"""Plotting utilities for the paper analysis.

This module is a portable refactor of ``plots_remake.py``. It contains the
plotting functions from that script, but it performs no file I/O at import time
and contains no laptop-specific paths. Use :func:`run_paper_plots` to load the
cleaned analysis tables and generate the complete figure set.
"""

from pathlib import Path
import json
import os
import textwrap
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D


# ============================================================
# SCENARIOS AND GLOBAL STATE
# ============================================================

SCENARIO_MAP = {
    "baseline": "Baseline",
    "Baseline": "Baseline",

    "necp": "EU policy",
    "eu_policy": "EU policy",
    "EU policy": "EU policy",

    "best_biomass": "Biomass",
    "full_biomass": "Biomass",
    "Biomass": "Biomass",

    "best_electricity": "Power-to-X",
    "full_electricity": "Power-to-X",
    "Power-to-X": "Power-to-X",
}

SCENARIO_ORDER = ["Baseline", "EU policy", "Biomass", "Power-to-X"]

PALETTE = {
    "Baseline": "#a1c9f4",
    "EU policy": "#ffb482",
    "Biomass": "#ccebc5",
    "Power-to-X": "#b3cde3",
}

CONV_MJ_TO_PJ = 1e9

# These globals are populated by run_paper_plots(). They are retained because
# the original plots_remake functions read the same shared dataframes and paths.
PROJECT_ROOT: Path | None = None
RESULTS_DIR: Path | None = None
PLOTS_DIR: Path | None = None
DEMAND_DATA_PATH: Path | None = None

df_direct: pd.DataFrame | None = None
df_indirect: pd.DataFrame | None = None
df_final_energy: pd.DataFrame | None = None


PAPER_PLOT_DESCRIPTIONS = {
    "end_uses.png": "Baseline end-use demand by sector, function, technology and carrier.",
    "ger_direct_vs_indirect.png": "Gross energy requirement with and without indirect supply-chain requirements.",
    "ger_renewables_vs_non.png": "Renewable and non-renewable contributions to gross energy requirement.",
    "ger_per_sector.png": "Gross energy requirement allocated to the main societal sectors.",
    "ger_per_use.png": "Gross energy requirement disaggregated by societal function or end use.",
    "ger_circulating.png": "Composition of final energy carriers circulating through the end-use system.",
    "ger_per_source.png": "Primary energy-source requirements by scenario.",
    "difference_PES_fossil.png": "Changes in fossil and uranium requirements relative to the Baseline.",
    "difference_PES_renewable.png": "Renewable-source requirements expressed as multiples of the Baseline.",
    "difference_PES_combined.png": "Combined view of non-renewable reductions and renewable scale-up.",
    "difference_LCIA.png": "Changes in selected life-cycle impact indicators relative to the Baseline.",
    "intermediate_carriers.png": "Absolute demand for key intermediate carriers across scenarios.",
    "intermediate_carriers_per_sector.png": "Sectoral contribution to the demand for each intermediate carrier.",
    "intermediate_carriers_vs_capacity_by_scenario.png": "Carrier demand relative to current or projected production-capacity benchmarks.",
    "climate_impact_per_sector.png": "Net life-cycle climate impacts disaggregated by societal sector.",
    "climate_impact_complete.png": "Fossil and non-fossil emissions, carbon removals and net climate outcomes.",
}


def resolve_project_root(explicit_root: str | Path | None = None) -> Path:
    """Locate the project root without relying on a computer-specific path.

    Search order: explicit argument, the directory of
    this module and its parents, then the current working directory and parents.
    A valid root contains ``scenario_configs`` and at least one project marker
    such as ``c_analysis.py``, ``consts.py`` or ``d_plotting.py``.
    """
    candidates: list[Path] = []

    if explicit_root is not None:
        candidates.append(Path(explicit_root))

    module_dir = Path(__file__).resolve().parent
    candidates.extend([module_dir, *module_dir.parents])

    cwd = Path.cwd().resolve()
    candidates.extend([cwd, *cwd.parents])

    checked: list[Path] = []
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if candidate in checked:
            continue
        checked.append(candidate)

        markers = [
            candidate / "c_analysis.py",
            candidate / "consts.py",
            candidate / "d_plotting.py",
        ]
        if (candidate / "scenario_configs").is_dir() and any(
            marker.exists() for marker in markers
        ):
            return candidate

    checked_text = "\n".join(f"- {path}" for path in checked)
    raise FileNotFoundError(
        "Could not locate the paper_3 project root. Expected a directory "
        "containing scenario_configs/ and a project Python module.\n\n"
        f"Locations checked:\n{checked_text}\n\n"
        "Pass an explicit path."
    )


def _require_plot_state() -> None:
    """Raise a clear error when a plot function is called before data loading."""
    if any(value is None for value in (PLOTS_DIR, DEMAND_DATA_PATH, df_direct, df_indirect, df_final_energy)):
        raise RuntimeError(
            "Plot data have not been loaded. Call run_paper_plots() first, "
            "or initialise the module globals explicitly."
        )


# ============================================================
# GENERAL HELPERS
# ============================================================

def setup_font(font_path: str | Path | None = None) -> None:
    """Configure Albert Sans when available, otherwise use a sans-serif fallback.

    The font can be supplied explicitly or through ``PAPER3_FONT_PATH``.
    No laptop-specific font path is embedded in this module.
    """
    selected_path = None

    if font_path is not None:
        selected_path = Path(font_path).expanduser().resolve()
    else:
        env_font = os.getenv("PAPER3_FONT_PATH")
        if env_font:
            selected_path = Path(env_font).expanduser().resolve()

    if selected_path is not None:
        if not selected_path.exists():
            warnings.warn(
                f"Font not found: {selected_path}. Trying installed fonts instead."
            )
        else:
            fm.fontManager.addfont(str(selected_path))
            plt.rcParams["font.family"] = fm.FontProperties(
                fname=str(selected_path)
            ).get_name()

    if selected_path is None or not selected_path.exists():
        installed = {font.name for font in fm.fontManager.ttflist}
        plt.rcParams["font.family"] = (
            "Albert Sans" if "Albert Sans" in installed else "sans-serif"
        )

    plt.rcParams.update({
        "font.size": 16,
        "axes.titlesize": 20,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 12,
    })


def read_csv_safe(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"{name} is empty: {path}")
    return df


def require_columns(df: pd.DataFrame, columns: list[str], df_name: str = "DataFrame") -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(
            f"{df_name} is missing required columns:\n"
            + "\n".join(f"- {c}" for c in missing)
        )


def existing_columns(df: pd.DataFrame, columns: list[str], df_name: str = "DataFrame") -> list[str]:
    existing = [c for c in columns if c in df.columns]
    missing = [c for c in columns if c not in df.columns]
    if missing:
        warnings.warn(
            f"{df_name}: skipping missing columns:\n"
            + "\n".join(f"- {c}" for c in missing)
        )
    if not existing:
        raise KeyError(f"{df_name}: none of the requested columns exist.")
    return existing


def standardise_scenarios(df: pd.DataFrame, scenario_col: str = "Database") -> pd.DataFrame:
    df = df.copy()
    require_columns(df, [scenario_col], "scenario dataframe")

    unknown = sorted(set(df[scenario_col].dropna()) - set(SCENARIO_MAP.keys()))
    if unknown:
        warnings.warn(
            "Unmapped scenario/database names found. They will be kept as-is:\n"
            + "\n".join(f"- {x}" for x in unknown)
        )

    df[scenario_col] = df[scenario_col].replace(SCENARIO_MAP)
    df[scenario_col] = pd.Categorical(
        df[scenario_col],
        categories=SCENARIO_ORDER,
        ordered=True
    )
    return df


def check_required_scenarios(df: pd.DataFrame, scenario_col: str = "Database") -> None:
    present = set(df[scenario_col].dropna().astype(str))
    missing = [s for s in SCENARIO_ORDER if s not in present]
    if missing:
        raise ValueError(
            "Missing required scenarios after standardisation:\n"
            + "\n".join(f"- {s}" for s in missing)
            + f"\nAvailable values: {sorted(present)}"
        )


def aggregate_by_scenario(
    df: pd.DataFrame,
    value_cols: list[str],
    scenario_col: str = "Database",
    conversion: float | None = None,
) -> pd.DataFrame:
    require_columns(df, [scenario_col] + value_cols, "aggregation dataframe")

    out = (
        df.groupby(scenario_col, observed=False)[value_cols]
        .sum()
        .reindex(SCENARIO_ORDER)
        .fillna(0)
    )

    if conversion is not None:
        out = out / conversion

    return out


def pct_difference_from_baseline(
    agg_df: pd.DataFrame,
    value_cols: list[str],
    baseline_label: str = "Baseline",
    scenarios: list[str] | None = None,
) -> pd.DataFrame:
    if scenarios is None:
        scenarios = [s for s in SCENARIO_ORDER if s != baseline_label]

    missing_index = [s for s in [baseline_label] + scenarios if s not in agg_df.index]
    if missing_index:
        raise ValueError(
            "Missing scenarios in aggregated dataframe:\n"
            + "\n".join(f"- {s}" for s in missing_index)
            + f"\nAvailable index values: {list(agg_df.index)}"
        )

    require_columns(agg_df, value_cols, "aggregated dataframe")

    baseline_vals = agg_df.loc[baseline_label, value_cols]
    rows = []

    for scen in scenarios:
        scen_vals = agg_df.loc[scen, value_cols]
        pct = ((scen_vals - baseline_vals) / (baseline_vals.replace(0, np.nan))) * 100
        pct.name = scen
        rows.append(pct)

    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).fillna(0)


def save_fig(fig, path: Path, dpi: int = 300) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def clean_label(label: str) -> str:
    return (
        str(label)
        .replace(" households", "")
        .replace(" household", "")
        .replace(" services", "")
        .replace(" service", "")
        .replace("lighting and appliances", "lighting & appliances")
    )


# ============================================================
# 1. END-USE DEMAND FIGURE
# ============================================================

def load_demand_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Demand data not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for sector, items in data.items():
        for snippet, values in items.items():
            rows.append({
                "sector": sector,
                "snippet": snippet,
                "amount": values["demand"]["amount"],
                "unit": values["demand"]["unit"],
                "carrier": values.get("carrier"),
                "use": values.get("use"),
                "type": values.get("type"),
                "subtype": values.get("subtype"),
            })

    df = pd.DataFrame(rows)

    def convert_units(row):
        if row["sector"] in ["households", "services"]:
            if row["unit"] == "megajoules":
                return row["amount"] / 1e9
            if row["unit"] == "kilowatt hour":
                return row["amount"] * 3.6e-9
        if row["sector"] == "industry":
            if row["unit"] == "kilogram":
                return row["amount"] / 1e9
        if row["sector"] == "transport":
            if row["unit"] == "person kilometer":
                return row["amount"] / 1e9
            if row["unit"] == "ton kilometer":
                return row["amount"] / 1e12
        return np.nan

    df["plot_value"] = df.apply(convert_units, axis=1)
    df["snippet_clean"] = df["snippet"].apply(clean_label)

    def industry_group(row):
        if row["sector"] != "industry":
            return row["snippet_clean"]
        for family in ["steel", "cement", "ammonia", "methanol"]:
            if str(row["snippet"]).startswith(family):
                return family
        return row["snippet_clean"]

    def industry_pathway(row):
        if row["sector"] != "industry":
            return row["snippet_clean"]
        for family in ["steel", "cement", "ammonia", "methanol"]:
            if str(row["snippet"]).startswith(family):
                pathway = str(row["snippet"]).replace(family, "").strip()
                if pathway in ["", "conventional", "methane", "natural gas"]:
                    return "Conventional"
                return pathway
        return row["snippet_clean"]

    def transport_group(row):
        if row["sector"] != "transport":
            return row["snippet_clean"]
        if row["use"] == "passenger":
            if row["type"] == "air":
                return "air"
            if row["type"] == "rail":
                return "rail & metro"
            if row["subtype"] == "bus":
                return "bus"
            if row["subtype"] == "car":
                return "car"
            if row["subtype"] == "motorcycle":
                return "motorcycle"
        if row["use"] == "freight":
            if row["type"] == "sea":
                return "sea"
            if row["type"] == "air":
                return "air"
            if row["type"] == "rail":
                return "rail"
            if row["subtype"] == "truck":
                return "truck"
        return row["type"]

    def transport_stack(row):
        if row["sector"] != "transport":
            return row["carrier"]
        if row["type"] in ["air", "sea"] and pd.notna(row["subtype"]):
            return row["subtype"]
        return row["carrier"]

    df["industry_group"] = df.apply(industry_group, axis=1)
    df["industry_pathway"] = df.apply(industry_pathway, axis=1)
    df["transport_group"] = df.apply(transport_group, axis=1)
    df["transport_stack"] = df.apply(transport_stack, axis=1)

    return df


def plot_end_uses():
    df = load_demand_data(DEMAND_DATA_PATH)

    pastel = {
        "diesel": "#8ecae6",
        "electricity": "#b7e4c7",
        "kerosene": "#ffb703",
        "fuel oil": "#cdb4db",
        "domestic": "#a8dadc",
        "intra-EU": "#ffd6a5",
        "extra-EU": "#caffbf",
        "Conventional": "#bde0fe",
        "EAF": "#caffbf",
        "hydrogen": "#b7e4c7",
        "biomass": "#d8f3dc",
    }

    def plot_sector(ax, sector, title, ylabel):
        plot_df = df[(df["sector"] == sector) & (df["plot_value"] > 0)].copy()
        plot_df = plot_df.sort_values("plot_value", ascending=False)

        bars = ax.bar(plot_df["snippet_clean"], plot_df["plot_value"], color="#bde0fe")
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.0f}",
                    ha="center", va="bottom", fontsize=12)

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("")
        for tick in ax.get_xticklabels():
            tick.set_rotation(20)
            tick.set_ha("center")

    def plot_industry(ax):
        plot_df = df[(df["sector"] == "industry") & (df["plot_value"] > 0)].copy()
        pivot = plot_df.pivot_table(
            index="industry_group",
            columns="industry_pathway",
            values="plot_value",
            aggfunc="sum",
            fill_value=0
        )
        pivot = pivot.assign(total=pivot.sum(axis=1)).sort_values("total", ascending=False).drop(columns="total")

        pivot.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            color=[pastel.get(c, "#bde0fe") for c in pivot.columns]
        )

        totals = pivot.sum(axis=1)
        for i, total in enumerate(totals):
            ax.text(i, total, f"{total:.0f}", ha="center", va="bottom",
                    fontsize=12, fontweight="bold")

        ax.set_title("Industry")
        ax.set_ylabel("Demand (Mt)")
        ax.set_xlabel("")
        ax.legend(loc="upper right", frameon=True, fontsize=12)
        for tick in ax.get_xticklabels():
            tick.set_rotation(0)

    def plot_transport(ax, transport_use, title, ylabel):
        plot_df = df[
            (df["sector"] == "transport") &
            (df["use"] == transport_use) &
            (df["plot_value"] > 0)
        ].copy()

        pivot = plot_df.pivot_table(
            index="transport_group",
            columns="transport_stack",
            values="plot_value",
            aggfunc="sum",
            fill_value=0
        )
        pivot = pivot.assign(total=pivot.sum(axis=1)).sort_values("total", ascending=False).drop(columns="total")

        pivot.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            color=[pastel.get(c, "#bde0fe") for c in pivot.columns]
        )

        totals = pivot.sum(axis=1)
        for i, total in enumerate(totals):
            ax.text(i, total, f"{total:.1f}", ha="center", va="bottom",
                    fontsize=12, fontweight="bold")

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("")
        ax.legend(loc="upper right", frameon=True, fontsize=12)
        for tick in ax.get_xticklabels():
            tick.set_rotation(0)

    fig, axes = plt.subplots(2, 3, figsize=(21, 12), constrained_layout=True)
    axes = axes.flatten()

    plot_sector(axes[0], "households", "Households", "Demand (PJ)")
    plot_sector(axes[1], "services", "Services", "Demand (PJ)")
    plot_industry(axes[2])
    plot_transport(axes[3], "passenger", "Passenger transport", "Demand (Gpkm)")
    plot_transport(axes[4], "freight", "Freight transport", "Demand (Gtkm)")
    axes[5].axis("off")

    save_fig(fig, PLOTS_DIR / "end_uses.png")


# ============================================================
# 2. GER PLOTS
# ============================================================

def plot_ger_direct_vs_indirect():
    agg_col = "Gross energy requirement (MJ)"
    require_columns(df_direct, ["Database", agg_col], "df_direct")
    require_columns(df_indirect, ["Database", agg_col], "df_indirect")

    direct = aggregate_by_scenario(df_direct, [agg_col], conversion=CONV_MJ_TO_PJ)
    indirect = aggregate_by_scenario(df_indirect, [agg_col], conversion=CONV_MJ_TO_PJ)

    merged = pd.DataFrame({
        "Direct": direct[agg_col],
        "Indirect": indirect[agg_col],
    })
    merged["Total"] = merged["Direct"] + merged["Indirect"]

    fig, ax = plt.subplots(figsize=(10, 10))
    x = np.arange(len(merged))
    width = 0.6

    ax.bar(x, merged["Direct"], width, label="Direct", color="#a1c9f4", edgecolor="white")
    ax.bar(x, merged["Indirect"], width, bottom=merged["Direct"], label="Indirect",
           color="#ffb482", edgecolor="white")

    for i, row in enumerate(merged.itertuples()):
        total = row.Total
        ax.text(i, total, f"{total:.2e}", ha="center", va="bottom", fontsize=13, fontweight="bold")
        if total > 0:
            ax.text(i, row.Direct / 2, f"{row.Direct / total * 100:.1f}%",
                    ha="center", va="center", fontsize=15, fontweight="bold")
            ax.text(i, row.Direct + row.Indirect / 2, f"{row.Indirect / total * 100:.1f}%",
                    ha="center", va="center", fontsize=15, fontweight="bold")

    ax.set_ylabel("Gross energy requirement (PJ)")
    ax.set_xticks(x)
    ax.set_xticklabels(merged.index)
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    ax.legend(loc="upper left")

    save_fig(fig, PLOTS_DIR / "ger_direct_vs_indirect.png")


def plot_ger_renewables_vs_non():
    cols = existing_columns(
        df_direct,
        ["Fossil energy (MJ)", "Renewable energy (MJ)", "Biomass raw (MJ)"],
        "df_direct"
    )

    data = aggregate_by_scenario(df_direct, cols, conversion=CONV_MJ_TO_PJ)

    fossil = data.get("Fossil energy (MJ)", pd.Series(0, index=data.index))
    renewable = data.get("Renewable energy (MJ)", pd.Series(0, index=data.index))
    biomass = data.get("Biomass raw (MJ)", pd.Series(0, index=data.index))
    other_renewables = renewable - biomass

    plot_df = pd.DataFrame({
        "Fossil energy": fossil,
        "Other renewables": other_renewables,
        "Biomass raw": biomass,
    })

    fig, ax = plt.subplots(figsize=(8, 8))
    x = np.arange(len(plot_df))
    bottom = np.zeros(len(plot_df))

    colors = {
        "Fossil energy": "#cfcfcf",
        "Other renewables": "#8de5a1",
        "Biomass raw": "#ffb482",
    }

    for col in plot_df.columns:
        vals = plot_df[col].values
        ax.bar(x, vals, 0.6, bottom=bottom, label=col, color=colors[col], edgecolor="white")
        bottom += vals

    totals = plot_df.sum(axis=1).values
    for i, total in enumerate(totals):
        ax.text(i, total, f"{total:.2e}", ha="center", va="bottom", fontsize=14, fontweight="bold")
        current = 0
        for col in plot_df.columns:
            val = plot_df.iloc[i][col]
            if total > 0 and val / total > 0.05:
                ax.text(i, current + val / 2, f"{val / total * 100:.1f}%",
                        ha="center", va="center", fontsize=14, fontweight="bold")
            current += val

    ax.set_ylabel("Gross energy requirement (PJ)")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df.index)
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    ax.legend(loc="upper left")

    save_fig(fig, PLOTS_DIR / "ger_renewables_vs_non.png")


def plot_ger_per_sector():
    agg_col = "Gross energy requirement (MJ)"
    require_columns(df_direct, ["Database", "Sector", agg_col], "df_direct")

    data = (
        df_direct.groupby(["Database", "Sector"], observed=False)[agg_col]
        .sum()
        .reset_index()
    )
    data[agg_col] = data[agg_col] / CONV_MJ_TO_PJ

    pivot = (
        data.pivot(index="Database", columns="Sector", values=agg_col)
        .reindex(SCENARIO_ORDER)
        .fillna(0)
    )

    fig, ax = plt.subplots(figsize=(10, 10))
    x = np.arange(len(pivot))
    bottom = np.zeros(len(pivot))
    colors = plt.cm.Pastel1(np.linspace(0, 1, len(pivot.columns)))

    for i, sector in enumerate(pivot.columns):
        vals = pivot[sector].values
        ax.bar(x, vals, 0.6, bottom=bottom, label=sector, color=colors[i], edgecolor="white")
        bottom += vals

    totals = pivot.sum(axis=1).values
    for i, total in enumerate(totals):
        ax.text(i, total, f"{total:.2e}", ha="center", va="bottom", fontsize=14, fontweight="bold")
        current = 0
        for sector in pivot.columns:
            val = pivot.iloc[i][sector]
            if total > 0 and val / total > 0.05:
                ax.text(i, current + val / 2, f"{val / total * 100:.1f}%",
                        ha="center", va="center", fontsize=14, fontweight="bold")
            current += val

    ax.set_ylabel("Gross energy requirement (PJ)")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    ax.legend(loc="upper left", frameon=True, fontsize=14)

    save_fig(fig, PLOTS_DIR / "ger_per_sector.png")


def plot_ger_per_use():
    agg_col = "Gross energy requirement (MJ)"
    require_columns(df_direct, ["Database", "Sector", "Use", agg_col], "df_direct")

    data = df_direct.copy()

    # Avoid NaNs and build a unique readable label
    data["Sector"] = data["Sector"].fillna("Unknown").astype(str)
    data["Use"] = data["Use"].fillna("Other").astype(str)
    data["Sector_Use"] = data["Sector"] + " | " + data["Use"]

    # Aggregate explicitly
    grouped = (
        data.groupby(["Database", "Sector_Use"], observed=True)[agg_col]
        .sum()
        .reset_index()
    )

    # Use pivot_table instead of pivot to avoid duplicate-index errors
    pivot = (
        grouped.pivot_table(
            index="Database",
            columns="Sector_Use",
            values=agg_col,
            aggfunc="sum",
            fill_value=0
        )
        .reindex(SCENARIO_ORDER)
        .fillna(0)
    )

    # Build colour map based on sector
    label_to_sector = (
        data[["Sector_Use", "Sector"]]
        .drop_duplicates()
        .set_index("Sector_Use")["Sector"]
        .to_dict()
    )

    sector_colormaps = {
        "transport": plt.cm.Reds,
        "services": plt.cm.Greens,
        "industry": plt.cm.Oranges,
        "households": plt.cm.Blues,
    }

    color_map = {}
    for sector in sorted(data["Sector"].unique()):
        labels = [label for label, sec in label_to_sector.items() if sec == sector and label in pivot.columns]
        cmap = sector_colormaps.get(sector, plt.cm.Greys)
        shades = np.linspace(0.4, 0.7, len(labels)) if len(labels) > 1 else [0.55]

        for shade, label in zip(shades, labels):
            color_map[label] = cmap(shade)

    fig, ax = plt.subplots(figsize=(14, 10))
    x = np.arange(len(pivot))
    bottom = np.zeros(len(pivot))

    for col in pivot.columns:
        vals = pivot[col].values

        ax.bar(
            x,
            vals,
            0.6,
            bottom=bottom,
            label=col,
            color=color_map.get(col, "#cccccc"),
            edgecolor="white"
        )

        bottom += vals

    totals = pivot.sum(axis=1).values

    for i, total in enumerate(totals):
        ax.text(
            i,
            total,
            f"{total:.2e}",
            ha="center",
            va="bottom",
            fontsize=16,
            fontweight="bold"
        )

        current = 0
        for col in pivot.columns:
            val = pivot.iloc[i][col]
            if total > 0:
                share = val / total * 100
                if share > 3.5:
                    ax.text(
                        i,
                        current + val / 2,
                        f"{share:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=13,
                        fontweight="bold"
                    )
            current += val

    ax.set_ylabel("Gross energy requirement (MJ)")
    ax.set_xlabel("Scenario")
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    ax.legend(
        fontsize=11,
        loc="upper left",
        bbox_to_anchor=(1, 1),
        title="Sector | Use"
    )

    save_fig(fig, PLOTS_DIR / "ger_per_use.png")


def plot_final_energy_composition():
    candidate_cols = [
        "Heat (MJ)",
        "Electricity (MJ)",
        "Kerosene (MJ)",
        "Diesel (MJ)",
        "Heavy fuel oil (MJ)",
        "Coal (non-energy) (MJ)",
        "Methane (non-energy) (MJ)",
        "Energy recirculation & Losses (MJ)",
    ]

    cols = existing_columns(df_final_energy, candidate_cols, "df_final_energy")
    data = aggregate_by_scenario(df_final_energy, cols, conversion=CONV_MJ_TO_PJ)

    fig, ax = plt.subplots(figsize=(10, 10))
    x = np.arange(len(data))
    bottom = np.zeros(len(data))
    colors = plt.cm.Pastel1(np.linspace(0, 1, len(cols)))

    for i, col in enumerate(cols):
        vals = data[col].values
        label = col.replace(" (MJ)", "")
        ax.bar(x, vals, 0.6, bottom=bottom, label=label, color=colors[i], edgecolor="white")
        bottom += vals

    totals = data.sum(axis=1).values
    for i, total in enumerate(totals):
        ax.text(i, total, f"{total:.2e}", ha="center", va="bottom", fontsize=14, fontweight="bold")
        current = 0
        for col in cols:
            val = data.iloc[i][col]
            if total > 0 and val / total > 0.05:
                ax.text(i, current + val / 2, f"{val / total * 100:.1f}%",
                        ha="center", va="center", fontsize=13, fontweight="bold")
            current += val

    ax.set_ylabel("Energy (PJ)")
    ax.set_xlabel("Scenario")
    ax.set_xticks(x)
    ax.set_xticklabels(data.index)
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))
    ax.legend(fontsize=11, loc="upper left")

    save_fig(fig, PLOTS_DIR / "ger_circulating.png")


def plot_ger_per_source():
    def clean_source_label(label):
        return (
            label
            .replace(" (MJ)", "")
            .replace(" [IEA meth]", "")
            .replace(" (heat)", "")
            .replace("Heat, ambient", "Ambient heat")
            .replace(", from solar thermal", " (thermal)")
            .replace(" raw", "")
        )

    energy_cols = [
        "Geothermal (MJ)", "Wind (MJ)", "Solar (MJ)", "Hydro (MJ)",
        "Heat, ambient (MJ)", "Solar, from solar thermal (MJ)",
        "Uranium (MJ) [IEA meth]", "Waste (heat) (MJ)",
        "Coal (brown) (MJ)", "Coal (hard) (MJ)", "Peat (MJ)",
        "Oil (MJ)", "Natural gas (MJ)", "Biomass raw (MJ)",
    ]

    fossil_nuclear_cols = [
        "Coal (hard) (MJ)",
        "Coal (brown) (MJ)",
        "Peat (MJ)",
        "Oil (MJ)",
        "Natural gas (MJ)",
        "Uranium (MJ) [IEA meth]",
    ]

    biomass_cols = [
        "Biomass raw (MJ)",
        "Biomass (MJ)",
    ]

    renewable_cols = [
        "Wind (MJ)",
        "Hydro (MJ)",
        "Solar (MJ)",
        "Solar, from solar thermal (MJ)",
        "Geothermal (MJ)",
        "Heat, ambient (MJ)",
        "Waste (heat) (MJ)",
    ]

    def ordered_source_items(vals):
        vals = vals[vals > 0]

        fossil_nuclear = (
            vals[vals.index.isin(fossil_nuclear_cols)]
            .sort_values(ascending=False)
        )

        biomass = (
            vals[vals.index.isin(biomass_cols)]
            .sort_values(ascending=False)
        )

        renewables = (
            vals[vals.index.isin(renewable_cols)]
            .sort_values(ascending=False)
        )

        other = (
            vals[
                ~vals.index.isin(
                    fossil_nuclear_cols + biomass_cols + renewable_cols
                )
            ]
            .sort_values(ascending=False)
        )

        return pd.concat([fossil_nuclear, biomass, renewables, other])

    cols = existing_columns(df_final_energy, energy_cols, "df_final_energy")
    data = aggregate_by_scenario(df_final_energy, cols, conversion=CONV_MJ_TO_PJ)

    fig, ax = plt.subplots(figsize=(10, 10))
    x = np.arange(len(data))
    width = 0.6

    color_map = {
        # Renewables
        "Biomass raw (MJ)": "#9BCF8A",  # soft green
        "Wind (MJ)": "#9ECAE1",  # soft blue
        "Hydro (MJ)": "#4F81BD",  # darker blue
        "Solar (MJ)": "#F7D774",  # soft yellow
        "Solar, from solar thermal (MJ)": "#F9E29C",
        "Geothermal (MJ)": "#D9A066",  # muted orange-brown
        "Heat, ambient (MJ)": "#B8E0D2",  # pale mint
        "Waste (heat) (MJ)": "#C7C7C7",  # light grey

        # Fossil / non-renewable
        "Coal (hard) (MJ)": "#8C6D62",  # muted brown
        "Coal (brown) (MJ)": "#A1887F",  # lighter brown
        "Peat (MJ)": "#B0A99F",  # grey-brown
        "Oil (MJ)": "#7F7F7F",  # dark grey
        "Natural gas (MJ)": "#BDBDBD",  # medium-light grey
        "Uranium (MJ) [IEA meth]": "#C7B9E8",  # soft purple
    }

    plotted = set()

    max_total = data.sum(axis=1).max()

    for i, scenario in enumerate(data.index):
        vals = data.loc[scenario]
        total = vals.sum()
        bottom = 0

        for col, val in ordered_source_items(vals).items():
            label = clean_source_label(col)
            legend_label = label if label not in plotted else "_nolegend_"
            plotted.add(label)

            ax.bar(
                i,
                val,
                width,
                bottom=bottom,
                label=legend_label,
                color=color_map.get(col, "#DDDDDD"),
                edgecolor="white"
            )

            # Share labels inside each segment
            if total > 0:
                share = val / total * 100

                if share >= 4:
                    ax.text(
                        i,
                        bottom + val / 2,
                        f"{share:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=12,
                        fontweight="bold"
                    )

            bottom += val

        # Total label on top of each stacked bar
        ax.text(
            i,
            total,
            f"{total:.2e}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
            clip_on=False
        )

    ax.set_ylabel("Gross energy requirement (PJ)")
    ax.set_xticks(x)
    ax.set_xticklabels(data.index)
    ax.set_ylim(0, max_total * 1.03)
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    handles, labels = ax.get_legend_handles_labels()

    if handles:
        ax.legend(
            handles,
            labels,
            fontsize=12,
            loc="upper left",
            frameon=True,
            ncol=3
        )

    save_fig(fig, PLOTS_DIR / "ger_per_source.png")


# ============================================================
# 3. DIFFERENCE FROM BASELINE PLOTS
# ============================================================

def fold_change_from_baseline(
    agg_df: pd.DataFrame,
    value_cols: list[str],
    baseline_label: str = "Baseline",
    scenarios: list[str] | None = None,
) -> pd.DataFrame:
    if scenarios is None:
        scenarios = [s for s in SCENARIO_ORDER if s != baseline_label]

    baseline_vals = agg_df.loc[baseline_label, value_cols].replace(0, np.nan)

    rows = []
    for scen in scenarios:
        scen_vals = agg_df.loc[scen, value_cols]
        fold = scen_vals / baseline_vals
        fold.name = scen
        rows.append(fold)

    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)

def format_times_label(value):
    """Format fold-change labels without exponential notation."""
    if value >= 1000:
        return f"{value:,.0f}×"
    elif value >= 100:
        return f"{value:.0f}×"
    elif value >= 10:
        return f"{value:.1f}×"
    else:
        return f"{value:.1f}×"

def plot_difference_pes_subset_times(cols_raw, rename, filename, figsize=(10, 8)):
    cols = existing_columns(df_direct, cols_raw, "df_direct")

    data = aggregate_by_scenario(df_direct, cols)
    fold = fold_change_from_baseline(data, cols)
    fold = fold.rename(columns=rename)

    fig, ax = plt.subplots(figsize=figsize)

    labels = list(fold.columns)
    y = np.arange(len(labels))
    height = 0.25
    colors = [PALETTE[s] for s in fold.index]

    for i, scen in enumerate(fold.index):
        values = fold.loc[scen]

        for j, label in enumerate(labels):
            value = values[label]

            if pd.isna(value) or value <= 0:
                continue

            y_pos = y[j] + (i - 1) * height

            # Draw bar from 1× baseline to scenario value
            left = min(1, value)
            width = abs(value - 1)

            ax.barh(
                y_pos,
                width,
                height,
                left=left,
                label=scen if j == 0 else "_nolegend_",
                color=colors[i],
                edgecolor="white"
            )

            # Text placement
            if 0.97 <= value < 1:
                x_text = 1.06
                ha = "left"
            elif value >= 1:
                x_text = value * 1.08
                ha = "left"
            else:
                x_text = value / 1.08
                ha = "right"

            label_text = format_times_label(value)

            ax.text(
                x_text,
                y_pos,
                label_text,
                va="center",
                ha=ha,
                fontsize=14,
                fontweight="bold"
            )

    ax.axvline(1, color="black", linewidth=1.0)
    ax.set_xscale("log")

    ax.set_xlabel("Difference from baseline (in times)", fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.legend(frameon=True)

    # Robust x-limits
    all_vals = fold.values.flatten()
    all_vals = all_vals[np.isfinite(all_vals)]
    all_vals = all_vals[all_vals > 0]

    if len(all_vals) > 0:
        xmin = min(all_vals.min(), 1)
        xmax = max(all_vals.max(), 1)
        ax.set_xlim(xmin / 1.8, xmax * 1.8)

    save_fig(fig, PLOTS_DIR / filename)

def plot_difference_pes_subset(cols_raw, rename, filename, figsize=(11, 8)):
    cols = existing_columns(df_direct, cols_raw, "df_direct")

    data = aggregate_by_scenario(df_direct, cols)
    diff = pct_difference_from_baseline(data, cols)
    diff = diff.rename(columns=rename)

    fig, ax = plt.subplots(figsize=figsize)

    labels = list(diff.columns)
    y = np.arange(len(labels))
    height = 0.25
    colors = [PALETTE[s] for s in diff.index]

    for i, scen in enumerate(diff.index):
        bars = ax.barh(
            y + (i - 1) * height,
            diff.loc[scen],
            height,
            label=scen,
            color=colors[i],
            edgecolor="white"
        )

        for bar in bars:
            value = bar.get_width()
            offset = 2 if value >= 0 else -2
            ha = "left" if value >= 0.97 else "right"

            ax.text(
                value + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%",
                va="center",
                ha=ha,
                fontsize=14,
                fontweight="bold"
            )

    ax.set_xlabel("Difference from baseline (%)", fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.axvline(0, color="black", linewidth=1.0)
    ax.invert_yaxis()
    ax.legend(frameon=True)

    all_vals = diff.values.flatten()
    xmin = np.nanmin(all_vals)
    xmax = np.nanmax(all_vals)
    x_range = xmax - xmin

    pad = max(x_range * 0.12, 10)

    ax.set_xlim(
        min(xmin - pad, -10),
        max(xmax + pad, 10)
    )

    save_fig(fig, PLOTS_DIR / filename)

def plot_difference_pes():
    # Fossil and uranium PES
    plot_difference_pes_subset(
        cols_raw=[
            "Oil (MJ)",
            "Coal (hard) (MJ)",
            "Natural gas (MJ)",
            "Nuclear heat (MJ)",
        ],
        rename={
            "Nuclear heat (MJ)": "Uranium",
            "Coal (hard) (MJ)": "Coal",
            "Oil (MJ)": "Oil",
            "Natural gas (MJ)": "Natural gas",
        },
        filename="difference_PES_fossil.png",
        figsize=(10, 7)
    )

    # Renewable and ambient PES: fold change
    plot_difference_pes_subset_times(
        cols_raw=[
            "Biomass (MJ)",
            "Solar (MJ)",
            "Wind (MJ)",
            "Hydro (MJ)",
            "Geothermal (MJ)",
            "Heat, ambient (MJ)",
        ],
        rename={
            "Biomass (MJ)": "Biomass",
            "Solar (MJ)": "Solar",
            "Wind (MJ)": "Wind",
            "Hydro (MJ)": "Hydro",
            "Geothermal (MJ)": "Geothermal",
            "Heat, ambient (MJ)": "Ambient heat",
        },
        filename="difference_PES_renewable.png",
        figsize=(10, 8)
    )

from matplotlib.ticker import FuncFormatter
from matplotlib.patches import Patch


from matplotlib.ticker import FuncFormatter, NullFormatter
from matplotlib.patches import Patch


def plot_difference_pes_combined(filename="difference_PES_combined.png"):

    def format_times_label(value):
        if pd.isna(value) or value <= 0:
            return ""
        if value >= 1000:
            return f"{value:,.0f}×"
        elif value >= 100:
            return f"{value:.0f}×"
        elif value >= 10:
            return f"{value:.1f}×"
        else:
            return f"{value:.1f}×"

    def times_tick_formatter(x, pos):
        if x <= 0:
            return ""
        if x >= 1000:
            return f"{x:,.0f}×"
        if x >= 1:
            return f"{x:g}×"
        return ""

    # --------------------------------------------------------
    # Data: non-renewables, percentage difference
    # --------------------------------------------------------
    fossil_cols_raw = [
        "Oil (MJ)",
        "Coal (hard) (MJ)",
        "Natural gas (MJ)",
        "Nuclear heat (MJ)",
    ]

    fossil_rename = {
        "Oil (MJ)": "Oil",
        "Coal (hard) (MJ)": "Coal",
        "Natural gas (MJ)": "Natural\ngas",
        "Nuclear heat (MJ)": "Uranium",
    }

    fossil_cols = existing_columns(df_direct, fossil_cols_raw, "df_direct")
    fossil_data = aggregate_by_scenario(df_direct, fossil_cols)
    fossil_diff = pct_difference_from_baseline(fossil_data, fossil_cols)
    fossil_diff = fossil_diff.rename(columns=fossil_rename)

    fossil_labels = [fossil_rename[c] for c in fossil_cols_raw if c in fossil_cols]
    fossil_diff = fossil_diff[fossil_labels]

    # --------------------------------------------------------
    # Data: renewables + biomass, fold change
    # --------------------------------------------------------
    renewable_cols_raw = [
        "Biomass (MJ)",
        "Solar (MJ)",
        "Wind (MJ)",
        "Hydro (MJ)",
        "Geothermal (MJ)",
        "Heat, ambient (MJ)",
    ]

    renewable_rename = {
        "Biomass (MJ)": "Biomass",
        "Solar (MJ)": "Solar",
        "Wind (MJ)": "Wind",
        "Hydro (MJ)": "Hydro",
        "Geothermal (MJ)": "Geo-\nthermal",
        "Heat, ambient (MJ)": "Ambient\nheat",
    }

    renewable_cols = existing_columns(df_direct, renewable_cols_raw, "df_direct")
    renewable_data = aggregate_by_scenario(df_direct, renewable_cols)
    renewable_fold = fold_change_from_baseline(renewable_data, renewable_cols)
    renewable_fold = renewable_fold.rename(columns=renewable_rename)

    renewable_labels = [renewable_rename[c] for c in renewable_cols_raw if c in renewable_cols]
    renewable_fold = renewable_fold[renewable_labels]

    # --------------------------------------------------------
    # Figure
    # --------------------------------------------------------
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.5, 7.2),
        gridspec_kw={"width_ratios": [1.0, 1.05]},
        constrained_layout=False
    )

    ax1, ax2 = axes

    scenarios = list(fossil_diff.index)
    n_scen = len(scenarios)

    height = 0.20
    offsets = np.linspace(
        -height * (n_scen - 1) / 2,
        height * (n_scen - 1) / 2,
        n_scen
    )

    colors = [PALETTE[s] for s in scenarios]

    fs_title = 17
    fs_axis = 15
    fs_ticks = 14
    fs_tags = 13
    fs_legend = 12

    # --------------------------------------------------------
    # Panel A: non-renewables
    # --------------------------------------------------------
    y1 = np.arange(len(fossil_labels))

    for i, scen in enumerate(scenarios):
        bars = ax1.barh(
            y1 + offsets[i],
            fossil_diff.loc[scen],
            height,
            label=scen,
            color=colors[i],
            edgecolor="white"
        )

        for bar in bars:
            value = bar.get_width()

            if value < -90:
                # Avoid tags being too far left / close to the frame
                x_text = value + 1
                ha = "left"
            elif value < 0:
                x_text = value - 2
                ha = "right"
            else:
                x_text = -2
                ha = "right"

            ax1.text(
                x_text,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}%",
                va="center",
                ha=ha,
                fontsize=fs_tags,
                fontweight="bold"
            )

    ax1.axvline(0, color="black", linewidth=1.0)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(fossil_labels, fontsize=fs_ticks)
    ax1.invert_yaxis()
    ax1.set_xlabel("Difference from baseline (%)", fontsize=fs_axis, fontweight="bold")
    ax1.set_title("Non-renewables", fontsize=fs_title, fontweight="bold")

    fossil_vals = fossil_diff.values.flatten()
    xmin = np.nanmin(fossil_vals)
    ax1.set_xlim(xmin - max(abs(xmin) * 0.18, 8), 0)

    # Fewer ticks to gain space
    x_left = min(np.nanmin(fossil_vals) -5, -105)
    ax1.set_xlim(x_left, 0)
    ax1.set_xticks([-100, -75, -50, -25])

    ax1.tick_params(axis="x", labelsize=fs_ticks)
    ax1.tick_params(axis="y", labelsize=fs_ticks)

    # Legend inside left panel
    legend_handles = [
        Patch(facecolor=PALETTE[s], edgecolor="white", label=s)
        for s in scenarios
    ]

    # --------------------------------------------------------
    # Panel B: renewables + biomass
    # --------------------------------------------------------
    y2 = np.arange(len(renewable_labels))

    for i, scen in enumerate(scenarios):
        values = renewable_fold.loc[scen]

        for j, label in enumerate(renewable_labels):
            value = values[label]

            if pd.isna(value) or value <= 0:
                continue

            y_pos = y2[j] + offsets[i]

            # Remove scale below 1×. Small decreases are shown as labels at 1×.
            if value < 1:
                left = 1
                bar_width = 0
                x_text = 1.08
                ha = "left"
            else:
                left = 1
                bar_width = value - 1
                x_text = value * 1.08
                ha = "left"

            ax2.barh(
                y_pos,
                bar_width,
                height,
                left=left,
                color=colors[i],
                edgecolor="white"
            )

            ax2.text(
                x_text,
                y_pos,
                format_times_label(value),
                va="center",
                ha=ha,
                fontsize=fs_tags,
                fontweight="bold"
            )

    ax2.axvline(1, color="black", linewidth=1.0)
    ax2.set_xscale("log")
    ax2.xaxis.set_major_formatter(FuncFormatter(times_tick_formatter))
    ax2.xaxis.set_minor_formatter(NullFormatter())

    ax2.set_yticks(y2)
    ax2.set_yticklabels(renewable_labels, fontsize=fs_ticks)
    ax2.invert_yaxis()
    ax2.set_xlabel("Difference from baseline (×)", fontsize=fs_axis, fontweight="bold")
    ax2.set_title("Renewables & biomass", fontsize=fs_title, fontweight="bold")

    all_vals = renewable_fold.values.flatten()
    all_vals = all_vals[np.isfinite(all_vals)]
    all_vals = all_vals[all_vals > 0]

    if len(all_vals) > 0:
        xmax = max(all_vals.max(), 1)
        ax2.set_xlim(1, xmax * 1.55)

        # Sparse, readable log ticks
        tick_candidates = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
        ticks = tick_candidates[(tick_candidates >= 1) & (tick_candidates <= xmax * 1.55)]
        ax2.set_xticks(ticks)

    ax2.tick_params(axis="x", labelsize=fs_ticks)
    ax2.tick_params(axis="y", labelsize=fs_ticks)

    ax2.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=fs_legend,
        frameon=True
    )

    # --------------------------------------------------------
    # Shared formatting
    # --------------------------------------------------------
    for ax in axes:
        ax.grid(axis="x", linestyle="--", alpha=0.25)
        ax.set_axisbelow(True)

        # Closed frames
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.9)

    # Tight panel spacing
    fig.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.13,
        top=0.91,
        wspace=0.17
    )

    save_fig(fig, PLOTS_DIR / filename)

def plot_difference_lcia():
    cols_raw = [
        "acidification (mol H+-Eq)",
        "ecotoxicity: freshwater (CTUe)",
        "eutrophication: freshwater (kg P-Eq)",
        "human toxicity: carcinogenic (CTUh)",
        "particulate matter formation (disease incidence)",
        "Water (m3)",
    ]
    cols = existing_columns(df_direct, cols_raw, "df_direct")

    data = aggregate_by_scenario(df_direct, cols)
    diff = pct_difference_from_baseline(data, cols)

    clean_labels = [
        "\n".join(
            textwrap.wrap(c.split(" (")[0].capitalize(), width=18)
        )
        for c in cols
    ]
    diff.columns = clean_labels

    # Font sizes
    tick_fontsize = 20
    axis_fontsize = 22
    legend_fontsize = 20
    value_fontsize = 20

    # Smaller value means less space between indicator groups.
    group_spacing = 0.95

    # Bar thickness within each indicator group.
    height = 0.22

    fig, ax = plt.subplots(figsize=(15, 11))

    y = np.arange(len(clean_labels)) * group_spacing
    colors = [PALETTE[s] for s in diff.index]

    n_scenarios = len(diff.index)
    text_x = []

    for i, scen in enumerate(diff.index):
        # Centres any number of scenario bars around each y position.
        offset = (
            i - (n_scenarios - 1) / 2
        ) * height

        bars = ax.barh(
            y + offset,
            diff.loc[scen],
            height,
            label=scen,
            color=colors[i],
            edgecolor="white",
        )

        for bar in bars:
            width = bar.get_width()

            x_text = (
                width + 0.5
                if width >= 0
                else width - 0.5
            )
            ha = "left" if width >= 0 else "right"

            text_x.append(x_text)

            ax.text(
                x_text,
                bar.get_y() + bar.get_height() / 2,
                f"{width:.1f}%",
                va="center",
                ha=ha,
                fontsize=value_fontsize,
                fontweight="bold",
            )

    ax.set_xlabel(
        "Difference from Baseline (%)",
        fontsize=axis_fontsize,
        fontweight="bold",
        labelpad=12,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(
        clean_labels,
        fontsize=tick_fontsize,
        fontweight="bold",
    )

    ax.tick_params(
        axis="x",
        labelsize=tick_fontsize,
    )
    ax.tick_params(
        axis="y",
        pad=10,
    )

    ax.axvline(
        0,
        color="black",
        linewidth=1.2,
    )

    ax.invert_yaxis()

    ax.legend(
        frameon=True,
        fontsize=legend_fontsize,
    )

    if text_x:
        xmin, xmax = min(text_x), max(text_x)
        pad = max((xmax - xmin) * 0.1, 5)
        ax.set_xlim(xmin - pad, xmax + pad)

    fig.tight_layout()

    save_fig(
        fig,
        PLOTS_DIR / "difference_LCIA.png",
    )

def plot_difference_water_land():
    cols = existing_columns(df_direct, ["Land (m2)", "Water (m3)"], "df_direct")

    data = aggregate_by_scenario(df_direct, cols)
    diff = pct_difference_from_baseline(data, cols)

    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(cols))
    height = 0.25
    colors = [PALETTE[s] for s in diff.index]

    for i, scen in enumerate(diff.index):
        bars = ax.barh(y + (i - 1) * height, diff.loc[scen], height,
                       label=scen, color=colors[i], edgecolor="white")
        for bar in bars:
            width = bar.get_width()
            offset = 2 if width >= 0 else -2
            ha = "left" if width >= 0 else "right"
            ax.text(width + offset, bar.get_y() + bar.get_height() / 2,
                    f"{width:.1f}%", va="center", ha=ha, fontsize=13, fontweight="bold")

    ax.set_xlabel("Difference from baseline (%)", fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(cols)
    ax.axvline(0, color="black", linewidth=1.2)
    ax.invert_yaxis()
    ax.legend(frameon=True)

    save_fig(fig, PLOTS_DIR / "difference_water_land.png")


# ============================================================
# 4. INTERMEDIATE CARRIERS
# ============================================================

def add_intermediate_carrier_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    optional_defaults = {
        "Carbon dioxide (kg)": 0,
        "Hydrogen (total) (kg)": 0,
        "Electricity (kWh)": 0,
        "Biogas (m3)": 0,
    }
    for col, default in optional_defaults.items():
        if col not in df.columns:
            warnings.warn(f"Missing {col}; filling with {default}.")
            df[col] = default

    df["Carbon dioxide (Mt)"] = df["Carbon dioxide (kg)"] / 1e9
    df["Hydrogen (Mt)"] = df["Hydrogen (total) (kg)"] / 1e9
    df["Electricity (TWh)"] = df["Electricity (kWh)"] / 1e9
    df["Biogas (bcm)"] = df["Biogas (m3)"] / 1e9

    return df


def plot_intermediate_carriers():
    data = add_intermediate_carrier_columns(df_direct)

    carriers = [
        "Carbon dioxide (Mt)",
        "Hydrogen (Mt)",
        "Electricity (TWh)",
        "Biogas (bcm)",
    ]

    agg = aggregate_by_scenario(data, carriers)

    fig, axes = plt.subplots(1, 4, figsize=(22, 8))
    axes = axes.flatten()

    for i, carrier in enumerate(carriers):
        ax = axes[i]
        vals = agg[carrier]
        ax.bar(agg.index, vals, color=plt.cm.Pastel1(i), edgecolor="white")
        ax.set_title(carrier, fontsize=18, fontweight="bold")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    save_fig(fig, PLOTS_DIR / "intermediate_carriers.png")


def plot_carriers_per_sector_normalised():
    data = df_direct.copy()

    for col in [
        "Methane (m3)", "Methane, as feedstock (m3)",
        "Coal for energy (kg)", "Coal as feedstock (kg)",
    ]:
        if col not in data.columns:
            data[col] = 0

    data["Methane (m3)"] = data["Methane (m3)"] + data["Methane, as feedstock (m3)"]
    data["Coal (kg)"] = data["Coal for energy (kg)"] + data["Coal as feedstock (kg)"]

    requested = existing_columns(
        data,
        [
            "Coal (kg)",
            "Methane (m3)",
            "Hydrogen (total) (kg)",
            "Carbon dioxide (kg)",
            "Electricity (kWh)",
            "Heat (MJ)",
        ],
        "df_direct"
    )

    require_columns(data, ["Database", "Sector"], "df_direct")

    sectors = sorted(data["Sector"].dropna().unique())
    sector_colors = dict(zip(sectors, plt.cm.Pastel1(np.linspace(0, 1, len(sectors)))))

    fig, axes = plt.subplots(2, 3, figsize=(24, 12))
    axes = axes.flatten()

    for i, carrier in enumerate(requested):
        ax = axes[i]

        temp = data.groupby(["Database", "Sector"], observed=False)[carrier].sum().reset_index()
        pivot = (
            temp.pivot(index="Database", columns="Sector", values=carrier)
            .reindex(SCENARIO_ORDER)
            .fillna(0)
        )
        row_sums = pivot.sum(axis=1).replace(0, np.nan)
        norm = pivot.div(row_sums, axis=0).fillna(0) * 100

        x = np.arange(len(norm))
        bottom = np.zeros(len(norm))

        for sector in sectors:
            if sector in norm.columns:
                vals = norm[sector].values
                ax.bar(x, vals, bottom=bottom, label=sector,
                       color=sector_colors[sector], edgecolor="white")
                for j, val in enumerate(vals):
                    if val > 5:
                        ax.text(j, bottom[j] + val / 2, f"{val:.1f}%",
                                ha="center", va="center", fontsize=11, fontweight="bold")
                bottom += vals

        ax.set_title(carrier, fontsize=16, fontweight="bold")
        ax.set_ylabel("Share (%)")
        ax.set_ylim(0, 110)
        ax.set_xticks(x)
        ax.set_xticklabels(norm.index, rotation=30, ha="right")

        if i == 0:
            ax.legend(loc="upper left", fontsize=10, title="Sectors")

    for j in range(len(requested), len(axes)):
        fig.delaxes(axes[j])

    save_fig(fig, PLOTS_DIR / "intermediate_carriers_per_sector.png")


# ============================================================
# 5. CLIMATE CHANGE PLOTS
# ============================================================

def plot_climate_per_sector_with_direct_transport(show_transport_direct=False):
    fossil_col = "climate change (kg CO2-Eq)"
    non_fossil_col = "Carbon dioxide, non-fossil (kg)"
    uptake_col = "Carbon dioxide (kg)"
    direct_col = "climate change (direct) (kg CO2-Eq)"

    required_cols = ["Database", "Sector", fossil_col, non_fossil_col, uptake_col]

    if show_transport_direct:
        required_cols.append(direct_col)

    require_columns(df_direct, required_cols, "df_direct")

    def cap_first(x):
        x = str(x)
        return x[:1].upper() + x[1:]

    data = df_direct.copy()

    climate_total_col = "Climate change, total accounting (kg CO2-Eq)"
    data[climate_total_col] = (
        data[fossil_col]
        + data[non_fossil_col]
        - data[uptake_col]
    )

    sector_data = (
        data.groupby(["Database", "Sector"], observed=False)[climate_total_col]
        .sum()
        .unstack(fill_value=0)
        .reindex(SCENARIO_ORDER)
        .fillna(0)
    )

    fig, ax = plt.subplots(figsize=(11, 10))

    x = np.arange(len(SCENARIO_ORDER))
    width = 0.6
    bottom = np.zeros(len(SCENARIO_ORDER))
    colors = plt.cm.Pastel1(np.linspace(0, 1, len(sector_data.columns)))

    sector_totals = sector_data.sum(axis=1).values

    for i, sector in enumerate(sector_data.columns):
        vals = sector_data[sector].values
        label = cap_first(sector)

        ax.bar(
            x,
            vals,
            width,
            bottom=bottom,
            label=label,
            color=colors[i],
            edgecolor="white"
        )

        # Share labels inside stacked segments
        for j, val in enumerate(vals):
            total = sector_totals[j]

            if total > 0 and val > 0:
                share = val / total * 100

                if share >= 5:
                    ax.text(
                        x[j],
                        bottom[j] + val / 2,
                        f"{share:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=14,
                        fontweight="bold"
                    )

        bottom += vals

    totals = list(sector_totals)
    xtick_positions = list(x)
    xtick_labels = list(SCENARIO_ORDER)

    if show_transport_direct:
        baseline_transport_direct = data.loc[
            (data["Database"] == "Baseline") &
            (data["Sector"] == "transport"),
            direct_col
        ].sum()

        direct_idx = len(SCENARIO_ORDER)

        ax.bar(
            direct_idx,
            baseline_transport_direct,
            width,
            color="#5E5E5E",
            edgecolor="black",
            hatch="//",
            label="Transport (direct)"
        )

        if baseline_transport_direct > 0:
            ax.text(
                direct_idx,
                baseline_transport_direct / 2,
                "100%",
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white"
            )

        totals.append(baseline_transport_direct)
        xtick_positions.append(direct_idx)
        xtick_labels.append("Transport direct\nemissions")

    max_total = max(totals)

    for i, total in enumerate(totals):
        ax.text(
            xtick_positions[i],
            total,
            f"{total:.2e}",
            ha="center",
            va="bottom",
            fontsize=14,
            fontweight="bold",
            clip_on=False
        )

    ax.set_ylabel("Climate change (kg CO$_2$-Eq)", fontweight="bold")
    ax.set_xticks(xtick_positions)
    ax.set_xticklabels(
        xtick_labels,
        ha="center"
    )

    ax.set_ylim(0, max_total * 1.03)
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    ax.legend(
        fontsize=14,
        loc="upper right",
        frameon=True
    )

    if show_transport_direct:
        filename = "climate_impact_with_direct.png"
    else:
        filename = "climate_impact_per_sector.png"

    save_fig(fig, PLOTS_DIR / filename)


def plot_climate_complete():
    needed = [
        "Database",
        "climate change (kg CO2-Eq)",
        "Carbon dioxide, non-fossil (kg)",
    ]
    require_columns(df_direct, needed, "df_direct")

    captured_dac_col = None
    for candidate in ["Carbon dioxide, captured (kg).1", "Carbon dioxide, captured (kg)"]:
        if candidate in df_direct.columns:
            captured_dac_col = candidate
            break

    if captured_dac_col is None:
        warnings.warn("No captured CO2 column found. DAC capture set to zero.")
        data = df_direct.copy()
        data["__DAC__"] = 0
        captured_dac_col = "__DAC__"
    else:
        data = df_direct.copy()

    agg = (
        data.groupby("Database", observed=False)
        .agg({
            "climate change (kg CO2-Eq)": "sum",
            "Carbon dioxide, non-fossil (kg)": "sum",
            captured_dac_col: "sum",
        })
        .reindex(SCENARIO_ORDER)
        .fillna(0)
    )

    plot_df = pd.DataFrame(index=agg.index)
    plot_df["Climate change (fossil)"] = agg["climate change (kg CO2-Eq)"] / 1e9
    plot_df["Climate change (non-fossil)"] = agg["Carbon dioxide, non-fossil (kg)"] / 1e9
    plot_df["Carbon capture (DAC)"] = -agg[captured_dac_col] / 1e9
    plot_df["Carbon capture (LULUCF)"] = -198.4

    pos_categories = ["Climate change (fossil)", "Climate change (non-fossil)"]
    neg_categories = ["Carbon capture (DAC)", "Carbon capture (LULUCF)"]
    all_categories = pos_categories + neg_categories

    colors = {
        "Climate change (fossil)": "#BDC3C7",
        "Climate change (non-fossil)": "#E5E8E8",
        "Carbon capture (DAC)": "#D7BDE2",
        "Carbon capture (LULUCF)": "#EBDEF0",
    }

    # Smaller figure, tighter x-spacing
    fig, ax = plt.subplots(figsize=(11.5, 8.5))

    x = np.arange(len(plot_df)) * 0.78
    width = 0.52

    bottom_pos = np.zeros(len(plot_df))
    bottom_neg = np.zeros(len(plot_df))

    for category in all_categories:
        vals = plot_df[category].values

        if category in pos_categories:
            ax.bar(
                x,
                vals,
                width,
                bottom=bottom_pos,
                label=category,
                color=colors[category],
                edgecolor="white"
            )
            bottom_pos += vals
        else:
            ax.bar(
                x,
                vals,
                width,
                bottom=bottom_neg,
                label=category,
                color=colors[category],
                edgecolor="white"
            )
            bottom_neg += vals

    # Smoother zero line
    ax.axhline(
        0,
        color="#777777",
        linewidth=1,
        alpha=0.8,
        zorder=1
    )

    total_pos = plot_df[pos_categories].sum(axis=1).values
    total_neg = plot_df[neg_categories].sum(axis=1).values
    net_total = total_pos + total_neg

    baseline_net = net_total[plot_df.index.get_loc("Baseline")]

    benchmark_values = {
        "Baseline": None,
        "EU policy": baseline_net - 840,
        "Biomass": 0,
        "Power-to-X": 0,
    }

    benchmark_labels = {
        "EU policy": "2030 target",
        "Biomass": "2050 target",
        "Power-to-X": "2050 target",
    }

    y_values_raw = (
        list(total_pos)
        + list(total_neg)
        + list(net_total)
        + [v for v in benchmark_values.values() if v is not None]
        + [0]
    )

    y_min_raw = min(y_values_raw)
    y_max_raw = max(y_values_raw)
    y_range_raw = y_max_raw - y_min_raw

    # Net tag below line, but not colliding
    net_label_offset = y_range_raw * 0.012

    # Arrows closer to the columns
    gap_label_offset = width * 0.55

    # Larger text
    fs_component = 17
    fs_net = 18
    fs_benchmark = 15
    fs_gap = 16
    fs_axis = 18
    fs_ticks = 16
    fs_legend = 12

    for i, scenario in enumerate(plot_df.index):
        xpos = x[i]

        # Positive total label
        ax.text(
            xpos,
            total_pos[i],
            f"{total_pos[i]:.0f}",
            ha="center",
            va="bottom",
            fontsize=fs_component,
            fontweight="bold",
            color="#7F8C8D"
        )

        # Negative total label
        ax.text(
            xpos,
            total_neg[i],
            f"{total_neg[i]:.0f}",
            ha="center",
            va="top",
            fontsize=fs_component,
            fontweight="bold",
            color="#8E44AD"
        )

        line_x = [xpos - width / 2, xpos + width / 2]

        # Net climate change line
        ax.plot(
            line_x,
            [net_total[i], net_total[i]],
            color="black",
            linewidth=3,
            linestyle="-",
            zorder=7
        )

        # Net climate change label BELOW the line
        ax.text(
            xpos,
            net_total[i] - net_label_offset,
            f"{net_total[i]:.0f}",
            ha="center",
            va="top",
            fontsize=fs_net,
            fontweight="bold",
            color="black",
            zorder=8
        )

        benchmark = benchmark_values.get(scenario)

        if benchmark is not None:
            # Benchmark dashed tick
            ax.plot(
                line_x,
                [benchmark, benchmark],
                color="black",
                linewidth=2.5,
                linestyle="--",
                zorder=7
            )

            # Benchmark label: 2030 below, 2050 above
            if scenario == "EU policy":
                benchmark_label_y = benchmark - net_label_offset * 0.75
                benchmark_label_va = "top"
            else:
                benchmark_label_y = benchmark + net_label_offset * 0.75
                benchmark_label_va = "bottom"

            ax.text(
                xpos,
                benchmark_label_y,
                benchmark_labels[scenario],
                ha="center",
                va=benchmark_label_va,
                fontsize=fs_benchmark,
                fontweight="bold",
                color="black",
                zorder=8
            )

            # Gap arrow closer to column
            arrow_x = xpos + gap_label_offset

            ax.annotate(
                "",
                xy=(arrow_x, benchmark),
                xytext=(arrow_x, net_total[i]),
                arrowprops=dict(
                    arrowstyle="<->",
                    color="black",
                    linewidth=1.2,
                    linestyle="--",
                    shrinkA=2,
                    shrinkB=2
                ),
                zorder=8
            )

            if scenario == "EU policy":
                gap = net_total[i] - benchmark
                gap_text = f"{gap:.0f}" if gap >= 0 else f"-{-gap:.0f}"

                ax.text(
                    arrow_x + width * 0.08,
                    (benchmark + net_total[i]) / 2,
                    gap_text,
                    ha="left",
                    va="center",
                    fontsize=fs_gap,
                    fontweight="bold",
                    color="black",
                    zorder=8
                )

    ax.set_ylabel("Climate change (Mt CO$_2$-Eq)", fontsize=fs_axis, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df.index, fontsize=fs_ticks)
    ax.tick_params(axis="y", labelsize=fs_ticks)

    ax.yaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    y_values = (
        list(total_pos)
        + list(total_neg)
        + list(net_total)
        + [v for v in benchmark_values.values() if v is not None]
    )

    y_min = min(y_values)
    y_max = max(y_values)
    y_range = y_max - y_min

    ax.set_ylim(
        y_min - y_range * 0.12,
        y_max + y_range * 0.10
    )

    # Tight x-limits to remove empty side space
    ax.set_xlim(x[0] - width * 0.85, x[-1] + width * 1.25)

    handles, labels = ax.get_legend_handles_labels()

    handles.extend([
        Line2D([0], [0], color="black", linewidth=3, linestyle="-"),
        Line2D([0], [0], color="black", linewidth=2.5, linestyle="--"),
    ])

    labels.extend([
        "Net climate change",
        "Scenario benchmark",
    ])

    ax.legend(
        handles=handles,
        labels=labels,
        fontsize=fs_legend,
        loc="lower left",
        frameon=True
    )

    save_fig(fig, PLOTS_DIR / "climate_impact_complete.png")

def plot_intermediate_carriers_vs_capacity_by_scenario(include_baseline=False):
    """
    Normalise intermediate-carrier requirements against production-capacity benchmarks.

    Benchmarks:
    - Carbon dioxide: 40 kt = 0.04 Mt
    - Hydrogen current: 20 kt = 0.02 Mt
    - Hydrogen optimistic 2030: 1.7 Mt
    - Electricity: 313 TWh, applied to additional demand relative to Baseline
    - Biogas: 22 bcm
    """

    required_cols = [
        "Database",
        "Carbon dioxide (kg)",
        "Hydrogen (total) (kg)",
        "Electricity (kWh)",
        "Biogas (m3)",
    ]
    require_columns(df_direct, required_cols, "df_direct")

    data = df_direct.copy()

    data["Carbon dioxide (Mt)"] = data["Carbon dioxide (kg)"] / 1e9
    data["Hydrogen (Mt)"] = data["Hydrogen (total) (kg)"] / 1e9
    data["Electricity (TWh)"] = data["Electricity (kWh)"] / 1e9
    data["Biogas (bcm)"] = data["Biogas (m3)"] / 1e9

    carriers = [
        "Carbon dioxide (Mt)",
        "Hydrogen (Mt)",
        "Electricity (TWh)",
        "Biogas (bcm)",
    ]

    agg = (
        data.groupby("Database", observed=False)[carriers]
        .sum()
        .reindex(SCENARIO_ORDER)
        .fillna(0)
    )

    # Capacity benchmarks
    co2_capacity_mt = 0.04
    h2_capacity_current_mt = 0.02
    h2_capacity_2030_mt = 1.7
    electricity_capacity_twh = 313
    biogas_capacity_bcm = 22

    baseline_electricity = agg.loc["Baseline", "Electricity (TWh)"]
    additional_electricity = (agg["Electricity (TWh)"] - baseline_electricity).clip(lower=0)

    ratios = pd.DataFrame(index=agg.index)
    ratios["CO$_2$"] = agg["Carbon dioxide (Mt)"] / co2_capacity_mt
    ratios["H$_2$"] = agg["Hydrogen (Mt)"] / h2_capacity_2030_mt
    ratios["Electricity\n(additional)"] = additional_electricity / electricity_capacity_twh
    ratios["Biogas"] = agg["Biogas (bcm)"] / biogas_capacity_bcm

    scenarios = SCENARIO_ORDER if include_baseline else SCENARIO_ORDER[1:]
    ratios = ratios.loc[scenarios]

    colors = {
        "CO$_2$": "#D7BDE2",
        "H$_2$": "#7FB3D5",
        "Electricity\n(additional)": "#F7D774",
        "Biogas": "#9BCF8A",
    }

    def format_times(value):
        if pd.isna(value) or value <= 0:
            return "0×"
        if value >= 1000:
            return f"{value:,.0f}×"
        if value >= 100:
            return f"{value:.0f}×"
        if value >= 10:
            return f"{value:.1f}×"
        if value >= 1:
            return f"{value:.1f}×"
        return f"{value:.2f}×"

    def times_tick_formatter(x, pos):
        if x <= 0:
            return ""
        if x >= 1000:
            return f"{x:,.0f}×"
        if x >= 1:
            return f"{x:g}×"
        return f"{x:g}×"

    positive_vals = ratios.values.flatten()
    positive_vals = positive_vals[np.isfinite(positive_vals) & (positive_vals > 0)]

    if len(positive_vals) == 0:
        ymin, ymax = 0.1, 10
    else:
        ymin = min(positive_vals.min() / 2, 0.05)
        ymax = max(positive_vals.max() * 2.2, 2)

    n = len(scenarios)

    if n == 3:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)

    axes = np.array(axes).flatten()

    for ax, scenario in zip(axes, scenarios):
        values = ratios.loc[scenario]
        x = np.arange(len(values))

        plot_values = values.replace(0, np.nan)

        ax.bar(
            x,
            plot_values.values,
            0.65,
            color=[colors[c] for c in values.index],
            edgecolor="white"
        )

        ax.axhline(
            1,
            color="black",
            linewidth=1.2,
            linestyle="--",
            zorder=1
        )

        for i, value in enumerate(values):
            if pd.isna(value) or value <= 0:
                ax.text(
                    i,
                    ymin * 1.25,
                    "0×",
                    ha="center",
                    va="bottom",
                    fontsize=12,
                    fontweight="bold"
                )
            else:
                ax.text(
                    i,
                    value * 1.18,
                    format_times(value),
                    ha="center",
                    va="bottom",
                    fontsize=12,
                    fontweight="bold"
                )

        ax.set_title(scenario, fontsize=16, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(values.index, fontsize=12)
        ax.set_yscale("log")
        ax.set_ylim(ymin, ymax)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(times_tick_formatter))
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Legend for benchmark line, placed inside the Biomass panel
    benchmark_handle = Line2D(
        [0],
        [0],
        color="black",
        linewidth=1.2,
        linestyle="--",
        label="Production capacity benchmark"
    )

    for ax, scenario in zip(axes, scenarios):
        if scenario == "Biomass":
            ax.legend(
                handles=[benchmark_handle],
                loc="upper center",
                fontsize=11,
                frameon=True
            )

    for ax in axes[len(scenarios):]:
        fig.delaxes(ax)

    axes[0].set_ylabel("Demand-to-capacity ratio (x)", fontsize=14, fontweight="bold")

    plt.tight_layout(rect=[0, 0.10, 1, 1])

    save_fig(fig, PLOTS_DIR / "intermediate_carriers_vs_capacity_by_scenario.png")


# ============================================================
# PORTABLE ORCHESTRATION
# ============================================================

def run_paper_plots(
    project_root: str | Path | None = None,
    results_dir: str | Path | None = None,
    demand_data_path: str | Path | None = None,
    plots_dir: str | Path | None = None,
    font_path: str | Path | None = None,
    check_scenarios: bool = True,
) -> list[Path]:
    """Load cleaned outputs and generate all figures from ``plots_remake.py``.

    Defaults
    --------
    - cleaned CSV files: ``<project root>/results/clean``
    - demand JSON: ``<project root>/scenario_configs/demand_data/demand_data_paper.json``
    - figures: ``<project root>/results/clean/plots``

    Returns
    -------
    list[pathlib.Path]
        Paths to the generated figures.
    """
    global PROJECT_ROOT, RESULTS_DIR, PLOTS_DIR, DEMAND_DATA_PATH
    global df_direct, df_indirect, df_final_energy

    PROJECT_ROOT = resolve_project_root(project_root)

    RESULTS_DIR = (
        Path(results_dir).expanduser().resolve()
        if results_dir is not None
        else PROJECT_ROOT / "results" / "clean"
    )
    DEMAND_DATA_PATH = (
        Path(demand_data_path).expanduser().resolve()
        if demand_data_path is not None
        else PROJECT_ROOT / "scenario_configs" / "demand_data" / "demand_data_paper.json"
    )
    PLOTS_DIR = (
        Path(plots_dir).expanduser().resolve()
        if plots_dir is not None
        else RESULTS_DIR / "plots"
    )
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    setup_font(font_path)

    df_direct = standardise_scenarios(
        read_csv_safe(RESULTS_DIR / "df_direct.csv", "df_direct")
    )
    df_indirect = standardise_scenarios(
        read_csv_safe(RESULTS_DIR / "df_indirect.csv", "df_indirect")
    )
    df_final_energy = standardise_scenarios(
        read_csv_safe(RESULTS_DIR / "df_final_energy.csv", "df_final_energy")
    )

    if check_scenarios:
        check_required_scenarios(df_direct)
        check_required_scenarios(df_indirect)
        check_required_scenarios(df_final_energy)

    plot_end_uses()
    plot_ger_direct_vs_indirect()
    plot_ger_renewables_vs_non()
    plot_ger_per_sector()
    plot_ger_per_use()
    plot_final_energy_composition()
    plot_ger_per_source()
    plot_difference_pes()
    plot_difference_pes_combined()
    plot_difference_lcia()
    plot_intermediate_carriers()
    plot_carriers_per_sector_normalised()
    plot_intermediate_carriers_vs_capacity_by_scenario(include_baseline=False)
    plot_climate_per_sector_with_direct_transport(show_transport_direct=False)
    plot_climate_complete()

    generated = [
        PLOTS_DIR / filename
        for filename in PAPER_PLOT_DESCRIPTIONS
        if (PLOTS_DIR / filename).exists()
    ]

    print(f"Plots saved in: {PLOTS_DIR}")
    return generated


def main() -> None:
    """Generate all paper figures using automatically resolved paths."""
    run_paper_plots()


if __name__ == "__main__":
    main()
