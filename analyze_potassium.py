"""
Potassium Food Sources Analyzer & Chart Generator
-------------------------------------------------
Reads ONE unified, store-accurate dataset (potassium_foods.csv — 104 foods
including produce, legumes, tubers, fish/seafood, lean meats, dairy, nuts/seeds,
dried fruits, and beverages), normalizes every food to per 1,000 mg K (1 g K).

Visual encoding:
  - X axis      : Total Calories per 1,000 mg K (kcal)
  - Y axis      : Weighted Fiber = Soluble + 5 * Insoluble (g per 1,000 mg K)
  - Bubble size : Grams of food needed for 1,000 mg K
  - Color       : Dark Green = High Oxalate (Harvard/OHF), bright colors = Category

Outputs:
  - charts/01_bubble_overview.png          : All 104 foods
  - charts/02_bubble_sweet_spot.png        : Sweet Spot Zoom
  - charts/03_easiest_sources_ranking.png  : Top 30 easiest sources stacked by limiting factors
  - potassium_ranking.csv                  : Full 104-food ranked export
  - index.html                             : Interactive browser explorer
"""

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np


# =============================================================================
# 1. CONFIGURABLE OPTIONS & WEIGHTS
# =============================================================================
TARGET_POTASSIUM_MG = 1000.0
GENERATE_PNGS = False  # Set True if you ever want static PNGs saved to charts/

WEIGHTS = {
    "insoluble_fiber": 5.0,  # 5x power to insoluble fiber (also sets Y = SF + 5*ISF)
    "soluble_fiber":   1.0,  # 1x power to soluble fiber
    "calories":        1.0,  # 1x power to total calories
    "grams":           1.0,  # 1x power to food weight / volume (g)
}

# Distinct dark green reserved strictly for High-Oxalate foods
HIGH_OXALATE_COLOR = "#14532D"

# Bright, distinct category palette for Low/Moderate-Oxalate foods
CATEGORY_COLORS = {
    "Greens":         "#84CC16",  # Bright lime
    "Vegetables":     "#14B8A6",  # Bright teal
    "Mushrooms":      "#A1887F",  # Warm taupe
    "Roots & Tubers": "#F59E0B",  # Amber gold
    "Legumes":        "#EC4899",  # Vivid pink-magenta
    "Fruits":         "#F97316",  # Orange-coral
    "Beverages":      "#06B6D4",  # Cyan
    "Dairy":          "#60A5FA",  # Sky blue
    "Fish & Seafood": "#1D4ED8",  # Royal blue
    "Concentrated":   "#BE123C",  # Rose burgundy
    "Dried Fruits":   "#8B5CF6",  # Violet purple
}

FACTOR_COLORS = {
    "Insoluble Fiber": "#D64045",
    "Food Weight":     "#2E86AB",
    "Calories":        "#F18F01",
    "Soluble Fiber":   "#2A9D8F",
}


def bubble_color(row: dict) -> str:
    if row["oxalate"] == "High":
        return HIGH_OXALATE_COLOR
    return CATEGORY_COLORS.get(row["category"], "#64748B")


# =============================================================================
# 2. DATA LOADING & CALCULATIONS
# =============================================================================
def load_and_calculate(csv_path: Path) -> tuple[list[dict], dict[str, float]]:
    rows = []
    isf_mult = WEIGHTS["insoluble_fiber"]

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            k_100 = float(r["Potassium (mg)"])
            cal_total_100 = float(r["Calories (kcal)"])
            fat_100 = float(r["Fat (g)"])
            carbs_100 = float(r["Total Carbs (g)"])
            prot_100 = float(r["Protein (g)"])
            tf_100 = float(r["Total Fiber (g)"])
            sf_100 = float(r["Soluble Fiber (g)"])
            isf_100 = float(r["Insoluble Fiber (g)"])

            net_carbs_100 = max(0.0, carbs_100 - tf_100)

            servings_100g = TARGET_POTASSIUM_MG / k_100
            grams_1gK = servings_100g * 100.0
            cal_total_1gK = servings_100g * cal_total_100
            fat_1gK = servings_100g * fat_100
            net_carbs_1gK = servings_100g * net_carbs_100
            prot_1gK = servings_100g * prot_100
            tf_1gK = servings_100g * tf_100
            sf_1gK = servings_100g * sf_100
            isf_1gK = servings_100g * isf_100
            wf_1gK = (sf_1gK / isf_mult) + isf_1gK  # Y = Soluble/5 + Insoluble (insoluble-eq grams)

            short_name = (
                r["Food Item"]
                .replace(" (raw, skin on)", "")
                .replace(" (raw, with skin)", " (raw)")
                .replace(" (baked, with skin)", " (baked)")
                .replace(" (baked, skin on)", " (baked)")
                .replace(" (packaged 100%)", "")
                .replace(" (sweet, raw)", "")
                .replace(" (shelled, cooked)", "")
                .replace(" (Atlantic, cooked)", "")
                .replace(" (light, cooked)", "")
                .replace(" (top round, cooked)", "")
                .replace(" (plain, lowfat)", " (lowfat)")
                .replace(" (fat-free)", "")
                .replace(" (dry roasted)", "")
                .replace(" (roasted)", "")
                .replace(" (cooked)", "")
                .replace(" (boiled)", "")
                .replace(" (raw)", "")
                .replace(" (canned)", "")
                .replace(" / Pak Choi", "")
                .replace(" / Cilantro", "")
                .replace(" (White/Crimini/Portobello, raw)", "")
                .replace(" Mushrooms", " Mush.")
            )

            rows.append({
                "food": r["Food Item"],
                "short_name": short_name,
                "category": r["Category"],
                "oxalate": r.get("Oxalate", "Low/Mod").strip(),
                "source_notes": r.get("Source Notes", ""),
                "k_100g": k_100,
                "cal_total_100g": cal_total_100,
                "fat_100g": fat_100,
                "carbs_100g": carbs_100,
                "net_carbs_100g": net_carbs_100,
                "prot_100g": prot_100,
                "tf_100g": tf_100,
                "sf_100g": sf_100,
                "isf_100g": isf_100,
                "grams_1gK": grams_1gK,
                "cal_total_1gK": cal_total_1gK,
                "cal_1gK": cal_total_1gK,
                "fat_1gK": fat_1gK,
                "net_carbs_1gK": net_carbs_1gK,
                "prot_1gK": prot_1gK,
                "tf_1gK": tf_1gK,
                "sf_1gK": sf_1gK,
                "isf_1gK": isf_1gK,
                "wf_1gK": wf_1gK,
            })

    # Dataset medians (for non-zero/typical scale; uses all foods)
    medians = {
        "grams":           float(np.median([r["grams_1gK"] for r in rows])),
        "cal_total":       float(np.median([r["cal_total_1gK"] for r in rows])),
        "calories":        float(np.median([r["cal_1gK"] for r in rows])),
        "soluble_fiber":   float(np.median([r["sf_1gK"] for r in rows if r["sf_1gK"] > 0])),
        "insoluble_fiber": float(np.median([r["isf_1gK"] for r in rows if r["isf_1gK"] > 0])),
        "weighted_fiber":  float(np.median([r["wf_1gK"] for r in rows if r["wf_1gK"] > 0])),
    }
    w_sum = sum(WEIGHTS.values())

    for r in rows:
        c_isf = (WEIGHTS["insoluble_fiber"] / w_sum) * (r["isf_1gK"] / medians["insoluble_fiber"])
        c_grams = (WEIGHTS["grams"] / w_sum) * (r["grams_1gK"] / medians["grams"])
        c_cal = (WEIGHTS["calories"] / w_sum) * (r["cal_1gK"] / medians["calories"])
        c_sf = (WEIGHTS["soluble_fiber"] / w_sum) * (r["sf_1gK"] / medians["soluble_fiber"])

        difficulty = c_isf + c_grams + c_cal + c_sf
        contribs = {
            "Insoluble Fiber": c_isf,
            "Food Weight":     c_grams,
            "Calories":        c_cal,
            "Soluble Fiber":   c_sf,
        }
        r["c_isf"] = c_isf
        r["c_grams"] = c_grams
        r["c_cal"] = c_cal
        r["c_sf"] = c_sf
        r["difficulty_score"] = difficulty
        r["main_factor"] = max(contribs, key=contribs.get)

    rows.sort(key=lambda d: d["difficulty_score"])
    for idx, r in enumerate(rows, start=1):
        r["rank"] = idx

    return rows, medians


def export_ranking_csv(rows: list[dict], out_path: Path) -> None:
    fieldnames = [
        "rank", "food", "category", "oxalate",
        "k_100g", "grams_1gK", "cal_total_1gK",
        "fat_1gK", "net_carbs_1gK", "prot_1gK",
        "sf_1gK", "isf_1gK", "wf_1gK", "tf_1gK",
        "c_isf", "c_grams", "c_cal", "c_sf",
        "difficulty_score", "main_factor", "source_notes",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            out = {k: (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in fieldnames}
            writer.writerow(out)


# =============================================================================
# 3. SMART LABEL PLACEMENT HELPER
# =============================================================================
def place_labels_without_overlap(
    ax,
    points: list[dict],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    fontsize: float = 7.6,
    max_iter: int = 300,
):
    """Iteratively repels text labels in normalized axis coordinates to avoid overlaps."""
    if not points:
        return

    xr = xlim[1] - xlim[0]
    yr = ylim[1] - ylim[0]

    ax_pts = np.array([[(p["x"] - xlim[0]) / xr, (p["y"] - ylim[0]) / yr] for p in points])
    angles = np.linspace(0.35, 2 * np.pi + 0.35, len(points), endpoint=False)
    labels = ax_pts.copy()
    for i, p in enumerate(points):
        if "offset" in p:
            labels[i, 0] += p["offset"][0]
            labels[i, 1] += p["offset"][1]
        else:
            r_offset = 0.025 + 0.008 * p.get("radius_norm", 0.5)
            labels[i, 0] += r_offset * math.cos(angles[i])
            labels[i, 1] += r_offset * math.sin(angles[i]) * 1.15

    widths = np.array([max(0.055, len(p["label"]) * 0.0053 * (fontsize / 8.0)) for p in points])
    heights = np.full(len(points), 0.028 * (fontsize / 8.0))

    for step in range(max_iter):
        moved = False
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                dx = labels[i, 0] - labels[j, 0]
                dy = labels[i, 1] - labels[j, 1]
                min_x = (widths[i] + widths[j]) * 0.57
                min_y = (heights[i] + heights[j]) * 0.82
                if abs(dx) < min_x and abs(dy) < min_y:
                    moved = True
                    ox = min_x - abs(dx)
                    oy = min_y - abs(dy)
                    if oy <= ox * 1.4:
                        push = (oy * 0.52 + 0.002) * (1 if dy >= 0 else -1)
                        labels[i, 1] += push
                        labels[j, 1] -= push
                    else:
                        push = (ox * 0.52 + 0.002) * (1 if dx >= 0 else -1)
                        labels[i, 0] += push
                        labels[j, 0] -= push

        for i in range(len(points)):
            for j in range(len(points)):
                dx = labels[i, 0] - ax_pts[j, 0]
                dy = labels[i, 1] - ax_pts[j, 1]
                min_x = widths[i] * 0.5 + 0.014
                min_y = heights[i] * 0.5 + 0.014
                if abs(dx) < min_x and abs(dy) < min_y:
                    moved = True
                    push_y = (min_y - abs(dy)) * 0.42 * (1 if dy >= 0 else -1)
                    push_x = (min_x - abs(dx)) * 0.20 * (1 if dx >= 0 else -1)
                    labels[i, 0] += push_x
                    labels[i, 1] += push_y

        for i in range(len(points)):
            dx = ax_pts[i, 0] - labels[i, 0]
            dy = ax_pts[i, 1] - labels[i, 1]
            dist = math.hypot(dx, dy)
            if dist > 0.045:
                labels[i, 0] += dx * 0.055
                labels[i, 1] += dy * 0.055

        for i in range(len(points)):
            labels[i, 0] = np.clip(labels[i, 0], widths[i] * 0.52 + 0.008, 0.992 - widths[i] * 0.52)
            labels[i, 1] = np.clip(labels[i, 1], heights[i] * 0.6 + 0.008, 0.985 - heights[i] * 0.6)

        if not moved and step > 30:
            break

    for i, p in enumerate(points):
        lx = xlim[0] + labels[i, 0] * xr
        ly = ylim[0] + labels[i, 1] * yr
        dist = math.hypot(labels[i, 0] - ax_pts[i, 0], labels[i, 1] - ax_pts[i, 1])
        arrow = (
            dict(arrowstyle="-", color="#64748B", lw=0.65, alpha=0.65, shrinkA=2, shrinkB=3)
            if dist > 0.020
            else None
        )
        ax.annotate(
            p["label"],
            xy=(p["x"], p["y"]),
            xytext=(lx, ly),
            fontsize=fontsize,
            fontweight=p.get("weight", "normal"),
            color=p.get("color", "#1E293B"),
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.80),
            arrowprops=arrow,
            zorder=6,
        )


# =============================================================================
# 4. CHART GENERATION
# =============================================================================
def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.facecolor": "#FAFBFD",
        "figure.facecolor": "#FFFFFF",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })


def build_color_legend_handles(subset: list[dict]) -> list[Line2D]:
    handles = [
        Line2D([0], [0], marker="o", color="w", label="High Oxalate (any category)",
               markerfacecolor=HIGH_OXALATE_COLOR, markeredgecolor="#052E16", markersize=9.2, markeredgewidth=1.1)
    ]
    for cat, col in CATEGORY_COLORS.items():
        if any(r["category"] == cat and r["oxalate"] != "High" for r in subset):
            handles.append(
                Line2D([0], [0], marker="o", color="w", label=cat,
                       markerfacecolor=col, markeredgecolor="#1E293B", markersize=8.4, markeredgewidth=0.7)
            )
    return handles


def chart_01_bubble_overview(rows: list[dict], out_path: Path) -> None:
    """All 104 foods: X=Total Calories, Y=Soluble+5*Insoluble, Size=Grams, Dark Green=High Oxalate."""
    fig, ax = plt.subplots(figsize=(16.0, 9.6), dpi=200)

    size_scale = 0.78
    for r in rows:
        is_ox = r["oxalate"] == "High"
        ax.scatter(
            r["cal_1gK"],
            r["wf_1gK"],
            s=r["grams_1gK"] * size_scale,
            color=bubble_color(r),
            alpha=0.86 if is_ox else 0.74,
            edgecolors="#052E16" if is_ox else "#1E293B",
            linewidths=1.1 if is_ox else 0.65,
            zorder=4 if is_ox else 3,
        )

    xlim = (-18, 600)
    ylim = (-1.5, 30)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, zorder=0)

    sweet_rect = mpatches.FancyBboxPatch(
        (0, -1.0), 235, 27.0,
        boxstyle="round,pad=0.02,rounding_size=1.8",
        facecolor="#ECFDF5", edgecolor="#10B981",
        linestyle="--", linewidth=1.35, alpha=0.38, zorder=1
    )
    ax.add_patch(sweet_rect)
    ax.text(
        246, 0.0, "← Sweet Spot Zone\n    (zoomed in Chart 02)",
        fontsize=8.3, fontweight="bold", color="#047857",
        ha="left", va="bottom", zorder=4
    )

    # Clear landmarks across every region & new food groups (bottom-left is zoomed in Chart 02)
    label_set = {
        "Halibut (cooked)",
        "Orange Juice (packaged 100%)",
        "Salmon (Atlantic, cooked)",
        "Blackstrap Molasses",
        "White Beans (cooked)",
        "Lentils (cooked)",
        "Chickpeas (cooked)",
        "Yam (cooked)",
        "Taro Root (cooked)",
        "Plantain (boiled)",
        "Avocado (raw)",
        "Raisins",
        "Dates (Medjool)",
        "Pomegranate (raw)",
        "Apple (raw, skin on)",
        "Pear (raw)",
        "Blackberries (raw)",
        "Blueberries (raw)",
        "Artichoke (raw)",
        "Watermelon (raw)",
    }

    pts = []
    for r in rows:
        if r["food"] in label_set:
            is_top = r["rank"] <= 6
            is_ox = r["oxalate"] == "High"
            lbl = f"#{r['rank']} {r['short_name']}" if is_top else r["short_name"]
            pts.append({
                "x": r["cal_1gK"],
                "y": r["wf_1gK"],
                "label": lbl,
                "weight": "bold" if (is_top or is_ox) else "normal",
                "color": HIGH_OXALATE_COLOR if is_ox else ("#0F172A" if is_top else "#334155"),
                "radius_norm": math.sqrt(r["grams_1gK"]) / 36.0,
            })

    place_labels_without_overlap(ax, pts, xlim, ylim, fontsize=7.8)

    cat_handles = build_color_legend_handles(rows)
    leg1 = ax.legend(
        handles=cat_handles, title="Color Key", loc="upper left",
        bbox_to_anchor=(1.015, 1.0),
        frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0, title_fontsize=9.0
    )
    ax.add_artist(leg1)

    size_values = [100, 300, 600, 1200]
    size_handles = [
        plt.scatter([], [], s=v * size_scale, color="#94A3B8", alpha=0.55,
                    edgecolors="#1E293B", linewidths=0.8, label=f"{v:,} g")
        for v in size_values
    ]
    ax.legend(
        handles=size_handles, title="Grams of Food\n(per 1,000 mg K)",
        loc="upper left", bbox_to_anchor=(1.015, 0.40),
        frameon=True, facecolor="white", edgecolor="#CBD5E1",
        labelspacing=1.7, borderpad=1.3, handletextpad=1.2, fontsize=8.2, title_fontsize=8.9
    )

    x_desc = "Total Calories"
    ax.set_xlabel(f"{x_desc} per 1,000 mg Potassium (kcal)  —  Lower is Easier", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Weighted Fiber per 1,000 mg K: Soluble + 5 × Insoluble (g)", fontsize=11, fontweight="bold", labelpad=8)
    fig.suptitle(
        f"All {len(rows)} Potassium Sources per 1,000 mg K: {x_desc} vs. Weighted Fiber",
        fontsize=13.5, fontweight="bold", y=0.974, color="#0F172A"
    )
    fig.text(
        0.5, 0.935,
        "Bubble Size = Grams of Food  |  Y = Soluble + 5 × Insoluble Fiber  |  Dark Green = High-Oxalate Foods (Harvard/OHF)",
        ha="center", fontsize=9.3, color="#475569"
    )

    plt.tight_layout(rect=[0, 0, 0.845, 0.92])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def chart_02_sweet_spot_zoom(rows: list[dict], out_path: Path) -> None:
    """Zoomed bubble chart of the low-calorie, low-weighted-fiber Sweet Spot."""
    fig, ax = plt.subplots(figsize=(16.4, 10.4), dpi=200)

    xlim = (10, 265)
    ylim = (-2.6, 26.5)

    size_scale = 1.22
    subset = [r for r in rows if xlim[0] <= r["cal_1gK"] <= xlim[1] and r["wf_1gK"] <= ylim[1]]

    for r in subset:
        is_ox = r["oxalate"] == "High"
        ax.scatter(
            r["cal_1gK"],
            r["wf_1gK"],
            s=r["grams_1gK"] * size_scale,
            color=bubble_color(r),
            alpha=0.88 if is_ox else 0.76,
            edgecolors="#052E16" if is_ox else ("#0F172A" if r["rank"] <= 15 else "#334155"),
            linewidths=1.3 if (is_ox or r["rank"] <= 15) else 0.7,
            zorder=4 if is_ox else 3,
        )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, zorder=0)

    # Label all top foods + key representatives without drowning the plot if >40 points
    # Keep top 20 + all new non-produce categories + all high-oxalate in view + spread of others
    pts = []
    for r in subset:
        is_top = r["rank"] <= 15
        is_ox = r["oxalate"] == "High"
        lbl = f"#{r['rank']} {r['short_name']} ({r['grams_1gK']:.0f}g)" if is_top else f"{r['short_name']} ({r['grams_1gK']:.0f}g)"
        pts.append({
            "x": r["cal_1gK"],
            "y": r["wf_1gK"],
            "label": lbl,
            "weight": "bold" if (is_top or is_ox) else "normal",
            "color": HIGH_OXALATE_COLOR if is_ox else ("#0F172A" if is_top else "#334155"),
            "radius_norm": math.sqrt(r["grams_1gK"]) / 26.0,
        })

    # Spread out Y=0 row (fish/meat/dairy/beverages) cleanly above and below Y=0
    y0_pts = sorted([p for p in pts if p["y"] <= 1.2], key=lambda p: p["x"])
    for idx, p in enumerate(y0_pts):
        y_dir = -0.048 if idx % 2 == 0 else 0.052 + (idx % 3) * 0.022
        x_nudge = ((idx % 3) - 1) * 0.018
        p["offset"] = (x_nudge, y_dir)

    place_labels_without_overlap(ax, pts, xlim, ylim, fontsize=7.1, max_iter=340)

    cat_handles = build_color_legend_handles(subset)
    leg1 = ax.legend(
        handles=cat_handles, title="Color Key", loc="upper left",
        bbox_to_anchor=(1.015, 1.0),
        frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.1, title_fontsize=9.0
    )
    ax.add_artist(leg1)

    size_values = [100, 300, 500, 700]
    size_handles = [
        plt.scatter([], [], s=v * size_scale, color="#94A3B8", alpha=0.55,
                    edgecolors="#1E293B", linewidths=0.8, label=f"{v} g")
        for v in size_values
    ]
    ax.legend(
        handles=size_handles, title="Grams of Food\n(per 1,000 mg K)",
        loc="upper left", bbox_to_anchor=(1.015, 0.42),
        frameon=True, facecolor="white", edgecolor="#CBD5E1",
        labelspacing=1.55, borderpad=1.2, handletextpad=1.1, fontsize=8.2, title_fontsize=8.9
    )

    x_desc = "Total Calories"
    ax.set_xlabel(f"{x_desc} per 1,000 mg Potassium (kcal)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("Weighted Fiber per 1,000 mg K: Soluble + 5 × Insoluble (g)", fontsize=11, fontweight="bold", labelpad=8)
    fig.suptitle(
        f"Sweet Spot Zoom ({x_desc}) — Y = Soluble + 5 × Insoluble, Dark Green = High Oxalate",
        fontsize=13.3, fontweight="bold", y=0.974, color="#0F172A"
    )
    fig.text(
        0.5, 0.937,
        f"Showing {len(subset)} easiest foods (grams needed for 1,000 mg K in parentheses)  |  Top 15 numbered & bolded",
        ha="center", fontsize=9.3, color="#475569"
    )

    plt.tight_layout(rect=[0, 0, 0.845, 0.922])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def chart_03_easiest_sources_ranking(rows: list[dict], medians: dict[str, float], out_path: Path) -> None:
    """Top 30 easiest potassium sources stacked by weighted limiting-factor score."""
    top = rows[:30][::-1]

    fig, ax = plt.subplots(figsize=(15.8, 11.8), dpi=200)
    y = np.arange(len(top))
    bar_h = 0.72

    c_isf = np.array([r["c_isf"] for r in top])
    c_grams = np.array([r["c_grams"] for r in top])
    c_cal = np.array([r["c_cal"] for r in top])
    c_sf = np.array([r["c_sf"] for r in top])

    cal_label = "Total Calories"

    ax.barh(y, c_isf, height=bar_h, color=FACTOR_COLORS["Insoluble Fiber"],
            label=f"Insoluble Fiber ({WEIGHTS['insoluble_fiber']:.0f}x weight)")
    ax.barh(y, c_grams, left=c_isf, height=bar_h, color=FACTOR_COLORS["Food Weight"],
            label=f"Food Weight / Grams ({WEIGHTS['grams']:.0f}x weight)")
    ax.barh(y, c_cal, left=c_isf + c_grams, height=bar_h, color=FACTOR_COLORS["Calories"],
            label=f"{cal_label} ({WEIGHTS['calories']:.0f}x weight)")
    ax.barh(y, c_sf, left=c_isf + c_grams + c_cal, height=bar_h, color=FACTOR_COLORS["Soluble Fiber"],
            label=f"Soluble Fiber ({WEIGHTS['soluble_fiber']:.0f}x weight)")

    labels = [
        f"#{r['rank']}  {r['short_name']} [High Oxalate]" if r["oxalate"] == "High" else f"#{r['rank']}  {r['short_name']}"
        for r in top
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    for tick, r in zip(ax.get_yticklabels(), top):
        tick.set_color(HIGH_OXALATE_COLOR if r["oxalate"] == "High" else "#1E293B")

    max_x = max(r["difficulty_score"] for r in top) * 1.72
    ax.set_xlim(0, max_x)
    ax.set_ylim(-0.75, len(top) + 0.15)
    ax.grid(True, axis="x", zorder=0)
    ax.set_axisbelow(True)

    for i, r in enumerate(top):
        info = (
            f"  {r['difficulty_score']:.2f}  "
            f"({r['grams_1gK']:.0f}g | {r['cal_total_1gK']:.0f} kcal | "
            f"SF+5xISF={r['wf_1gK']:.1f}g)"
        )
        ax.text(
            r["difficulty_score"], i, info,
            va="center", ha="left", fontsize=7.8,
            color=HIGH_OXALATE_COLOR if r["oxalate"] == "High" else "#334155",
            fontweight="bold" if r["oxalate"] == "High" else "normal"
        )

    ax.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.010), ncol=4,
        frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5
    )
    ax.set_xlabel("Weighted Limiting-Factor Difficulty Score per 1,000 mg K  (Lower = Easier)",
                  fontsize=10.8, fontweight="bold", labelpad=8)
    fig.suptitle(
        f"Top 30 Easiest Sources of 1,000 mg Potassium — {cal_label} & 5x Insoluble Fiber",
        fontsize=13.5, fontweight="bold", y=0.978, color="#0F172A"
    )
    fig.text(
        0.5, 0.948,
        "Dark Green labels = High-Oxalate foods",
        ha="center", fontsize=9.1, color="#475569"
    )

    plt.tight_layout(rect=[0, 0, 1, 0.932])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# =============================================================================
# 5. INTERACTIVE HTML EXPLORER
# =============================================================================
def generate_interactive_html(rows: list[dict], medians: dict[str, float], out_path: Path) -> None:
    data_json = json.dumps([
        {
            "food": r["food"],
            "short": r["short_name"],
            "cat": r["category"],
            "ox": r["oxalate"],
            "grams": round(r["grams_1gK"], 2),
            "calTot": round(r["cal_total_1gK"], 2),
            "fat": round(r["fat_1gK"], 2),
            "nc": round(r["net_carbs_1gK"], 2),
            "prot": round(r["prot_1gK"], 2),
            "sf": round(r["sf_1gK"], 2),
            "isf": round(r["isf_1gK"], 2),
            "k100": r["k_100g"],
            "calTot100": round(r["cal_total_100g"], 1),
            "fat100": round(r["fat_100g"], 1),
            "carbs100": round(r["carbs_100g"], 1),
            "nc100": round(r["net_carbs_100g"], 1),
            "prot100": round(r["prot_100g"], 1),
            "tf100": round(r["tf_100g"], 1),
            "sf100": round(r["sf_100g"], 1),
            "isf100": round(r["isf_100g"], 1),
            "src": r["source_notes"],
        }
        for r in rows
    ])
    colors_json = json.dumps(CATEGORY_COLORS)
    medians_json = json.dumps(medians)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Potassium Sources Explorer — {len(rows)} Foods (Per 1,000 mg K)</title>
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  html, body {{ margin: 0; height: 100%; background: #F5F5DC; color: #0F172A; }}
  .wrap {{ max-width: 1480px; margin: 0 auto; padding: 10px 18px 12px; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }}
  .topbar {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 3px; flex-shrink: 0; }}
  h1 {{ margin: 0; font-size: 19px; }}
  .sub {{ color: #475569; font-size: 12.2px; margin-bottom: 8px; flex-shrink: 0; }}
  .pop-wrap {{ position: relative; display: inline-flex; align-items: center; }}
  .pop-btn {{
    font-size: 11.8px; padding: 4px 10px; border-radius: 6px; border: 1px solid #CBD5E1;
    background: #F1F5F9; cursor: pointer; font-weight: 600; color: #0F172A; display: inline-flex; align-items: center; gap: 5px;
  }}
  .pop-btn:hover, .pop-btn.open {{ background: #0F766E; color: #fff; border-color: #0F766E; }}
  .corner-btn {{
    font-size: 11px; padding: 3px 9px; border-radius: 6px; border: 1px solid #CBD5E1;
    background: #F1F5F9; cursor: pointer; font-weight: 600; color: #334155;
    display: inline-flex; align-items: center; gap: 5px; transition: all .15s;
  }}
  .corner-btn:hover {{ background: #E2E8F0; color: #0F172A; }}
  .corner-btn.active {{ background: #0F766E; color: #fff; border-color: #0F766E; }}
  .grad-swatch {{
    width: 18px; height: 8px; border-radius: 999px; display: inline-block;
    background: linear-gradient(90deg, #16A34A, #EAB308, #DC2626);
  }}
  .popover {{
    position: absolute; top: calc(100% + 6px); right: 0; z-index: 50; display: none;
    background: #fff; border: 1px solid #CBD5E1; border-radius: 10px; padding: 12px;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.16);
  }}
  .popover.open {{ display: block; }}
  .pop-cats {{ width: 320px; }}
  .pop-ranks {{ width: 270px; }}
  .pop-hdr {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; font-size: 12px; font-weight: 700; color: #334155; }}
  .pop-mini {{ font-size: 11px; padding: 2px 7px; border-radius: 5px; border: 1px solid #CBD5E1; background: #F8FAFC; cursor: pointer; color: #475569; font-weight: 600; }}
  .pop-mini:hover {{ background: #E2E8F0; }}
  .ctrl {{ margin-bottom: 10px; }}
  .ctrl:last-child {{ margin-bottom: 0; }}
  .ctrl label {{ display: flex; justify-content: space-between; font-size: 12px; font-weight: 600; margin-bottom: 4px; color: #334155; }}
  .ctrl span.val {{ color: #0F766E; font-weight: 700; }}
  .ctrl input[type=range] {{ width: 100%; accent-color: #0F766E; cursor: pointer; margin: 0; }}
  .cats {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .cat-btn {{
    border: 1px solid #CBD5E1; background: #fff; border-radius: 999px;
    padding: 3px 10px; font-size: 11.4px; font-weight: 600; cursor: pointer;
    display: flex; align-items: center; gap: 5px; transition: opacity .15s;
  }}
  .cat-btn.ox-btn {{ border-color: {HIGH_OXALATE_COLOR}; background: #ECFDF5; color: {HIGH_OXALATE_COLOR}; }}
  .cat-btn.off {{ opacity: 0.35; text-decoration: line-through; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex-shrink: 0; }}
  .grid {{ display: grid; grid-template-columns: 1.5fr 1fr; gap: 14px; flex: 1; min-height: 0; align-items: stretch; }}
  .card {{ background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; padding: 10px 14px; position: relative; display: flex; flex-direction: column; min-height: 0; height: 100%; }}
  .card h2 {{ margin: 0 0 6px; font-size: 14px; color: #0F172A; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; flex-shrink: 0; }}
  .search-inp {{ flex: 1; min-width: 100px; max-width: 200px; font-size: 11.8px; padding: 4px 8px; border-radius: 6px; border: 1px solid #CBD5E1; background: #F8FAFC; color: #0F172A; outline: none; font-weight: 500; }}
  .search-inp::placeholder {{ color: #64748B; }}
  .search-inp:focus {{ border-color: #0F766E; background: #fff; }}
  .zoom-ctrl {{ display: inline-flex; align-items: center; gap: 6px; }}
  .zoom-btn {{ font-size: 14px; width: 26px; height: 26px; border-radius: 6px; border: 1px solid #CBD5E1; background: #F1F5F9; cursor: pointer; font-weight: 700; color: #0F172A; line-height: 1; }}
  .zoom-btn:hover:not(:disabled) {{ background: #0F766E; color: #fff; border-color: #0F766E; }}
  .zoom-btn:disabled {{ opacity: 0.35; cursor: not-allowed; }}
  .zoom-lbl {{ font-size: 11.5px; color: #475569; font-weight: 600; text-align: center; padding: 0 2px; }}
  canvas {{ width: 100%; flex: 1; min-height: 0; display: block; cursor: crosshair; }}
  #tooltip {{
    position: fixed; pointer-events: none; display: none; z-index: 99;
    background: rgba(15, 23, 42, 0.96); color: #F8FAFC; padding: 10px 12px;
    border-radius: 8px; font-size: 12.2px; line-height: 1.5; max-width: 315px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.24);
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.8px; }}
  th {{ text-align: left; padding: 6px 5px; border-bottom: 2px solid #E2E8F0; color: #475569; font-weight: 700; position: sticky; top: 0; background: #fff; z-index: 2; }}
  td {{ padding: 4.5px 5px; border-bottom: 1px solid #F1F5F9; }}
  tbody tr {{ cursor: pointer; transition: background 0.1s; }}
  tbody tr.hl {{ background: #CCFBF1 !important; box-shadow: inset 3px 0 0 #0F766E; }}
  .tbl-wrap {{ flex: 1; min-height: 0; overflow-y: auto; }}
  .ox-tag {{ display: inline-block; padding: 1px 6px; border-radius: 999px; font-size: 10px; font-weight: 700; background: {HIGH_OXALATE_COLOR}; color: #fff; margin-left: 4px; }}
  @media (max-width: 1040px) {{
    html, body {{ height: auto; }}
    .wrap {{ height: auto; overflow: visible; }}
    .grid {{ grid-template-columns: 1fr; flex: none; }}
    .card {{ height: auto; }}
    canvas {{ height: 440px; flex: none; }}
    .tbl-wrap {{ max-height: 420px; flex: none; }}
  }}
  html.dark, html.dark body {{ background: #0B1120; color: #E2E8F0; }}
  html.dark .sub {{ color: #94A3B8; }}
  html.dark .ox-legend {{ color: #4ADE80 !important; }}
  html.dark .card {{ background: #1E293B; border-color: #334155; }}
  html.dark .card h2 {{ color: #F1F5F9; }}
  html.dark .search-inp {{ background: #0F172A; border-color: #334155; color: #E2E8F0; }}
  html.dark .search-inp::placeholder {{ color: #94A3B8; }}
  html.dark .search-inp:focus {{ border-color: #2DD4BF; background: #0F172A; }}
  html.dark .pop-btn, html.dark .corner-btn, html.dark .zoom-btn {{ background: #0F172A; border-color: #334155; color: #E2E8F0; }}
  html.dark .pop-btn:hover, html.dark .pop-btn.open, html.dark .corner-btn.active, html.dark .zoom-btn:hover:not(:disabled) {{ background: #0F766E; border-color: #0F766E; color: #fff; }}
  html.dark .corner-btn:hover:not(.active) {{ background: #334155; color: #F8FAFC; }}
  html.dark .zoom-lbl {{ color: #94A3B8; }}
  html.dark .popover {{ background: #1E293B; border-color: #334155; box-shadow: 0 12px 30px rgba(0,0,0,0.5); }}
  html.dark .pop-hdr, html.dark .ctrl label {{ color: #E2E8F0; }}
  html.dark .pop-mini {{ background: #0F172A; border-color: #334155; color: #CBD5E1; }}
  html.dark .pop-mini:hover {{ background: #334155; }}
  html.dark .cat-btn {{ background: #0F172A; border-color: #334155; color: #E2E8F0; }}
  html.dark .cat-btn.ox-btn {{ background: #064E3B; border-color: #10B981; color: #A7F3D0; }}
  html.dark th {{ background: #1E293B; border-bottom-color: #334155; color: #94A3B8; }}
  html.dark td {{ border-bottom-color: #334155; color: #E2E8F0; }}
  html.dark tbody tr.hl {{ background: #134E4A !important; box-shadow: inset 3px 0 0 #2DD4BF; }}
  html.dark #tooltip {{ background: rgba(2, 6, 23, 0.96); border: 1px solid #334155; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <h1>Potassium Sources Explorer — {len(rows)} Foods (per 1,000 mg K)</h1>
    <div style="display:inline-flex;align-items:center;gap:6px;">
      <button class="corner-btn" id="colorRankBtn" title="Toggle bubble color between Category and Rank (Green → Red)">
        <span class="grad-swatch"></span>Color by Rank
      </button>
      <button class="corner-btn" id="themeBtn" title="Toggle Dark Theme">🌙 Dark</button>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>
        <span id="chartTitle">Circle Size = Grams of Food needed for 1000mg of potasium</span>
        <div style="display:inline-flex;align-items:center;gap:8px;">
          <div class="zoom-ctrl">
            <button class="zoom-btn" id="zoomOut" title="Zoom out from origin">−</button>
            <span class="zoom-lbl" id="zoomLbl">zoom</span>
            <button class="zoom-btn" id="zoomIn" title="Zoom in toward origin">+</button>
          </div>
          <div class="pop-wrap" id="catPopWrap">
            <button class="pop-btn" id="catPopBtn">Categories ▾</button>
            <div class="popover pop-cats" id="catPop">
              <div class="pop-hdr">
                <span>Filter Categories</span>
                <span style="display:inline-flex;gap:4px;">
                  <button class="pop-mini" id="catAll">All</button>
                  <button class="pop-mini" id="catNone">None</button>
                </span>
              </div>
              <div class="cats" id="cats"></div>
            </div>
          </div>
        </div>
      </h2>
      <canvas id="chart"></canvas>
    </div>
    <div class="card">
      <h2>
        <span>K Foods Rank</span>
        <input type="search" id="foodSearch" class="search-inp" placeholder="search food" aria-label="Search food" />
        <div class="pop-wrap" id="rankPopWrap">
          <button class="pop-btn" id="rankPopBtn">⚙ Rank Set ▾</button>
          <div class="popover pop-ranks" id="rankPop">
            <div class="pop-hdr">
              <span>Ranking Weights</span>
              <button class="pop-mini" id="rankReset">Reset</button>
            </div>
            <div class="ctrl">
              <label>Fiber Power (SF/5 + ISF) <span class="val" id="v-fib">5.0x</span></label>
              <input type="range" id="w-fib" min="0" max="10" step="0.5" value="5" />
            </div>
            <div class="ctrl">
              <label>Food Weight (g) Power <span class="val" id="v-grams">2.0x</span></label>
              <input type="range" id="w-grams" min="0" max="10" step="0.5" value="2" />
            </div>
            <div class="ctrl">
              <label>Calories Power <span class="val" id="v-cal">9.0x</span></label>
              <input type="range" id="w-cal" min="0" max="10" step="0.5" value="9" />
            </div>
          </div>
        </div>
      </h2>
      <div class="tbl-wrap">
        <table>
          <thead>
            <tr><th>#</th><th>Food</th><th>g</th><th id="calColHdr">kcal</th><th>Fiber</th><th>Score</th></tr>
          </thead>
          <tbody id="tbody"></tbody>
        </table>
      </div>
    </div>
  </div>
</div>
<div id="tooltip"></div>

<script>
const RAW = {data_json};
const COLORS = {colors_json};
const OX_COLOR = "{HIGH_OXALATE_COLOR}";
const MED = {medians_json};

const ZOOM_LEVELS = [
  {{ xMax: 600, yMax: 30, xStep: 100, yStep: 5,  rScale: 0.54 }},
  {{ xMax: 400, yMax: 30, xStep: 50,  yStep: 5,  rScale: 0.62 }},
  {{ xMax: 265, yMax: 25, xStep: 50,  yStep: 5,  rScale: 0.72 }},
  {{ xMax: 165, yMax: 15, xStep: 25,  yStep: 3,  rScale: 0.84 }},
  {{ xMax: 110, yMax: 8,  xStep: 20,  yStep: 2,  rScale: 0.98 }},
];

let activeCats = new Set(Object.keys(COLORS));
let showHighOx = true;
let colorByRank = false;
let zoomIdx = 0; // Start fully zoomed out (600 kcal x 30g)
let hoveredFood = null;
let computed = [];
let renderedPts = [];

const catsDiv = document.getElementById("cats");

const oxBtn = document.createElement("button");
oxBtn.className = "cat-btn ox-btn";
oxBtn.innerHTML = `<span class="dot" style="background:${{OX_COLOR}}"></span>High Oxalate (click to hide)`;
oxBtn.onclick = () => {{
  showHighOx = !showHighOx;
  oxBtn.classList.toggle("off", !showHighOx);
  oxBtn.innerHTML = `<span class="dot" style="background:${{OX_COLOR}}"></span>` + (showHighOx ? "High Oxalate (click to hide)" : "High Oxalate (hidden)");
  update();
}};
catsDiv.appendChild(oxBtn);

for (const [cat, col] of Object.entries(COLORS)) {{
  const btn = document.createElement("button");
  btn.className = "cat-btn";
  btn.dataset.cat = cat;
  btn.innerHTML = `<span class="dot" style="background:${{col}}"></span>${{cat}}`;
  btn.onclick = () => {{
    if (activeCats.has(cat)) {{ activeCats.delete(cat); btn.classList.add("off"); }}
    else {{ activeCats.add(cat); btn.classList.remove("off"); }}
    update();
  }};
  catsDiv.appendChild(btn);
}}

// Popups: Categories & Rank Set
const catPop = document.getElementById("catPop");
const catPopBtn = document.getElementById("catPopBtn");
const rankPop = document.getElementById("rankPop");
const rankPopBtn = document.getElementById("rankPopBtn");

catPopBtn.onclick = (e) => {{
  e.stopPropagation();
  const open = !catPop.classList.contains("open");
  rankPop.classList.remove("open"); rankPopBtn.classList.remove("open");
  catPop.classList.toggle("open", open); catPopBtn.classList.toggle("open", open);
}};
rankPopBtn.onclick = (e) => {{
  e.stopPropagation();
  const open = !rankPop.classList.contains("open");
  catPop.classList.remove("open"); catPopBtn.classList.remove("open");
  rankPop.classList.toggle("open", open); rankPopBtn.classList.toggle("open", open);
}};
catPop.onclick = (e) => e.stopPropagation();
rankPop.onclick = (e) => e.stopPropagation();
document.addEventListener("click", () => {{
  catPop.classList.remove("open"); catPopBtn.classList.remove("open");
  rankPop.classList.remove("open"); rankPopBtn.classList.remove("open");
}});

document.getElementById("catAll").onclick = () => {{
  activeCats = new Set(Object.keys(COLORS));
  showHighOx = true;
  oxBtn.classList.remove("off");
  oxBtn.innerHTML = `<span class="dot" style="background:${{OX_COLOR}}"></span>High Oxalate`;
  catsDiv.querySelectorAll("[data-cat]").forEach(b => b.classList.remove("off"));
  update();
}};
document.getElementById("catNone").onclick = () => {{
  activeCats.clear();
  catsDiv.querySelectorAll("[data-cat]").forEach(b => b.classList.add("off"));
  update();
}};
document.getElementById("rankReset").onclick = () => {{
  document.getElementById("w-fib").value = 5;
  document.getElementById("w-grams").value = 2;
  document.getElementById("w-cal").value = 9;
  update();
}};

const colorRankBtn = document.getElementById("colorRankBtn");
colorRankBtn.onclick = () => {{
  colorByRank = !colorByRank;
  colorRankBtn.classList.toggle("active", colorByRank);
  update();
}};

const themeBtn = document.getElementById("themeBtn");
function applyTheme(dark) {{
  document.documentElement.classList.toggle("dark", dark);
  themeBtn.classList.toggle("active", dark);
  themeBtn.textContent = dark ? "☀️ Light" : "🌙 Dark";
  try {{ localStorage.setItem("potassium_dark_theme", dark ? "1" : "0"); }} catch (_) {{}}
}}
themeBtn.onclick = () => {{
  applyTheme(!document.documentElement.classList.contains("dark"));
  draw();
}};
try {{ applyTheme(localStorage.getItem("potassium_dark_theme") === "1"); }} catch (_) {{}}

function rankColor(rank, total) {{
  const t = total > 1 ? (rank - 1) / (total - 1) : 0;
  // Smooth 3-stop gradient: Green (#16A34A) -> Yellow (#EAB308) -> Red (#DC2626)
  const c0 = t < 0.5 ? [22, 163, 74] : [234, 179, 8];
  const c1 = t < 0.5 ? [234, 179, 8] : [220, 38, 38];
  const u = t < 0.5 ? t * 2 : (t - 0.5) * 2;
  const hex = [0, 1, 2].map(i => Math.round(c0[i] + (c1[i] - c0[i]) * u).toString(16).padStart(2, "0")).join("");
  return "#" + hex;
}}

function syncZoomUI() {{
  document.getElementById("zoomOut").disabled = zoomIdx === 0;
  document.getElementById("zoomIn").disabled = zoomIdx === ZOOM_LEVELS.length - 1;
}}

document.getElementById("zoomOut").onclick = () => {{
  if (zoomIdx > 0) {{ zoomIdx--; syncZoomUI(); draw(); }}
}};
document.getElementById("zoomIn").onclick = () => {{
  if (zoomIdx < ZOOM_LEVELS.length - 1) {{ zoomIdx++; syncZoomUI(); draw(); }}
}};

["w-fib", "w-grams", "w-cal"].forEach(id => document.getElementById(id).addEventListener("input", update));

function update() {{
  const wFib = parseFloat(document.getElementById("w-fib").value);
  const wGrams = parseFloat(document.getElementById("w-grams").value);
  const wCal = parseFloat(document.getElementById("w-cal").value);
  const wSum = (wFib + wGrams + wCal) || 1;
  const medCal = MED.cal_total;

  document.getElementById("v-fib").textContent = wFib.toFixed(1) + "x";
  document.getElementById("v-grams").textContent = wGrams.toFixed(1) + "x";
  document.getElementById("v-cal").textContent = wCal.toFixed(1) + "x";

  computed = RAW.filter(d => activeCats.has(d.cat) && (showHighOx || d.ox !== "High")).map(d => {{
    const cal = d.calTot;
    const wf = (d.sf / 5.0) + d.isf;
    const cFib = (wFib / wSum) * (wf / MED.weighted_fiber);
    const cGrams = (wGrams / wSum) * (d.grams / MED.grams);
    const cCal = (wCal / wSum) * (cal / medCal);
    const score = cFib + cGrams + cCal;
    return {{ ...d, cal, wf, score, fill: d.ox === "High" ? OX_COLOR : COLORS[d.cat] }};
  }}).sort((a, b) => a.score - b.score);

  computed.forEach((d, i) => {{
    d.rank = i + 1;
    if (colorByRank) d.fill = rankColor(d.rank, computed.length);
  }});
  syncZoomUI();
  renderTable();
  draw();
}}

document.getElementById("foodSearch").addEventListener("input", renderTable);

function renderTable() {{
  const tb = document.getElementById("tbody");
  const q = (document.getElementById("foodSearch").value || "").trim().toLowerCase();
  const rows = q
    ? computed.filter(d => d.food.toLowerCase().includes(q) || d.short.toLowerCase().includes(q))
    : computed;
  if (!rows.length) {{
    tb.innerHTML = '<tr><td colspan="6" style="text-align:center;color:#64748B;padding:14px;">No matching foods</td></tr>';
    return;
  }}
  tb.innerHTML = rows.map(d => `
    <tr data-food="${{d.food.replace(/"/g, '&quot;')}}" class="${{d.food === hoveredFood ? 'hl' : ''}}">
      <td><b>${{d.rank}}</b></td>
      <td><span class="dot" style="background:${{d.fill}};margin-right:5px"></span>${{d.short}}${{d.ox === "High" ? '<span class="ox-tag">High Ox</span>' : ''}}</td>
      <td>${{d.grams.toFixed(0)}}</td>
      <td>${{d.cal.toFixed(0)}}</td>
      <td>${{d.wf.toFixed(1)}}</td>
      <td><b>${{d.score.toFixed(2)}}</b></td>
    </tr>
  `).join("");
}}

function setHover(food, fromTable) {{
  if (hoveredFood === food) return;
  hoveredFood = food;
  const rows = document.querySelectorAll("#tbody tr");
  for (const tr of rows) {{
    const match = food && tr.dataset.food === food;
    tr.classList.toggle("hl", !!match);
    if (match && !fromTable) {{
      tr.scrollIntoView({{ block: "nearest", behavior: "smooth" }});
    }}
  }}
  draw();
}}

document.getElementById("tbody").addEventListener("mouseover", (e) => {{
  const tr = e.target.closest("tr");
  if (tr) setHover(tr.dataset.food, true);
}});
document.getElementById("tbody").addEventListener("mouseleave", () => setHover(null, true));

const canvas = document.getElementById("chart");
const ctx = canvas.getContext("2d");

function draw() {{
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const W = rect.width, H = rect.height;
  const pad = {{ l: 58, r: 24, t: 22, b: 48 }};
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  const z = ZOOM_LEVELS[zoomIdx];
  const xMax = z.xMax;
  const yMax = z.yMax;
  const yMin = -yMax * 0.06;
  const xMap = x => pad.l + (x / xMax) * pw;
  const yMap = y => pad.t + ph - ((y - yMin) / (yMax - yMin)) * ph;

  const dark = document.documentElement.classList.contains("dark");
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = dark ? "#0F172A" : "#FAFBFD";
  ctx.fillRect(pad.l, pad.t, pw, ph);

  ctx.strokeStyle = dark ? "#273549" : "#E2E8F0"; ctx.lineWidth = 1;
  ctx.fillStyle = dark ? "#94A3B8" : "#64748B"; ctx.font = "11px sans-serif";
  for (let x = 0; x <= xMax; x += z.xStep) {{
    const px = xMap(x);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
    ctx.textAlign = "center"; ctx.fillText(x, px, pad.t + ph + 16);
  }}
  for (let y = 0; y <= yMax; y += z.yStep) {{
    const py = yMap(y);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    ctx.textAlign = "right"; ctx.fillText(y.toFixed(0) + "g", pad.l - 8, py + 4);
  }}

  ctx.fillStyle = dark ? "#E2E8F0" : "#1E293B"; ctx.font = "bold 12px sans-serif"; ctx.textAlign = "center";
  ctx.fillText("Total Calories per 1,000 mg K (kcal)", pad.l + pw / 2, H - 10);
  ctx.save(); ctx.translate(16, pad.t + ph / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText("Soluble / 5 + Insoluble Fiber (g)", 0, 0); ctx.restore();

  renderedPts = [];
  const visible = computed.filter(d => d.cal <= xMax && d.wf <= yMax);
  // Draw largest (more transparent) circles first so smaller (more opaque) circles sit cleanly on top
  const drawOrder = [...visible].sort((a, b) => b.grams - a.grams);

  for (const d of drawOrder) {{
    const cx = xMap(d.cal), cy = yMap(d.wf);
    const r = Math.sqrt(d.grams) * z.rScale;
    const t = Math.min(1, Math.max(0, (d.grams - 68) / (750 - 68)));
    const alpha = Math.round((0.95 - t * 0.67) * 255).toString(16).padStart(2, "0");

    ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = d.fill + alpha;
    ctx.fill();
    renderedPts.push({{ ...d, cx, cy, r }});
  }}

  // Draw top 12 labels on top of all circles
  let hlPt = null;
  ctx.save();
  ctx.font = "bold 8.5px sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.lineJoin = "round";
  ctx.lineWidth = 2.5;
  ctx.strokeStyle = dark ? "#0F172A" : "#FFFFFF";
  ctx.fillStyle = dark ? "#F8FAFC" : "#000000";
  for (const p of renderedPts) {{
    if (p.food === hoveredFood) hlPt = p;
    if (p.rank <= 12 && p.food !== hoveredFood) {{
      const lbl = `${{p.rank}}.${{p.short}}`;
      ctx.strokeText(lbl, p.cx, p.cy);
      ctx.fillText(lbl, p.cx, p.cy);
    }}
  }}
  ctx.restore();

  // Highlighted circle & label on top of everything
  if (hlPt) {{
    ctx.beginPath(); ctx.arc(hlPt.cx, hlPt.cy, hlPt.r + 3.5, 0, Math.PI * 2);
    ctx.strokeStyle = dark ? "#2DD4BF" : "#0F766E"; ctx.lineWidth = 3; ctx.stroke();
    ctx.beginPath(); ctx.arc(hlPt.cx, hlPt.cy, hlPt.r, 0, Math.PI * 2);
    ctx.fillStyle = hlPt.fill; ctx.fill();
    ctx.strokeStyle = dark ? "#0F172A" : "#FFFFFF"; ctx.lineWidth = 1.8; ctx.stroke();

    const lbl = `#${{hlPt.rank}} ${{hlPt.short}}`;
    ctx.font = "bold 11px sans-serif";
    const tw = ctx.measureText(lbl).width + 10;
    const lx = Math.max(pad.l + tw / 2, Math.min(hlPt.cx, pad.l + pw - tw / 2));
    const ly = Math.max(pad.t + 14, hlPt.cy - hlPt.r - 12);
    ctx.fillStyle = dark ? "#F8FAFC" : "#0F172A";
    ctx.beginPath(); ctx.roundRect(lx - tw / 2, ly - 10, tw, 18, 5); ctx.fill();
    ctx.fillStyle = dark ? "#0F172A" : "#FFFFFF"; ctx.textAlign = "center";
    ctx.fillText(lbl, lx, ly + 3);
  }} else if (hoveredFood) {{
    const off = computed.find(d => d.food === hoveredFood);
    if (off) {{
      const msg = `#${{off.rank}} ${{off.short}} (${{off.cal.toFixed(0)}} kcal, ${{off.wf.toFixed(1)}}g) is outside current zoom — click − to zoom out`;
      ctx.font = "600 11px sans-serif";
      const mw = ctx.measureText(msg).width + 14;
      ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
      ctx.beginPath(); ctx.roundRect(pad.l + pw - mw - 8, pad.t + 8, mw, 22, 6); ctx.fill();
      ctx.fillStyle = "#F8FAFC"; ctx.textAlign = "right";
      ctx.fillText(msg, pad.l + pw - 15, pad.t + 23);
    }}
  }}

  // Reverse renderedPts so hover hit-testing prioritizes smaller top-layer circles
  renderedPts.reverse();
}}

const tip = document.getElementById("tooltip");
canvas.addEventListener("mousemove", (e) => {{
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  let hit = null, bestD = Infinity;
  for (const p of renderedPts) {{
    const dist = Math.hypot(mx - p.cx, my - p.cy);
    if (dist <= Math.max(p.r, 10) && dist < bestD) {{ bestD = dist; hit = p; }}
  }}
  setHover(hit ? hit.food : null, false);
  if (hit) {{
    const oxBadge = hit.ox === "High"
      ? `<span style="background:${{OX_COLOR}};padding:1px 6px;border-radius:4px;font-weight:700">HIGH OXALATE</span>`
      : `<span style="color:#94A3B8">Low/Mod Oxalate</span>`;
    tip.innerHTML = `
      <b>#${{hit.rank}} ${{hit.food}}</b><br/>
      <span style="color:#94A3B8">${{hit.cat}}</span> &nbsp; ${{oxBadge}}<br/>
      <b>Per 100g:</b><br/>
      • Potassium: <b>${{hit.k100.toFixed(0)}} mg</b><br/>
      • Calories: <b>${{hit.calTot100.toFixed(0)}} kcal</b><br/>
      • Fat / Carbs / Protein: <b>${{hit.fat100.toFixed(1)}}g / ${{hit.carbs100.toFixed(1)}}g / ${{hit.prot100.toFixed(1)}}g</b> <span style="color:#94A3B8">(NetC: ${{hit.nc100.toFixed(1)}}g)</span><br/>
      • Fiber: <b>${{hit.tf100.toFixed(1)}} g</b> <span style="color:#94A3B8">(Sol: ${{hit.sf100.toFixed(1)}}g / Insol: ${{hit.isf100.toFixed(1)}}g)</span><br/>
      <span style="color:#94A3B8;font-size:11px">${{hit.src}}</span>
    `;
    tip.style.display = "block";
    const tw = tip.offsetWidth || 300;
    const th = tip.offsetHeight || 160;
    let left = e.clientX + 14;
    if (left + tw > window.innerWidth - 10) left = e.clientX - tw - 14;
    left = Math.max(8, Math.min(left, window.innerWidth - tw - 8));
    let top = e.clientY + 14;
    if (top + th > window.innerHeight - 10) top = e.clientY - th - 33;
    top = Math.max(8, Math.min(top, window.innerHeight - th - 8));
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }} else {{
    tip.style.display = "none";
  }}
}});
canvas.addEventListener("mouseleave", () => {{ tip.style.display = "none"; setHover(null, false); }});
window.addEventListener("resize", draw);

update();
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")


# =============================================================================
# 6. MAIN
# =============================================================================
def main():
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / "potassium_foods.csv"
    rows, medians = load_and_calculate(csv_path)
    export_ranking_csv(rows, base_dir / "potassium_ranking.csv")

    if GENERATE_PNGS:
        charts_dir = base_dir / "charts"
        charts_dir.mkdir(exist_ok=True)
        setup_style()
        chart_01_bubble_overview(rows, charts_dir / "01_bubble_overview.png")
        chart_02_sweet_spot_zoom(rows, charts_dir / "02_bubble_sweet_spot.png")
        chart_03_easiest_sources_ranking(rows, medians, charts_dir / "03_easiest_sources_ranking.png")

    generate_interactive_html(rows, medians, base_dir / "index.html")

    high_ox_count = sum(1 for r in rows if r["oxalate"] == "High")
    print(f"\nLoaded {len(rows)} foods ({high_ox_count} High Oxalate).\n")
    print(f"{'Rank':<5} {'Food Item':<30} {'Category':<15} {'Ox':<7} {'g/1gK':>6} {'kcal':>6} {'SF+5I':>6} {'Score':>6}")
    print("-" * 90)
    for r in rows[:25]:
        print(
            f"{r['rank']:<5} {r['food']:<30} {r['category']:<15} {r['oxalate']:<7} "
            f"{r['grams_1gK']:>6.0f} {r['cal_total_1gK']:>6.0f} "
            f"{r['wf_1gK']:>6.1f} {r['difficulty_score']:>6.2f}"
        )


if __name__ == "__main__":
    main()
