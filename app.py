"""
=============================================================================
app.py — AI-Powered Cycle Time Optimization for Precast Yards
=============================================================================
Author  : AI Engineer (Prototype)
Stack   : Python · Streamlit · scikit-learn · Pandas · Matplotlib
Run     : streamlit run app.py

Architecture:
  ┌─────────────────────────────────────────────────────────────┐
  │  User Inputs (Streamlit Sidebar)                            │
  │    cement | w/c ratio | temperature | curing type | target  │
  └────────────────────┬────────────────────────────────────────┘
                       │
  ┌────────────────────▼────────────────────────────────────────┐
  │  Strength Prediction Engine                                 │
  │    ML model (best_model.pkl) → predict MPa at each hour     │
  └────────────────────┬────────────────────────────────────────┘
                       │
  ┌────────────────────▼────────────────────────────────────────┐
  │  Cycle Time & Cost Calculator                               │
  │    Normal vs Steam curing | material + curing + yard cost   │
  └────────────────────┬────────────────────────────────────────┘
                       │
  ┌────────────────────▼────────────────────────────────────────┐
  │  Dashboard Output                                           │
  │    KPI cards | strength graph | cost table | recommendation │
  └─────────────────────────────────────────────────────────────┘
=============================================================================
"""

import os
import json
import math
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import streamlit as st
import streamlit.components.v1 as components

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Precast Cycle Time Optimizer",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# GLOBAL THEME / CUSTOM CSS
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Brand & Font ── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* ── Main background ── */
  .main { background-color: #F5F7FA; }

  /* ── Header banner ── */
  .hero-banner {
    background: linear-gradient(135deg, #0A2540 0%, #1A73E8 60%, #0EA5E9 100%);
    border-radius: 14px;
    padding: 28px 36px;
    margin-bottom: 22px;
    color: white;
  }
  .hero-banner h1 { font-size: 2rem; font-weight: 800; margin: 0; letter-spacing: -0.5px; }
  .hero-banner p  { font-size: 0.95rem; opacity: 0.85; margin-top: 6px; }
  .hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.18);
    border-radius: 20px;
    padding: 3px 14px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    margin-bottom: 8px;
    border: 1px solid rgba(255,255,255,0.3);
  }

  /* ── KPI cards ── */
  .kpi-card {
    background: white;
    border-radius: 12px;
    padding: 18px 22px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    border-left: 5px solid #1A73E8;
    margin-bottom: 12px;
  }
  .kpi-card.green  { border-left-color: #34A853; }
  .kpi-card.orange { border-left-color: #FBBC04; }
  .kpi-card.red    { border-left-color: #EA4335; }
  .kpi-card.purple { border-left-color: #9C27B0; }
  .kpi-value { font-size: 1.75rem; font-weight: 800; color: #0A2540; margin: 4px 0; }
  .kpi-label { font-size: 0.78rem; color: #6B7280; text-transform: uppercase;
               letter-spacing: 0.6px; font-weight: 600; }
  .kpi-sub   { font-size: 0.82rem; color: #1A73E8; margin-top: 2px; font-weight: 500; }

  /* ── Section headers ── */
  .section-header {
    display: flex; align-items: center; gap: 10px;
    font-size: 1.1rem; font-weight: 700; color: #0A2540;
    border-bottom: 2px solid #E5E7EB; padding-bottom: 8px;
    margin-bottom: 16px; margin-top: 10px;
  }

  /* ── Recommendation box ── */
  .rec-box {
    background: linear-gradient(135deg, #F0FDF4, #DCFCE7);
    border: 1.5px solid #86EFAC;
    border-radius: 12px;
    padding: 20px 24px;
  }
  .rec-box.warn {
    background: linear-gradient(135deg, #FFF7ED, #FFEDD5);
    border-color: #FED7AA;
  }
  .rec-title { font-size: 1rem; font-weight: 700; color: #065F46; margin-bottom: 6px; }
  .rec-title.warn { color: #92400E; }
  .rec-body  { font-size: 0.9rem; color: #374151; line-height: 1.6; }

  /* ── Table ── */
  .cost-table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
  .cost-table th {
    background: #0A2540; color: white; padding: 10px 14px;
    text-align: left; font-weight: 600; font-size: 0.8rem;
    text-transform: uppercase; letter-spacing: 0.4px;
  }
  .cost-table td { padding: 10px 14px; border-bottom: 1px solid #E5E7EB; }
  .cost-table tr:hover td { background: #F0F7FF; }
  .best-row td { background: #F0FDF4 !important; font-weight: 600; color: #065F46; }
  .badge-best {
    background: #34A853; color: white; padding: 2px 10px;
    border-radius: 20px; font-size: 0.72rem; font-weight: 700;
    margin-left: 6px;
  }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: #0A2540 !important;
  }
  section[data-testid="stSidebar"] * { color: #E5E7EB !important; }
  section[data-testid="stSidebar"] .stSlider > div > div > div { background: #1A73E8; }

  /* ── Divider ── */
  .divider { border: none; border-top: 1px solid #E5E7EB; margin: 18px 0; }

  /* ── Info pill ── */
  .info-pill {
    display: inline-flex; align-items: center; gap: 6px;
    background: #EEF5FF; border-radius: 20px;
    padding: 4px 12px; font-size: 0.78rem; color: #1A73E8; font-weight: 600;
    border: 1px solid #BFDBFE;
  }
</style>
""", unsafe_allow_html=True)


import config

# Configuration dictionaries managed by Streamlit state
def get_default_costs():
    return {
        "Normal": config.DEFAULT_CURING_COST_NORMAL,
        "Steam": config.DEFAULT_CURING_COST_STEAM,
        "Yard": config.DEFAULT_YARD_COST,
        "Material": config.DEFAULT_MATERIAL_COST
    }

def get_default_cycle_times():
    return {
        "Casting": config.DEFAULT_CASTING_TIME,
        "Demould": config.DEFAULT_DEMOULD_TIME,
        "Reset": config.DEFAULT_RESET_TIME
    }


# ─────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    """Load pre-trained ML pipeline and feature column list."""
    model_path = os.path.join("models", "best_model.pkl")
    feat_path  = os.path.join("models", "feature_cols.json")

    if not os.path.exists(model_path):
        st.error(
            "⚠️  Model not found. Please run `python train_model.py` first."
        )
        st.stop()

    pipeline = joblib.load(model_path)
    with open(feat_path) as f:
        feature_cols = json.load(f)

    return pipeline, feature_cols


@st.cache_data(show_spinner=False)
def load_metrics():
    """Load training metrics summary."""
    path = os.path.join("models", "metrics.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# ─────────────────────────────────────────────────────────────────
# PREDICTION ENGINE
# ─────────────────────────────────────────────────────────────────
def build_feature_vector(
    cement, wc_ratio, temperature, age_days, humidity,
    slag=config.DEFAULT_SLAG,
    fly_ash=config.DEFAULT_FLY_ASH,
    coarse_agg=config.DEFAULT_COARSE_AGG,
    fine_agg=config.DEFAULT_FINE_AGG,
    superplast=config.DEFAULT_SUPERPLAST,
) -> pd.DataFrame:
    """
    Construct a single-row DataFrame matching training feature schema.
    Temperature and Humidity adjust water content.
    """
    # Temperature correction: ±0.5 kg water per °C from baseline 20°C
    # Humidity correction: low humidity (<60%) increases water demand
    humidity_penalty = (60 - humidity) * 0.2 if humidity < 60 else 0
    water = cement * wc_ratio + (temperature - 20) * 0.5 + humidity_penalty
    water = max(water, 120.0)  # physical lower bound

    binder = cement + slag + fly_ash

    return pd.DataFrame([{
        "cement"          : cement,
        "slag"            : slag,
        "fly_ash"         : fly_ash,
        "water"           : water,
        "superplasticizer": superplast,
        "coarse_agg"      : coarse_agg,
        "fine_agg"        : fine_agg,
        "age_days"        : age_days,
        "wc_ratio"        : wc_ratio,
        "binder_content"  : binder,
    }])


def predict_strength(pipeline, cement, wc_ratio, temperature, age_days, humidity):
    """Predict compressive strength for given mix design and age."""
    fv = build_feature_vector(cement, wc_ratio, temperature, age_days, humidity)
    return float(pipeline.predict(fv)[0])


def simulate_strength_curve(
    pipeline, cement, wc_ratio, temperature, humidity,
    curing_type="Normal",
    hours_range=None,
):
    """
    Simulate strength gain every hour up to MAX_CURING_HRS.
    For steam curing, compress time by STEAM_SPEEDUP factor.
    Returns: dict {hour → predicted_strength_mpa}
    """
    if hours_range is None:
        hours_range = list(range(1, config.MAX_CURING_HRS + 1))

    results = {}
    for hr in hours_range:
        # Convert hours → effective days
        if curing_type == "Steam":
            effective_days = (hr * config.STEAM_SPEEDUP) / 24
        else:
            effective_days = hr / 24

        effective_days = max(effective_days, 1 / 24)  # minimum 1 hour
        strength = predict_strength(
            pipeline, cement, wc_ratio, temperature, effective_days, humidity
        )
        results[hr] = max(strength, 0.0)

    return results


def find_curing_time(strength_curve: dict, required_mpa: float) -> int:
    """
    Binary-style search: first hour where predicted strength ≥ required.
    Returns MAX_CURING_HRS if never reached.
    """
    for hr, strength in strength_curve.items():
        if strength >= required_mpa:
            return hr
    return config.MAX_CURING_HRS


# ─────────────────────────────────────────────────────────────────
# COST CALCULATOR
# ─────────────────────────────────────────────────────────────────
def calculate_costs(curing_hours: float, curing_type: str, costs: dict, times: dict) -> dict:
    """
    Cost breakdown per m³ of precast element.
      Total = Material + Curing + Yard Holding
    """
    cycle_time   = times["Casting"] + curing_hours + times["Demould"] + times["Reset"]
    curing_cost  = costs[curing_type] * curing_hours
    yard_cost    = costs["Yard"] * cycle_time
    total_cost   = costs["Material"] + curing_cost + yard_cost

    return {
        "curing_type"   : curing_type,
        "curing_hours"  : curing_hours,
        "cycle_time_hrs": cycle_time,
        "material_cost" : costs["Material"],
        "curing_cost"   : curing_cost,
        "yard_cost"     : yard_cost,
        "total_cost"    : total_cost,
    }


# ─────────────────────────────────────────────────────────────────
# CHART GENERATORS
# ─────────────────────────────────────────────────────────────────
def plot_strength_vs_time(
    normal_curve: dict,
    steam_curve:  dict,
    required_mpa: float,
    normal_curing_hrs: int,
    steam_curing_hrs: int,
):
    """Dual-line strength gain chart for Normal vs Steam curing."""
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor("#F8FAFB")
    ax.set_facecolor("#F8FAFB")

    hours  = list(normal_curve.keys())
    n_vals = list(normal_curve.values())
    s_vals = list(steam_curve.values())

    # Lines
    ax.plot(hours, n_vals, color="#1A73E8", lw=2.2, label="Normal Curing", zorder=3)
    ax.plot(hours, s_vals, color="#EA4335", lw=2.2, linestyle="--",
            label="Steam Curing", zorder=3)

    # Required strength threshold
    ax.axhline(required_mpa, color="#34A853", lw=1.6, linestyle=":",
               label=f"Required Strength ({required_mpa} MPa)", zorder=2)

    # Milestone markers
    if normal_curing_hrs < config.MAX_CURING_HRS:
        strength_at_normal = normal_curve.get(normal_curing_hrs, required_mpa)
        ax.scatter([normal_curing_hrs], [strength_at_normal],
                   color="#1A73E8", s=80, zorder=5)
        ax.annotate(
            f"  Normal: {normal_curing_hrs}h",
            xy=(normal_curing_hrs, strength_at_normal),
            fontsize=8.5, color="#1A73E8", fontweight="bold",
            xytext=(8, 4), textcoords="offset points",
        )

    if steam_curing_hrs < config.MAX_CURING_HRS:
        strength_at_steam = steam_curve.get(steam_curing_hrs, required_mpa)
        ax.scatter([steam_curing_hrs], [strength_at_steam],
                   color="#EA4335", s=80, zorder=5)
        ax.annotate(
            f"  Steam: {steam_curing_hrs}h",
            xy=(steam_curing_hrs, strength_at_steam),
            fontsize=8.5, color="#EA4335", fontweight="bold",
            xytext=(8, -14), textcoords="offset points",
        )

    # Shaded area between curves
    ax.fill_between(hours, n_vals, s_vals,
                    where=[s >= n for s, n in zip(s_vals, n_vals)],
                    alpha=0.06, color="#EA4335", label="Steam advantage zone")

    ax.set_xlabel("Curing Time (hours)", fontsize=11, color="#374151")
    ax.set_ylabel("Predicted Strength (MPa)", fontsize=11, color="#374151")
    ax.set_title(
        "Predicted Concrete Strength vs Curing Time",
        fontsize=13, fontweight="bold", color="#0A2540", pad=12
    )
    ax.legend(fontsize=9, framealpha=0.9, edgecolor="#E5E7EB")
    ax.grid(True, linestyle="--", alpha=0.4, color="#CBD5E1")
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(colors="#6B7280")

    plt.tight_layout()
    return fig


def plot_cost_comparison(normal_costs: dict, steam_costs: dict):
    """Stacked bar chart — cost breakdown for Normal vs Steam curing."""
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#F8FAFB")
    ax.set_facecolor("#F8FAFB")

    categories = ["Normal Curing", "Steam Curing"]
    mat_vals   = [normal_costs["material_cost"], steam_costs["material_cost"]]
    cur_vals   = [normal_costs["curing_cost"],   steam_costs["curing_cost"]]
    yrd_vals   = [normal_costs["yard_cost"],      steam_costs["yard_cost"]]

    x = np.arange(len(categories))
    width = 0.50

    bars1 = ax.bar(x, mat_vals, width, label="Material Cost",
                   color="#1A73E8", alpha=0.88)
    bars2 = ax.bar(x, cur_vals, width, bottom=mat_vals, label="Curing Cost",
                   color="#FBBC04", alpha=0.88)
    bars3 = ax.bar(x, yrd_vals, width,
                   bottom=[m + c for m, c in zip(mat_vals, cur_vals)],
                   label="Yard Holding Cost", color="#34A853", alpha=0.88)

    # Value labels on each segment
    y_max = max(normal_costs["total_cost"], steam_costs["total_cost"])
    for bars, base_vals in [(bars1, [0,0]),
                            (bars2, mat_vals),
                            (bars3, [m+c for m,c in zip(mat_vals,cur_vals)])]:
        for bar, base in zip(bars, base_vals):
            h = bar.get_height()
            if h > y_max * 0.04:  # Only show if segment is reasonably large to avoid overlaps
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    base + h / 2,
                    f"₹{h:,.0f}",
                    ha="center", va="center",
                    fontsize=10, color="white", fontweight="bold",
                    bbox=dict(facecolor='black', alpha=0.25, edgecolor='none', boxstyle='round,pad=0.2')
                )

    # Total labels on top
    totals = [normal_costs["total_cost"], steam_costs["total_cost"]]
    for i, total in enumerate(totals):
        ax.text(i, total + y_max * 0.015, f"₹{total:,.0f}",
                ha="center", fontsize=12, fontweight="bold", color="#0A2540")

    # Savings arrow / badge
    saving = normal_costs["total_cost"] - steam_costs["total_cost"]
    best_idx = 1 if saving > 0 else 0
    ax.annotate(
        f"{'✅ Save ₹' if saving > 0 else '⚠️ Costs ₹'}{abs(saving):,.0f} more"
        if saving != 0 else "Equal cost",
        xy=(best_idx, totals[best_idx] + y_max * 0.07),
        ha="center", fontsize=11, color="#065F46" if saving > 0 else "#92400E",
        fontweight="bold",
    )

    ax.set_ylim(0, y_max * 1.35)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11, fontweight="600", color="#374151")
    ax.set_ylabel("Total Cost (₹/m³)", fontsize=11, color="#374151")
    ax.set_title("Cost Breakdown: Normal vs Steam Curing", fontsize=13,
                 fontweight="bold", color="#0A2540", pad=20)
    
    # Move legend outside the plot area slightly or to the top center
    ax.legend(fontsize=9, framealpha=0.9, edgecolor="#E5E7EB", loc="upper center", 
              bbox_to_anchor=(0.5, 1.05), ncol=3)
    
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#CBD5E1")
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(axis="y", colors="#6B7280")

    plt.tight_layout()
    return fig


def plot_cycle_time_gantt(normal_costs: dict, steam_costs: dict, times: dict):
    """Simplified Gantt-style timeline bar for cycle phases."""
    phases = ["Casting", "Curing", "Demoulding", "Reset"]
    colors  = ["#1A73E8", "#FBBC04", "#34A853", "#9C27B0"]

    n_durations = [
        times["Casting"],
        normal_costs["curing_hours"],
        times["Demould"],
        times["Reset"],
    ]
    s_durations = [
        times["Casting"],
        steam_costs["curing_hours"],
        times["Demould"],
        times["Reset"],
    ]

    fig, axes = plt.subplots(2, 1, figsize=(11, 4), sharex=False)
    fig.patch.set_facecolor("#F8FAFB")

    for ax, durations, label in [
        (axes[0], n_durations, "Normal Curing"),
        (axes[1], s_durations, "Steam Curing"),
    ]:
        ax.set_facecolor("#F8FAFB")
        start = 0
        for phase, dur, clr in zip(phases, durations, colors):
            ax.barh(
                0, dur, left=start, height=0.5,
                color=clr, alpha=0.85, edgecolor="white", linewidth=1.5,
                label=phase if ax == axes[0] else ""
            )
            if dur > 5.0:
                # Normal horizontal label if duration is wide enough
                ax.text(
                    start + dur / 2, 0,
                    f"{phase}\n{dur:.0f}h",
                    ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold"
                )
            else:
                # For tiny slices, show duration above the bar
                ax.text(
                    start + dur / 2, 0.32,
                    f"{dur:.0f}h",
                    ha="center", va="bottom",
                    fontsize=8, color=clr, fontweight="bold"
                )
            start += dur

        total = sum(durations)
        ax.set_xlim(-1, max(
            sum(n_durations), sum(s_durations)
        ) * 1.15)  # increase left and right margin
        ax.set_yticks([])
        ax.set_ylabel(label, fontsize=9, fontweight="bold", color="#374151",
                      rotation=0, ha="right", va="center")
        ax.set_xlabel("Hours" if ax == axes[1] else "", fontsize=9, color="#6B7280")
        
        ax.text(
            total + (max(sum(n_durations), sum(s_durations)) * 0.05), 0,
            f"Total: {total:.0f}h",
            va="center", ha="left", fontsize=9, fontweight="bold", color="#0A2540"
        )
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(colors="#6B7280")

    # Add a top legend for the phases
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.35), ncol=4, 
                   fontsize=9, framealpha=0.9, edgecolor="#E5E7EB")

    plt.suptitle("Cycle Time Gantt — Phase Breakdown",
                 fontsize=13, fontweight="bold", color="#0A2540", y=1.05)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────
# RECOMMENDATION ENGINE
# ─────────────────────────────────────────────────────────────────
def generate_recommendation(
    normal_costs: dict,
    steam_costs:  dict,
    normal_curing_hrs: int,
    steam_curing_hrs: int,
    required_mpa: float,
) -> dict:
    """
    Scoring logic:
      – cost_winner   → lower total cost
      – time_winner   → lower cycle time
      – if both agree → clear winner
      – else          → compute value score = MPa/₹ * cycle_time
    """
    n_total = normal_costs["total_cost"]
    s_total = steam_costs["total_cost"]
    n_cycle = normal_costs["cycle_time_hrs"]
    s_cycle = steam_costs["cycle_time_hrs"]

    cost_winner = "Normal" if n_total <= s_total else "Steam"
    time_winner = "Normal" if n_cycle <= s_cycle else "Steam"

    saving = abs(n_total - s_total)
    time_saved = abs(n_cycle - s_cycle)

    if cost_winner == time_winner:
        winner   = cost_winner
        strategy = "dominant"
    else:
        # Cost-per-hour tradeoff
        n_score = n_total / n_cycle if n_cycle > 0 else float("inf")
        s_score = s_total / s_cycle if s_cycle > 0 else float("inf")
        winner   = "Normal" if n_score <= s_score else "Steam"
        strategy = "tradeoff"

    return {
        "winner"    : winner,
        "strategy"  : strategy,
        "cost_winner": cost_winner,
        "time_winner": time_winner,
        "saving"    : saving,
        "time_saved": time_saved,
        "n_total"   : n_total,
        "s_total"   : s_total,
        "n_cycle"   : n_cycle,
        "s_cycle"   : s_cycle,
    }


# ─────────────────────────────────────────────────────────────────
# HELPER — KPI CARD HTML
# ─────────────────────────────────────────────────────────────────
def kpi(label, value, sub="", color="blue"):
    """Render a KPI card with HTML."""
    color_map = {"blue":"","green":"green","orange":"orange","red":"red","purple":"purple"}
    cls = color_map.get(color, "")
    return f"""
    <div class="kpi-card {cls}">
      <div class="kpi-label">{label}</div>
      <div class="kpi-value">{value}</div>
      {'<div class="kpi-sub">' + sub + '</div>' if sub else ''}
    </div>"""


# ─────────────────────────────────────────────────────────────────
# SIDEBAR — USER INPUTS
# ─────────────────────────────────────────────────────────────────
def render_sidebar():
    """Render sidebar controls and return user input dict."""
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding:10px 0 6px;'>
          <span style='font-size:2rem;'>🏗️</span>
          <div style='font-size:1.05rem; font-weight:800; color:white; margin-top:4px;'>
            Precast Optimizer
          </div>
          <div style='font-size:0.75rem; opacity:0.6; color:#CBD5E1;'>
            AI Decision Support System
          </div>
        </div>
        <hr style='border:1px solid rgba(255,255,255,0.12); margin:12px 0;'>
        """, unsafe_allow_html=True)

        st.markdown("**⚙️  Mix Design Parameters**")

        cement = st.slider(
            "Cement Content (kg/m³)",
            min_value=150, max_value=540, value=320, step=5,
            help="Cement content per cubic metre of concrete mix"
        )

        wc_ratio = st.slider(
            "Water-Cement Ratio",
            min_value=0.30, max_value=0.75, value=0.45, step=0.01,
            help="Lower W/C ratio → higher strength but less workability"
        )

        temperature = st.slider(
            "Ambient Temperature (°C)",
            min_value=5, max_value=45, value=25, step=1,
            help="Site / curing chamber temperature"
        )
        
        humidity = st.slider(
            "Relative Humidity (%)",
            min_value=10, max_value=100, value=config.DEFAULT_HUMIDITY, step=5,
            help="Low humidity (<60%) increases water demand for proper hydration"
        )

        st.markdown("<hr style='border:1px solid rgba(255,255,255,0.12);margin:12px 0;'>",
                    unsafe_allow_html=True)
        st.markdown("**🎯  Strength Requirement**")

        required_mpa = st.slider(
            "Required Strength (MPa)",
            min_value=10.0, max_value=80.0, value=30.0, step=1.0,
            help="Minimum design strength for demoulding"
        )

        st.markdown("<hr style='border:1px solid rgba(255,255,255,0.12);margin:12px 0;'>",
                    unsafe_allow_html=True)
        st.markdown("**🌡️  Curing Preview Mode**")

        primary_curing = st.radio(
            "Primary Curing Type",
            ["Normal", "Steam"],
            help="Choose curing method for primary KPI display"
        )

        st.markdown("<hr style='border:1px solid rgba(255,255,255,0.12);margin:12px 0;'>",
                    unsafe_allow_html=True)

        # Show model info
        metrics = load_metrics()
        if metrics:
            best_name = metrics.get("best_model", "Unknown")
            best_r2   = metrics.get(best_name, {}).get("R2", 0)
            st.markdown(f"""
            <div style='background:rgba(255,255,255,0.06); border-radius:10px;
                        padding:10px 12px; font-size:0.78rem; color:#CBD5E1;'>
              🤖 <b style='color:white;'>ML Model</b><br>
              {best_name}<br>
              <span style='color:#34A853; font-weight:700;'>R² = {best_r2:.4f}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<hr style='border:1px solid rgba(255,255,255,0.12);margin:12px 0;'>",
                    unsafe_allow_html=True)
                    
        with st.expander("🌍 Regional Cost Settings"):
            mat_cost = st.number_input("Material Base Cost (₹/m³)", value=get_default_costs()["Material"], step=100)
            n_cost = st.number_input("Normal Curing Cost (₹/h)", value=get_default_costs()["Normal"], step=10)
            s_cost = st.number_input("Steam Curing Cost (₹/h)", value=get_default_costs()["Steam"], step=10)
            y_cost = st.number_input("Yard Holding Cost (₹/h)", value=get_default_costs()["Yard"], step=10)
            
        with st.expander("⏱️ Cycle Time Settings"):
            c_time = st.number_input("Casting Time (h)", value=get_default_cycle_times()["Casting"], step=1)
            d_time = st.number_input("Demoulding Time (h)", value=get_default_cycle_times()["Demould"], step=1)
            r_time = st.number_input("Reset Time (h)", value=get_default_cycle_times()["Reset"], step=1)
            vol = st.number_input("Monthly Volume (m³)", value=500, step=50, help="For scale projection")

    return {
        "cement"        : cement,
        "wc_ratio"      : wc_ratio,
        "temperature"   : temperature,
        "humidity"      : humidity,
        "required_mpa"  : required_mpa,
        "primary_curing": primary_curing,
        "costs_config"  : {"Material": mat_cost, "Normal": n_cost, "Steam": s_cost, "Yard": y_cost},
        "times_config"  : {"Casting": c_time, "Demould": d_time, "Reset": r_time},
        "monthly_volume": vol
    }


# ─────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────
def main():
    # ── Load model
    pipeline, feature_cols = load_model()

    # ── Sidebar inputs
    inputs = render_sidebar()
    cement       = inputs["cement"]
    wc_ratio     = inputs["wc_ratio"]
    temperature  = inputs["temperature"]
    humidity     = inputs["humidity"]
    required_mpa = inputs["required_mpa"]
    costs_config = inputs["costs_config"]
    times_config = inputs["times_config"]
    monthly_vol  = inputs["monthly_volume"]

    # ── HERO BANNER
    st.markdown(f"""
    <div class="hero-banner">
      <div class="hero-badge">🏗️ PRECAST TECHNOLOGY · AI DECISION SUPPORT</div>
      <h1>AI-Powered Cycle Time Optimizer</h1>
      <p>Predicts concrete strength gain · Optimises curing strategy · Minimises cost for precast construction yards</p>
      <div style='margin-top:12px; display:flex; gap:16px; flex-wrap:wrap;'>
        <div class='info-pill'>📐 Cement: {cement} kg/m³</div>
        <div class='info-pill'>💧 W/C: {wc_ratio:.2f}</div>
        <div class='info-pill'>🌡️ Temp: {temperature}°C</div>
        <div class='info-pill'>💧 Hum: {humidity}%</div>
        <div class='info-pill'>🎯 Target: {required_mpa} MPa</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── COMPUTE
    with st.spinner("🔄 Running AI prediction engine..."):
        # Hourly resolution for chart (every 2 hours for speed)
        hours = list(range(1, config.MAX_CURING_HRS + 1, 2))

        normal_curve = simulate_strength_curve(
            pipeline, cement, wc_ratio, temperature, humidity, "Normal", hours
        )
        steam_curve  = simulate_strength_curve(
            pipeline, cement, wc_ratio, temperature, humidity, "Steam", hours
        )

        normal_curing_hrs = find_curing_time(normal_curve, required_mpa)
        steam_curing_hrs  = find_curing_time(steam_curve,  required_mpa)

        normal_costs = calculate_costs(normal_curing_hrs, "Normal", costs_config, times_config)
        steam_costs  = calculate_costs(steam_curing_hrs,  "Steam", costs_config, times_config)

        rec = generate_recommendation(
            normal_costs, steam_costs,
            normal_curing_hrs, steam_curing_hrs,
            required_mpa
        )

    # ────────────────────────────────────────
    # ROW 1 — KPI SUMMARY CARDS
    # ────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Performance Summary</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4, c5, c6 = st.columns(6)

    with c1:
        st.markdown(kpi(
            "Normal Curing Time",
            f"{normal_curing_hrs}h",
            f"≈ {normal_curing_hrs/24:.1f} days",
            "blue"
        ), unsafe_allow_html=True)

    with c2:
        st.markdown(kpi(
            "Steam Curing Time",
            f"{steam_curing_hrs}h",
            f"≈ {steam_curing_hrs/24:.1f} days",
            "red"
        ), unsafe_allow_html=True)

    with c3:
        time_saved = normal_curing_hrs - steam_curing_hrs
        st.markdown(kpi(
            "Time Saved (Steam)",
            f"{max(time_saved,0)}h",
            f"{(time_saved/max(normal_curing_hrs,1)*100):.1f}% faster",
            "green"
        ), unsafe_allow_html=True)

    with c4:
        st.markdown(kpi(
            "Normal Cycle Time",
            f"{normal_costs['cycle_time_hrs']:.0f}h",
            f"Cast+Cure+Demould+Reset",
            "orange"
        ), unsafe_allow_html=True)

    with c5:
        st.markdown(kpi(
            "Steam Cycle Time",
            f"{steam_costs['cycle_time_hrs']:.0f}h",
            f"Cast+Cure+Demould+Reset",
            "purple"
        ), unsafe_allow_html=True)

    with c6:
        n_mpa_cost = normal_costs["total_cost"] / required_mpa
        s_mpa_cost = steam_costs["total_cost"] / required_mpa
        best_mpa = "Normal" if n_mpa_cost <= s_mpa_cost else "Steam"
        best_val = min(n_mpa_cost, s_mpa_cost)
        st.markdown(kpi(
            "Cost per MPa",
            f"₹{best_val:,.0f}",
            f"Best: {best_mpa}",
            "blue" if best_mpa == "Normal" else "red"
        ), unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ────────────────────────────────────────
    # ROW 2 — STRENGTH CURVE + CYCLE GANTT
    # ────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Strength Gain Analysis</div>',
                unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])

    with col_left:
        fig_strength = plot_strength_vs_time(
            normal_curve, steam_curve,
            required_mpa,
            normal_curing_hrs, steam_curing_hrs
        )
        st.pyplot(fig_strength, use_container_width=True)
        plt.close()

    with col_right:
        # Strength at key milestones
        milestone_hours = [6, 12, 24, 48, 72, 120, 168]
        rows = []
        for h in milestone_hours:
            # Find closest hour in curves
            closest = min(hours, key=lambda x: abs(x - h))
            n_s = normal_curve.get(closest, 0)
            s_s = steam_curve.get(closest, 0)
            rows.append({
                "Age"        : f"{h}h ({h//24}d)" if h >= 24 else f"{h}h",
                "Normal (MPa)": f"{n_s:.1f}",
                "Steam (MPa)" : f"{s_s:.1f}",
                "vs Required" : "✅" if s_s >= required_mpa else "⏳"
            })
        df_mile = pd.DataFrame(rows)
        st.markdown("**Strength at Key Milestones**")
        st.dataframe(
            df_mile, use_container_width=True, hide_index=True,
            column_config={
                "Age"        : st.column_config.TextColumn("Age"),
                "Normal (MPa)": st.column_config.TextColumn("Normal (MPa)"),
                "Steam (MPa)" : st.column_config.TextColumn("Steam (MPa)"),
                "vs Required" : st.column_config.TextColumn("vs Target"),
            }
        )

        # Predicted strength NOW (at user temp, 28 days reference)
        ref_strength = predict_strength(pipeline, cement, wc_ratio, temperature, 28, humidity)
        st.markdown(f"""
        <div style='background:#EEF5FF; border-radius:10px; padding:14px 18px;
                    margin-top:10px; border:1px solid #BFDBFE;'>
          <div style='font-size:0.78rem; color:#1E40AF; font-weight:700;
                      text-transform:uppercase; letter-spacing:0.5px;'>
            ML Model Prediction
          </div>
          <div style='font-size:1.4rem; font-weight:800; color:#0A2540; margin:4px 0;'>
            {ref_strength:.1f} MPa
          </div>
          <div style='font-size:0.82rem; color:#374151;'>
            Predicted 28-day strength for this mix design
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ────────────────────────────────────────
    # ROW 3 — GANTT CHART
    # ────────────────────────────────────────
    st.markdown('<div class="section-header">⏱️ Cycle Time Gantt Chart</div>',
                unsafe_allow_html=True)
    fig_gantt = plot_cycle_time_gantt(normal_costs, steam_costs, times_config)
    st.pyplot(fig_gantt, use_container_width=True)
    plt.close()

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ────────────────────────────────────────
    # ROW 4 — COST ANALYSIS
    # ────────────────────────────────────────
    st.markdown('<div class="section-header">💰 Cost Analysis (per m³)</div>',
                unsafe_allow_html=True)

    col_cost_chart, col_cost_table = st.columns([2, 3])

    with col_cost_chart:
        fig_cost = plot_cost_comparison(normal_costs, steam_costs)
        st.pyplot(fig_cost, use_container_width=True)
        plt.close()

    with col_cost_table:
        # Build detailed cost table HTML
        def fmt_inr(val):
            return f"₹{val:,.0f}"

        n_is_best = rec["cost_winner"] == "Normal"
        s_is_best = rec["cost_winner"] == "Steam"

        table_html = f"""
        <table class="cost-table">
          <thead>
            <tr>
              <th>Cost Component</th>
              <th>Normal Curing</th>
              <th>Steam Curing</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>📦 Material Cost</td>
              <td>{fmt_inr(normal_costs['material_cost'])}</td>
              <td>{fmt_inr(steam_costs['material_cost'])}</td>
            </tr>
            <tr>
              <td>🌡️ Curing Cost<br>
                <small style='color:#6B7280;'>({normal_costs['curing_hours']:.0f}h × ₹{costs_config['Normal']}/h
                | {steam_costs['curing_hours']:.0f}h × ₹{costs_config['Steam']}/h)</small>
              </td>
              <td>{fmt_inr(normal_costs['curing_cost'])}</td>
              <td>{fmt_inr(steam_costs['curing_cost'])}</td>
            </tr>
            <tr>
              <td>🏭 Yard Holding Cost<br>
                <small style='color:#6B7280;'>
                  ({normal_costs['cycle_time_hrs']:.0f}h × ₹{costs_config['Yard']}/h
                  | {steam_costs['cycle_time_hrs']:.0f}h × ₹{costs_config['Yard']}/h)
                </small>
              </td>
              <td>{fmt_inr(normal_costs['yard_cost'])}</td>
              <td>{fmt_inr(steam_costs['yard_cost'])}</td>
            </tr>
            <tr class="{'best-row' if n_is_best else ''}"
                style='font-size:0.95rem;'>
              <td><b>🔢 Total Cost / m³</b></td>
              <td><b>{fmt_inr(normal_costs['total_cost'])}
                {'<span class="badge-best">BEST</span>' if n_is_best else ''}</b>
              </td>
              <td><b>{fmt_inr(steam_costs['total_cost'])}
                {'<span class="badge-best">BEST</span>' if s_is_best else ''}</b>
              </td>
            </tr>
            <tr>
              <td>⏱️ Cycle Time</td>
              <td>{normal_costs['cycle_time_hrs']:.0f} hours</td>
              <td>{steam_costs['cycle_time_hrs']:.0f} hours</td>
            </tr>
            <tr>
              <td>📅 Curing Time</td>
              <td>{normal_curing_hrs:.0f}h</td>
              <td>{steam_curing_hrs:.0f}h</td>
            </tr>
          </tbody>
        </table>
        """
        st.markdown(table_html, unsafe_allow_html=True)

        # Cost per cycle time efficiency
        n_eff = normal_costs["total_cost"] / max(normal_costs["cycle_time_hrs"], 1)
        s_eff = steam_costs["total_cost"]  / max(steam_costs["cycle_time_hrs"],  1)
        st.markdown(f"""
        <div style='margin-top:14px; display:flex; gap:14px;'>
          <div class='info-pill'>Normal: ₹{n_eff:,.0f}/hr efficiency</div>
          <div class='info-pill'>Steam: ₹{s_eff:,.0f}/hr efficiency</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ────────────────────────────────────────
    # ROW 5 — RECOMMENDATION
    # ────────────────────────────────────────
    st.markdown('<div class="section-header">🧠 AI Recommendation</div>',
                unsafe_allow_html=True)

    winner  = rec["winner"]
    saving  = rec["saving"]
    t_saved = rec["time_saved"]

    if rec["strategy"] == "dominant":
        rec_class = "rec-box"
        icon = "✅"
        if winner == "Steam":
            headline = f"Steam Curing is the Optimal Strategy"
            body = (
                f"Steam curing is recommended as it is <b>both faster and more cost-efficient</b> "
                f"for this mix design. It reduces curing time by <b>{t_saved} hours</b> "
                f"and saves <b>₹{saving:,.0f}/m³</b> in total cycle cost compared to normal curing. "
                f"<br><br>💡 <b>Steam curing is particularly effective</b> with this low W/C ratio "
                f"({wc_ratio:.2f}) and moderate cement content ({cement} kg/m³). "
                f"The 30% accelerated strength gain brings your element to {required_mpa} MPa "
                f"in just <b>{steam_curing_hrs} hours</b> vs {normal_curing_hrs} hours normally."
            )
        else:
            headline = f"Normal Curing is the Optimal Strategy"
            body = (
                f"Normal curing is recommended — it delivers <b>lower total cost</b> "
                f"(saving ₹{saving:,.0f}/m³) and achieves the required strength in "
                f"<b>{normal_curing_hrs} hours</b>. "
                f"<br><br>💡 Steam curing's higher energy cost (₹{costs_config['Steam']}/hr) "
                f"outweighs the time savings for this mix design. "
                f"Normal curing is the cost-optimal strategy for precast yards with "
                f"flexible delivery schedules."
            )
    else:
        rec_class = "rec-box warn"
        icon = "⚖️"
        headline = "Tradeoff — Cost vs Speed Analysis"
        if rec["time_winner"] == "Steam":
            body = (
                f"<b>Steam curing is faster</b> by {t_saved} hours but costs "
                f"₹{saving:,.0f}/m³ more than normal curing. "
                f"<br><br>📌 <b>Recommendation: Choose based on schedule pressure.</b><br>"
                f"• If delivery deadline is tight → use <b>Steam Curing</b> (saves {t_saved}h)<br>"
                f"• If schedule is flexible → use <b>Normal Curing</b> (saves ₹{saving:,.0f}/m³)<br><br>"
                f"For industrial-scale precast yards, the cost difference of ₹{saving:,.0f}/m³ "
                f"over 1,000 m³/month = ₹{saving*1000:,.0f}/month operational impact."
            )
        else:
            body = (
                f"<b>Normal curing is faster</b> and <b>Steam curing costs more</b>. "
                f"Normal curing is the clear winner for this mix design and temperature profile. "
                f"<br><br>💡 Consider reviewing steam curing parameters or adjusting "
                f"the cement content for better steam curing efficiency."
            )

    st.markdown(f"""
    <div class="{rec_class}">
      <div class="rec-title {'warn' if 'warn' in rec_class else ''}">{icon} {headline}</div>
      <div class="rec-body">{body}</div>
    </div>
    """, unsafe_allow_html=True)

    # Monthly scale projection
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">📦 Production Scale Projection</div>',
                unsafe_allow_html=True)

    n_monthly = normal_costs["total_cost"] * monthly_vol
    s_monthly = steam_costs["total_cost"]  * monthly_vol
    monthly_delta = abs(n_monthly - s_monthly)
    best_monthly = "Normal" if n_monthly <= s_monthly else "Steam"

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(kpi(
            "Normal — Monthly Cost",
            f"₹{n_monthly/1e5:.2f}L",
            f"₹{n_monthly:,.0f}",
            "blue"
        ), unsafe_allow_html=True)
    with m2:
        st.markdown(kpi(
            "Steam — Monthly Cost",
            f"₹{s_monthly/1e5:.2f}L",
            f"₹{s_monthly:,.0f}",
            "red"
        ), unsafe_allow_html=True)
    with m3:
        st.markdown(kpi(
            "Monthly Savings",
            f"₹{monthly_delta/1e5:.2f}L",
            f"Using {best_monthly} curing",
            "green"
        ), unsafe_allow_html=True)
    with m4:
        annual_saving = monthly_delta * 12
        st.markdown(kpi(
            "Annual Savings",
            f"₹{annual_saving/1e5:.1f}L",
            f"₹{annual_saving:,.0f}/year",
            "orange"
        ), unsafe_allow_html=True)

    # ────────────────────────────────────────
    # ROW 6 — SCENARIO COMPARISON
    # ────────────────────────────────────────
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">⚖️ Scenario Comparison Tool</div>',
                unsafe_allow_html=True)

    if "scenario_a" not in st.session_state:
        st.session_state.scenario_a = None
    if "scenario_b" not in st.session_state:
        st.session_state.scenario_b = None

    current_scenario = {
        "Cement (kg/m³)": cement,
        "W/C Ratio": wc_ratio,
        "Target (MPa)": f"{required_mpa} MPa",
        "Temp / Hum (°C/%)": f"{temperature}°C / {humidity}%",
        "Normal Cost (₹)": f"₹{normal_costs['total_cost']:,.0f}",
        "Steam Cost (₹)": f"₹{steam_costs['total_cost']:,.0f}",
        "Normal Cycle (h)": f"{normal_costs['cycle_time_hrs']}h",
        "Steam Cycle (h)": f"{steam_costs['cycle_time_hrs']}h",
        "Best Strategy": rec["winner"],
        "Savings over Alt.": f"₹{rec['saving']:,.0f}/m³"
    }

    c_btn1, c_btn2, c_btn3 = st.columns([1, 1, 2])
    with c_btn1:
        if st.button("💾 Save as Scenario A", use_container_width=True):
            st.session_state.scenario_a = current_scenario
    with c_btn2:
        if st.button("💾 Save as Scenario B", use_container_width=True):
            st.session_state.scenario_b = current_scenario
    with c_btn3:
        if st.button("🗑️ Clear Scenarios", use_container_width=True):
            st.session_state.scenario_a = None
            st.session_state.scenario_b = None

    if st.session_state.scenario_a or st.session_state.scenario_b:
        scenarios = []
        if st.session_state.scenario_a:
            scenarios.append({"Scenario": "A (Saved)"} | st.session_state.scenario_a)
        if st.session_state.scenario_b:
            scenarios.append({"Scenario": "B (Saved)"} | st.session_state.scenario_b)
        
        # Add current for easy compare if we only have one saved
        if len(scenarios) == 1:
            scenarios.append({"Scenario": "Current"} | current_scenario)
            
        df_compare = pd.DataFrame(scenarios).set_index("Scenario").T
        st.dataframe(df_compare, use_container_width=True)
        
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ────────────────────────────────────────
    # ROW 7 — MODEL INFO & FOOTER
    # ────────────────────────────────────────
    with st.expander("🤖 Model & System Information", expanded=False):
        metrics = load_metrics()
        if metrics:
            best_name = metrics.get("best_model", "Unknown")
            cols = st.columns(3)
            model_list = [k for k in metrics if k != "best_model"]
            for i, name in enumerate(model_list):
                m = metrics[name]
                with cols[i % 3]:
                    star = "⭐ " if name == best_name else ""
                    st.markdown(f"""
                    **{star}{name}**
                    - R² Score : `{m.get('R2', 0):.4f}`
                    - RMSE     : `{m.get('RMSE', 0):.3f} MPa`
                    - MAE      : `{m.get('MAE',  0):.3f} MPa`
                    - CV R²    : `{m.get('CV_R2_mean', 0):.4f} ± {m.get('CV_R2_std', 0):.4f}`
                    """)

        st.markdown(f"""
        **System Assumptions:**
        | Parameter | Value |
        |---|---|
        | Casting Time | {times_config["Casting"]} hours |
        | Demould Time | {times_config["Demould"]} hours |
        | Reset Time | {times_config["Reset"]} hours |
        | Steam Curing Speed Factor | {config.STEAM_SPEEDUP:.2f}× ({int((config.STEAM_SPEEDUP-1)*100)}% faster) |
        | Normal Curing Cost | ₹{costs_config["Normal"]}/hour |
        | Steam Curing Cost | ₹{costs_config["Steam"]}/hour |
        | Yard Holding Cost | ₹{costs_config["Yard"]}/hour |
        | Material Base Cost | ₹{costs_config["Material"]}/m³ |
        | Dataset | UCI Concrete Compressive Strength (1030 records) |
        """)

    # FOOTER
    st.markdown("""
    <div style='text-align:center; color:#9CA3AF; font-size:0.78rem;
                padding:20px 0 8px; border-top:1px solid #E5E7EB; margin-top:20px;'>
      🏗️ AI-Powered Cycle Time Optimizer · Precast Yard Decision Support System<br>
      Built with  using Python · Streamlit · scikit-learn · UCI Dataset<br>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
