import os
import io
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Elective Wait Performance",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# COLOURS
# ─────────────────────────────────────────────
# Consistent semantic colours for activity types — used across all charts
ACTIVITY_COLOURS = {
    "first":     "#1e3a8a",   # navy
    "fu":        "#0891b2",   # teal
    "surgery":   "#ea580c",   # orange
    "non_act":   "#94a3b8",   # slate (for stops by source chart only)
}

DATA = {
    "primary":   "#1e3a8a",
    "secondary": "#0891b2",
    "tertiary":  "#7c3aed",
    "quaternary":"#ea580c",
    "muted":     "#94a3b8",
    "plan":      "#cbd5e1",
    "plan_line": "#64748b",
    "unaccounted": "#7c3aed",  # purple for unaccounted change
}

SIGNAL = {
    "good":      "#0d9488",
    "warn":      "#d97706",
    "bad":       "#b91c1c",
    "good_bg":   "#ecfdf5",
    "warn_bg":   "#fffbeb",
    "bad_bg":    "#fef2f2",
    "neutral":   "#475569",
}

UI = {
    "bg":        "#ffffff",
    "card":      "#f8fafc",
    "border":    "#e2e8f0",
    "border_lt": "#f1f5f9",
    "text":      "#0f172a",
    "text_mid":  "#475569",
    "text_dim":  "#94a3b8",
    "label":     "#64748b",
}

FONT_STACK = ('-apple-system, BlinkMacSystemFont, "Segoe UI", '
              'Roboto, "Helvetica Neue", Arial, sans-serif')
NUM_FONT_STACK = ('"SF Mono", "Roboto Mono", "Cascadia Mono", '
                  'Consolas, "Liberation Mono", Menlo, monospace')

# ─────────────────────────────────────────────
# STYLES (page-level only)
# ─────────────────────────────────────────────
st.markdown(f"""
<style>
    html, body, [class*="css"] {{
        font-family: {FONT_STACK};
        color: {UI["text"]};
    }}
    .main {{ background-color: {UI["bg"]}; padding-top: 1rem; }}

    .verdict {{
        background: {UI["card"]};
        border: 1px solid {UI["border"]};
        border-radius: 8px;
        padding: 24px 32px;
        margin-bottom: 16px;
        display: flex;
        align-items: stretch;
        justify-content: space-between;
    }}
    .verdict-left {{ flex: 1; padding-right: 32px; }}
    .verdict-label {{
        font-size: 11px;
        color: {UI["label"]};
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 10px;
        font-weight: 500;
    }}
    .verdict-headline {{
        font-size: 22px;
        font-weight: 400;
        color: {UI["text"]};
        line-height: 1.4;
        margin-bottom: 14px;
    }}
    .verdict-bullets {{
        display: flex;
        flex-direction: column;
        gap: 6px;
        font-size: 14px;
        color: {UI["text_mid"]};
        line-height: 1.5;
    }}
    .verdict-bullet {{
        display: flex; align-items: baseline; gap: 8px;
    }}
    .verdict-bullet-marker {{
        color: {UI["text_dim"]};
        font-family: {NUM_FONT_STACK};
        font-size: 10px;
    }}
    .accent-good {{ color: {SIGNAL["good"]}; font-weight: 600; }}
    .accent-bad  {{ color: {SIGNAL["bad"]}; font-weight: 600; }}
    .accent-warn {{ color: {SIGNAL["warn"]}; font-weight: 600; }}
    .verdict-right {{
        text-align: right;
        padding-left: 36px;
        border-left: 1px solid {UI["border"]};
        display: flex; flex-direction: column; justify-content: center;
    }}
    .verdict-number {{
        font-family: {NUM_FONT_STACK};
        font-size: 38px;
        font-weight: 600;
        letter-spacing: -0.02em;
    }}
    .verdict-sub {{
        font-family: {NUM_FONT_STACK};
        font-size: 12px;
        color: {UI["label"]};
        margin-top: 6px;
    }}

    .pipeline {{
        display: flex;
        background: {UI["card"]};
        border: 1px solid {UI["border"]};
        border-radius: 8px;
        padding: 18px 0;
        margin-bottom: 26px;
    }}
    .pipe-step {{
        flex: 1;
        padding: 4px 14px;
        text-align: center;
        position: relative;
    }}
    .pipe-step:not(:last-child)::after {{
        content: "→";
        position: absolute;
        right: -6px; top: 50%; transform: translateY(-50%);
        color: {UI["text_dim"]}; font-size: 14px;
    }}
    .pipe-label {{
        font-size: 11px;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: {UI["label"]};
        font-weight: 500;
    }}
    .pipe-value {{
        font-family: {NUM_FONT_STACK};
        font-size: 24px;
        color: {UI["text"]};
        font-weight: 600;
        margin: 8px 0 4px 0;
        letter-spacing: -0.02em;
    }}
    .pipe-delta {{
        font-family: {NUM_FONT_STACK};
        font-size: 12px;
    }}
    .delta-good {{ color: {SIGNAL["good"]}; }}
    .delta-bad  {{ color: {SIGNAL["bad"]}; }}
    .delta-flat {{ color: {UI["text_dim"]}; }}

    .section-h {{
        font-size: 16px;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: {UI["label"]};
        margin: 28px 0 14px 0;
        padding-bottom: 8px;
        border-bottom: 1px solid {UI["border_lt"]};
    }}

    .small-table {{ margin-bottom: 8px; }}
    .wait-table-wrap {{ max-width: 640px; margin: 12px auto 0 auto; }}

    div[data-testid="stSidebar"] {{ background-color: {UI["card"]}; }}
    h1, h2, h3 {{ color: {UI["text"]} !important; }}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
CSV_FILENAME = "elective_data.csv"
CSV_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else ".",
    CSV_FILENAME
)

REQUIRED_COLS = [
    "specialty", "month",
    "referrals", "rtt_starts", "plan_rtt_starts",
    "firsts", "follow_ups", "surgeries",
    "plan_firsts", "plan_fu", "plan_surg",
    "rtt_firsts", "rtt_fu", "rtt_surg",
    "pct_18w_firsts", "pct_18w_fu", "pct_18w_surg",
    "bl_stop_rate_first", "bl_stop_rate_fu", "bl_stop_rate_surg",
    "stops_from_firsts", "stops_from_fu", "stops_from_surg",
    "non_act_stops", "bl_non_act_stops", "plan_total_stops",
    "waiting_list", "plan_waiting_list",
    "pct_under_18", "plan_pct_under_18", "plan_monthly_growth_pct",
]


def load_csv(path):
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    df["month"] = pd.to_datetime(df["month"])
    return df


def simulate_data():
    rng = np.random.default_rng(7)
    perf = {
        "Orthopaedics":     dict(act=0.92, prod=0.93, unacc=0.012, base=dict(refs=820, rtt_rate=0.78, p_first=560, p_fu=1180, p_surg=210, sp_first=0.42, sp_fu=0.08, sp_surg=0.95, non_act=42, plan_growth=-3.0, wl=4200, pct18=0.58)),
        "General Surgery":  dict(act=1.04, prod=1.02, unacc=0.005, base=dict(refs=640, rtt_rate=0.72, p_first=470, p_fu=860,  p_surg=240, sp_first=0.40, sp_fu=0.07, sp_surg=0.92, non_act=33, plan_growth=-2.5, wl=2800, pct18=0.65)),
        "Cardiology":       dict(act=1.01, prod=0.97, unacc=0.008, base=dict(refs=510, rtt_rate=0.68, p_first=360, p_fu=920,  p_surg=80,  sp_first=0.48, sp_fu=0.10, sp_surg=0.90, non_act=26, plan_growth=-2.0, wl=2200, pct18=0.62)),
        "Gynaecology":    dict(act=1.06, prod=1.04, unacc=0.003, base=dict(refs=730, rtt_rate=0.65, p_first=500, p_fu=820,  p_surg=300, sp_first=0.35, sp_fu=0.06, sp_surg=0.96, non_act=38, plan_growth=-3.5, wl=3600, pct18=0.60)),
        "ENT":              dict(act=0.96, prod=1.00, unacc=0.006, base=dict(refs=590, rtt_rate=0.80, p_first=450, p_fu=700,  p_surg=180, sp_first=0.45, sp_fu=0.08, sp_surg=0.94, non_act=28, plan_growth=-3.0, wl=2400, pct18=0.70)),
        "Urology":          dict(act=1.02, prod=1.01, unacc=0.004, base=dict(refs=440, rtt_rate=0.74, p_first=330, p_fu=680,  p_surg=140, sp_first=0.43, sp_fu=0.08, sp_surg=0.93, non_act=21, plan_growth=-2.0, wl=1900, pct18=0.68)),
        "Gastroenterology": dict(act=0.88, prod=0.91, unacc=0.015, base=dict(refs=380, rtt_rate=0.70, p_first=280, p_fu=620,  p_surg=110, sp_first=0.40, sp_fu=0.09, sp_surg=0.91, non_act=19, plan_growth=-1.5, wl=1700, pct18=0.66)),
        "Dermatology":      dict(act=0.94, prod=0.95, unacc=0.018, base=dict(refs=610, rtt_rate=0.55, p_first=420, p_fu=560,  p_surg=90,  sp_first=0.50, sp_fu=0.10, sp_surg=0.88, non_act=36, plan_growth=-2.0, wl=2600, pct18=0.55)),
        "Rheumatology":     dict(act=1.03, prod=1.05, unacc=0.002, base=dict(refs=290, rtt_rate=0.82, p_first=220, p_fu=640,  p_surg=20,  sp_first=0.55, sp_fu=0.12, sp_surg=0.85, non_act=17, plan_growth=-1.5, wl=1100, pct18=0.75)),
        "Neurology":        dict(act=0.97, prod=0.98, unacc=0.007, base=dict(refs=350, rtt_rate=0.75, p_first=260, p_fu=680,  p_surg=40,  sp_first=0.50, sp_fu=0.10, sp_surg=0.87, non_act=24, plan_growth=-2.0, wl=1500, pct18=0.64)),
    }

    months = pd.date_range("2025-04-01", periods=13, freq="MS")
    records = []

    for spec, cfg in perf.items():
        bp = cfg["base"]
        wl = bp["wl"]
        pct_u18 = bp["pct18"]
        act_bias = cfg["act"]
        prod_bias = cfg["prod"]
        unacc_rate = cfg["unacc"]  # % of waiting list pathways that drop off untracked

        for i, month in enumerate(months):
            seasonal = 1 + 0.06 * np.sin(2 * np.pi * i / 12)
            noise = rng.uniform(0.95, 1.05)

            refs = int(bp["refs"] * seasonal * noise)
            rtt_starts = int(refs * bp["rtt_rate"] * rng.uniform(0.96, 1.04))
            plan_rtt_starts = int(bp["refs"] * bp["rtt_rate"])

            firsts = int(bp["p_first"] * act_bias * rng.uniform(0.94, 1.06))
            follow_ups = int(bp["p_fu"] * act_bias * rng.uniform(0.94, 1.06))
            surgeries = int(bp["p_surg"] * act_bias * rng.uniform(0.92, 1.08))

            rtt_firsts = int(firsts * rng.uniform(0.70, 0.85))
            rtt_fu = int(follow_ups * rng.uniform(0.50, 0.70))
            rtt_surg = int(surgeries * rng.uniform(0.85, 0.95))

            pct_18w_firsts = rng.uniform(0.25, 0.50)
            pct_18w_fu = rng.uniform(0.30, 0.55)
            pct_18w_surg = rng.uniform(0.45, 0.70)

            sp_first_act = bp["sp_first"] * prod_bias * rng.uniform(0.95, 1.05)
            sp_fu_act = bp["sp_fu"] * prod_bias * rng.uniform(0.93, 1.07)
            sp_surg_act = bp["sp_surg"] * prod_bias * rng.uniform(0.97, 1.02)

            s_f = int(rtt_firsts * sp_first_act)
            s_fu = int(rtt_fu * sp_fu_act)
            s_s = int(rtt_surg * sp_surg_act)
            non_act = int(bp["non_act"] * rng.uniform(0.88, 1.12))
            total_stops = s_f + s_fu + s_s + non_act

            plan_total_stops = (
                int(int(bp["p_first"] * 0.78) * bp["sp_first"])
                + int(int(bp["p_fu"] * 0.60) * bp["sp_fu"])
                + int(int(bp["p_surg"] * 0.90) * bp["sp_surg"])
                + bp["non_act"]
            )

            # Apply the accounted-for change first, then an additional unaccounted reduction
            accounted_change = rtt_starts - total_stops
            unacc = int(-wl * unacc_rate * rng.uniform(0.5, 1.5))  # negative = list shrinks unexplained
            wl += accounted_change + unacc
            pct_u18 = max(0.4, min(0.85, pct_u18 + rng.uniform(-0.012, 0.012)))

            plan_wl = int(bp["wl"] * ((1 + bp["plan_growth"] / 100) ** (i + 1)))
            plan_pct18 = min(0.92, bp["pct18"] + 0.005 * (i + 1))

            records.append({
                "specialty": spec, "month": month,
                "referrals": refs, "rtt_starts": rtt_starts, "plan_rtt_starts": plan_rtt_starts,
                "firsts": firsts, "follow_ups": follow_ups, "surgeries": surgeries,
                "plan_firsts": bp["p_first"], "plan_fu": bp["p_fu"], "plan_surg": bp["p_surg"],
                "rtt_firsts": rtt_firsts, "rtt_fu": rtt_fu, "rtt_surg": rtt_surg,
                "pct_18w_firsts": pct_18w_firsts, "pct_18w_fu": pct_18w_fu, "pct_18w_surg": pct_18w_surg,
                "bl_stop_rate_first": bp["sp_first"], "bl_stop_rate_fu": bp["sp_fu"], "bl_stop_rate_surg": bp["sp_surg"],
                "stops_from_firsts": s_f, "stops_from_fu": s_fu, "stops_from_surg": s_s,
                "non_act_stops": non_act, "bl_non_act_stops": bp["non_act"],
                "plan_total_stops": plan_total_stops,
                "waiting_list": max(wl, 500), "plan_waiting_list": plan_wl,
                "pct_under_18": pct_u18, "plan_pct_under_18": plan_pct18,
                "plan_monthly_growth_pct": bp["plan_growth"],
            })
    return pd.DataFrame(records)


@st.cache_data
def get_data():
    if os.path.exists(CSV_PATH):
        try:
            df = load_csv(CSV_PATH)
            return df, "csv", None
        except Exception as e:
            return simulate_data(), "csv_error", str(e)
    return simulate_data(), "simulated", None


def enrich(df):
    df = df.copy()
    df = df.sort_values(["specialty", "month"]).reset_index(drop=True)

    df["stop_rate_first"] = df["stops_from_firsts"] / df["rtt_firsts"].replace(0, np.nan)
    df["stop_rate_fu"]    = df["stops_from_fu"]    / df["rtt_fu"].replace(0, np.nan)
    df["stop_rate_surg"]  = df["stops_from_surg"]  / df["rtt_surg"].replace(0, np.nan)
    df[["stop_rate_first", "stop_rate_fu", "stop_rate_surg"]] = df[["stop_rate_first", "stop_rate_fu", "stop_rate_surg"]].fillna(0)

    df["act_stops"] = df["stops_from_firsts"] + df["stops_from_fu"] + df["stops_from_surg"]
    df["total_stops"] = df["act_stops"] + df["non_act_stops"]
    df["accounted_list_change"] = df["rtt_starts"] - df["total_stops"]

    # Previous waiting list per specialty
    df["prev_waiting_list"] = df.groupby("specialty")["waiting_list"].shift(1)
    df["actual_list_change"] = df["waiting_list"] - df["prev_waiting_list"]
    df["unaccounted_change"] = df["actual_list_change"] - df["accounted_list_change"]

    df["total_activity"] = df["firsts"] + df["follow_ups"] + df["surgeries"]
    df["plan_total_activity"] = df["plan_firsts"] + df["plan_fu"] + df["plan_surg"]
    df["rtt_share_first"] = df["rtt_firsts"] / df["firsts"].replace(0, np.nan)
    df["rtt_share_fu"] = df["rtt_fu"] / df["follow_ups"].replace(0, np.nan)
    df["rtt_share_surg"] = df["rtt_surg"] / df["surgeries"].replace(0, np.nan)
    df[["rtt_share_first", "rtt_share_fu", "rtt_share_surg"]] = df[["rtt_share_first", "rtt_share_fu", "rtt_share_surg"]].fillna(0)
    return df


def apply_productivity_baseline(df, mode):
    """
    Override bl_stop_rate_first/fu/surg based on user choice, then recompute exp_act_stops.

    "Prior month": use last month's actual stop rates per specialty.
    "Last 12 months": use trailing 12-month mean stop rates per specialty.

    Falls back to the static CSV values when there isn't enough history (e.g. first month).
    """
    df = df.copy()

    # Static fallback from CSV
    static_f = df["bl_stop_rate_first"].copy()
    static_fu = df["bl_stop_rate_fu"].copy()
    static_s = df["bl_stop_rate_surg"].copy()

    if mode == "Prior month":
        # Each row's baseline = previous row's actual stop rate (within specialty)
        dyn_f = df.groupby("specialty")["stop_rate_first"].shift(1)
        dyn_fu = df.groupby("specialty")["stop_rate_fu"].shift(1)
        dyn_s = df.groupby("specialty")["stop_rate_surg"].shift(1)
    else:  # Last 12 months
        # Rolling 12-month mean of actual stop rate (excluding current row)
        def rolling_excl(s):
            return s.shift(1).rolling(window=12, min_periods=1).mean()
        dyn_f = df.groupby("specialty")["stop_rate_first"].transform(rolling_excl)
        dyn_fu = df.groupby("specialty")["stop_rate_fu"].transform(rolling_excl)
        dyn_s = df.groupby("specialty")["stop_rate_surg"].transform(rolling_excl)

    # Use dynamic where available, otherwise static
    df["bl_stop_rate_first"] = dyn_f.where(dyn_f.notna() & (dyn_f > 0), static_f)
    df["bl_stop_rate_fu"]    = dyn_fu.where(dyn_fu.notna() & (dyn_fu > 0), static_fu)
    df["bl_stop_rate_surg"]  = dyn_s.where(dyn_s.notna() & (dyn_s > 0), static_s)

    # Recompute expected activity stops with the dynamic baseline
    df["exp_act_stops"] = (
        df["rtt_firsts"] * df["bl_stop_rate_first"]
        + df["rtt_fu"] * df["bl_stop_rate_fu"]
        + df["rtt_surg"] * df["bl_stop_rate_surg"]
    ).astype(int)

    return df


df_all, data_source, data_error = get_data()
df_all = enrich(df_all)

SPECIALTIES = sorted(df_all["specialty"].unique().tolist())
MONTHS = sorted(df_all["month"].unique())


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Elective Performance")
    st.markdown("---")
    specialty_options = ["All Specialties"] + SPECIALTIES
    selected_specialty = st.selectbox("Specialty", specialty_options)

    month_labels = [pd.Timestamp(m).strftime("%b %Y") for m in MONTHS]
    selected_month_idx = st.selectbox(
        "Reporting Month",
        range(len(month_labels)),
        format_func=lambda i: month_labels[i],
        index=len(month_labels) - 1,
    )
    selected_month = MONTHS[selected_month_idx]

    st.markdown("---")
    # Comparison baseline is always prior month for now; add productivity baseline selector
    compare_mode = "Prior month"

    productivity_baseline = st.radio(
        "Productivity baseline",
        ["Prior month", "Last 12 months"],
        help="Reference clock-stopping productivity used to compute expected stops and productivity deltas."
    )

    st.markdown("---")
    # Export data button
    export_df = df_all.drop(columns=["prev_waiting_list"], errors="ignore").copy()
    export_df["month"] = pd.to_datetime(export_df["month"]).dt.strftime("%Y-%m-%d")
    csv_buffer = io.StringIO()
    export_df.to_csv(csv_buffer, index=False)
    st.download_button(
        label="Export data (CSV)",
        data=csv_buffer.getvalue(),
        file_name=f"elective_data_{pd.Timestamp(selected_month).strftime('%Y_%m')}.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if data_source == "csv_error":
        st.warning(f"CSV found but failed to load:\n\n{data_error}\n\nUsing simulated data.")


# Apply the user's productivity baseline choice to df_all
df_all = apply_productivity_baseline(df_all, productivity_baseline)


# ─────────────────────────────────────────────
# DATA HELPERS
# ─────────────────────────────────────────────
def get_period(month, specialty):
    d = df_all[df_all["month"] == month]
    if specialty != "All Specialties":
        d = d[d["specialty"] == specialty]
    mean_cols = ["pct_18w_firsts", "pct_18w_fu", "pct_18w_surg",
                 "pct_under_18", "plan_pct_under_18",
                 "stop_rate_first", "stop_rate_fu", "stop_rate_surg",
                 "bl_stop_rate_first", "bl_stop_rate_fu", "bl_stop_rate_surg",
                 "rtt_share_first", "rtt_share_fu", "rtt_share_surg",
                 "plan_monthly_growth_pct"]
    sum_part = d.drop(columns=mean_cols + ["specialty", "month"], errors="ignore").sum(numeric_only=True)
    mean_part = d[[c for c in mean_cols if c in d.columns]].mean(numeric_only=True)
    return pd.concat([sum_part, mean_part])


def get_bl(month, specialty, mode):
    """Return data for the previous month (currently the only baseline option)."""
    idx = MONTHS.index(month)
    bl = MONTHS[max(0, idx - 1)]
    return get_period(bl, specialty)


current = get_period(selected_month, selected_specialty)
baseline = get_bl(selected_month, selected_specialty, compare_mode)


def delta_pct(a, b):
    return 0 if b == 0 else (a - b) / b * 100


def fmt_pct_diff(actual, base):
    pct = delta_pct(actual, base)
    if abs(pct) < 0.1:
        return "—"
    diff = actual - base
    sign = "▲" if diff > 0 else "▼"
    return f"{sign} {abs(diff):,.0f} ({abs(pct):.1f}%)"


def fmt_pp_diff(actual_pct, base_pct):
    diff = actual_pct - base_pct
    if abs(diff) < 0.05:
        return "—"
    sign = "▲" if diff > 0 else "▼"
    return f"{sign} {abs(diff):.1f}pp"


def fmt_abs_diff(actual, base):
    """Absolute difference only — used for signed values where % is misleading."""
    diff = actual - base
    if abs(diff) < 1:
        return "—"
    sign = "▲" if diff > 0 else "▼"
    return f"{sign} {abs(diff):,.0f}"


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown(f"## {selected_specialty}  ·  {pd.Timestamp(selected_month).strftime('%B %Y')}")


# ─────────────────────────────────────────────
# VERDICT BANNER
# ─────────────────────────────────────────────
plan_wl = int(current["plan_waiting_list"])
actual_wl = int(current["waiting_list"])
gap_vs_plan = actual_wl - plan_wl

refs = int(current["referrals"])
bl_refs = int(baseline["referrals"])
starts = int(current["rtt_starts"]); plan_starts = int(current["plan_rtt_starts"])
total_stops = int(current["total_stops"]); plan_stops = int(current["plan_total_stops"])
accounted_change = int(current["accounted_list_change"])
unaccounted_change = int(current["unaccounted_change"]) if not pd.isna(current["unaccounted_change"]) else 0
actual_change = int(current["actual_list_change"]) if not pd.isna(current["actual_list_change"]) else accounted_change
pct_u18 = float(current["pct_under_18"]) * 100
plan_pct_u18 = float(current["plan_pct_under_18"]) * 100
total_activity = int(current["total_activity"])
plan_activity = int(current["plan_total_activity"])

if gap_vs_plan <= -50:
    verdict_text = f'Waiting list is <span class="accent-good">{abs(gap_vs_plan):,} smaller</span> than plan for this month.'
    verdict_css, verdict_arrow = "delta-good", "▼"
elif gap_vs_plan <= 50:
    verdict_text = f'Waiting list is <span class="accent-warn">tracking plan</span> this month ({gap_vs_plan:+,} vs plan).'
    verdict_css, verdict_arrow = "delta-flat", "▬"
else:
    verdict_text = f'Waiting list is <span class="accent-bad">{gap_vs_plan:,} larger</span> than plan for this month.'
    verdict_css, verdict_arrow = "delta-bad", "▲"

bullets = []

if actual_change > 0:
    bullets.append(
        f'Waiting list <span class="accent-bad">grew by {actual_change:,}</span> '
        f'({starts:,} starts, {total_stops:,} stops).'
    )
elif actual_change < 0:
    bullets.append(
        f'Waiting list <span class="accent-good">shrank by {abs(actual_change):,}</span> '
        f'({starts:,} starts, {total_stops:,} stops).'
    )
else:
    bullets.append(f'Waiting list flat ({starts:,} starts, {total_stops:,} stops).')

stops_diff = total_stops - plan_stops
stops_pct = delta_pct(total_stops, plan_stops)
if stops_diff >= 30:
    bullets.append(f'Clock stops <span class="accent-good">{abs(stops_diff):,} above plan</span> ({stops_pct:+.1f}%).')
elif stops_diff <= -30:
    bullets.append(f'Clock stops <span class="accent-bad">{abs(stops_diff):,} below plan</span> ({stops_pct:+.1f}%).')
else:
    bullets.append(f'Clock stops broadly on plan ({stops_diff:+,}).')

pct_u18_diff = pct_u18 - plan_pct_u18
if pct_u18_diff >= 0.5:
    bullets.append(f'% under 18 weeks <span class="accent-good">{abs(pct_u18_diff):.1f}pp above plan</span> ({pct_u18:.1f}% vs plan {plan_pct_u18:.1f}%).')
elif pct_u18_diff <= -0.5:
    bullets.append(f'% under 18 weeks <span class="accent-bad">{abs(pct_u18_diff):.1f}pp below plan</span> ({pct_u18:.1f}% vs plan {plan_pct_u18:.1f}%).')
else:
    bullets.append(f'% under 18 weeks on plan ({pct_u18:.1f}%).')

# Bullet 4: unaccounted change, if material
if abs(unaccounted_change) >= 20:
    direction = "shrank" if unaccounted_change < 0 else "grew"
    bullets.append(
        f'<span class="accent-warn">{abs(unaccounted_change):,} pathways {direction} '
        f'without a registered clock stop</span> — data quality follow-up needed.'
    )

bullets_html = "".join(
    f'<div class="verdict-bullet"><span class="verdict-bullet-marker">◆</span><span>{b}</span></div>'
    for b in bullets
)

st.markdown(
    '<div class="verdict">'
    '<div class="verdict-left">'
    '<div class="verdict-label">Headline</div>'
    f'<div class="verdict-headline">{verdict_text}</div>'
    f'<div class="verdict-bullets">{bullets_html}</div>'
    '</div>'
    '<div class="verdict-right">'
    '<div class="verdict-label">Wait list vs plan</div>'
    f'<div class="verdict-number {verdict_css}">{verdict_arrow} {gap_vs_plan:+,}</div>'
    f'<div class="verdict-sub">Plan: {plan_wl:,} · Actual: {actual_wl:,}</div>'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)


# ─────────────────────────────────────────────
# PIPELINE STRIP
# ─────────────────────────────────────────────
def pipe_delta_html(actual, base, label, invert=False, is_pp=False):
    if is_pp:
        diff = actual - base
        if abs(diff) < 0.1:
            return f'<span class="delta-flat">▬ {label}</span>'
        sign = "▲" if diff > 0 else "▼"
        css = "delta-good" if diff > 0 else "delta-bad"
        if invert:
            css = "delta-bad" if diff > 0 else "delta-good"
        return f'<span class="{css}">{sign} {abs(diff):.1f}pp {label}</span>'
    pct = delta_pct(actual, base)
    if abs(pct) < 1:
        return f'<span class="delta-flat">▬ {label}</span>'
    diff = actual - base
    sign = "▲" if diff > 0 else "▼"
    css = "delta-good" if diff > 0 else "delta-bad"
    if invert:
        css = "delta-bad" if diff > 0 else "delta-good"
    return f'<span class="{css}">{sign} {abs(pct):.1f}% {label}</span>'


pipeline_html = '<div class="pipeline">'
pipeline_html += (
    f'<div class="pipe-step"><div class="pipe-label">Referrals</div>'
    f'<div class="pipe-value">{refs:,}</div>'
    f'<div class="pipe-delta">{pipe_delta_html(refs, bl_refs, "vs base", invert=True)}</div></div>'
)
pipeline_html += (
    f'<div class="pipe-step"><div class="pipe-label">RTT Starts</div>'
    f'<div class="pipe-value">{starts:,}</div>'
    f'<div class="pipe-delta">{pipe_delta_html(starts, plan_starts, "vs plan", invert=True)}</div></div>'
)
pipeline_html += (
    f'<div class="pipe-step"><div class="pipe-label">Activity</div>'
    f'<div class="pipe-value">{total_activity:,}</div>'
    f'<div class="pipe-delta">{pipe_delta_html(total_activity, plan_activity, "vs plan")}</div></div>'
)
pipeline_html += (
    f'<div class="pipe-step"><div class="pipe-label">Clock Stops</div>'
    f'<div class="pipe-value">{total_stops:,}</div>'
    f'<div class="pipe-delta">{pipe_delta_html(total_stops, plan_stops, "vs plan")}</div></div>'
)
pipeline_html += (
    f'<div class="pipe-step"><div class="pipe-label">List Δ</div>'
    f'<div class="pipe-value">{actual_change:+,}</div>'
    f'<div class="pipe-delta delta-flat">actual change</div></div>'
)
pipeline_html += (
    f'<div class="pipe-step"><div class="pipe-label">% &lt;18w</div>'
    f'<div class="pipe-value">{pct_u18:.1f}%</div>'
    f'<div class="pipe-delta">{pipe_delta_html(pct_u18, plan_pct_u18, "vs plan", is_pp=True)}</div></div>'
)
pipeline_html += (
    f'<div class="pipe-step"><div class="pipe-label">Wait List</div>'
    f'<div class="pipe-value">{actual_wl:,}</div>'
    f'<div class="pipe-delta">{pipe_delta_html(actual_wl, plan_wl, "vs plan", invert=True)}</div></div>'
)
pipeline_html += '</div>'
st.markdown(pipeline_html, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CHARTS
# ─────────────────────────────────────────────
st.markdown('<div class="section-h">Summary</div>', unsafe_allow_html=True)

firsts = int(current["firsts"]); plan_f = int(current["plan_firsts"])
fus = int(current["follow_ups"]); plan_fu_v = int(current["plan_fu"])
surg = int(current["surgeries"]); plan_s = int(current["plan_surg"])
non_act = int(current["non_act_stops"])
bl_non_act = int(baseline["non_act_stops"]) if "non_act_stops" in baseline.index else int(current["bl_non_act_stops"])
sf = int(current["stops_from_firsts"])
sfu = int(current["stops_from_fu"])
ss = int(current["stops_from_surg"])
bl_sf = int(baseline["stops_from_firsts"]) if "stops_from_firsts" in baseline.index else 0
bl_sfu = int(baseline["stops_from_fu"]) if "stops_from_fu" in baseline.index else 0
bl_ss = int(baseline["stops_from_surg"]) if "stops_from_surg" in baseline.index else 0

base_label = "Prior month"


# WATERFALL — now with unaccounted step
wf_x = ["RTT clock<br>starts",
        "− First appt<br>stops",
        "− Follow-up<br>stops",
        "− Surgery<br>stops",
        "− Non-activity<br>stops",
        "Unaccounted<br>change",
        "Actual list<br>change"]
wf_y = [starts, -sf, -sfu, -ss, -non_act, unaccounted_change, None]
wf_text = [f"+{starts:,}", f"−{sf:,}", f"−{sfu:,}", f"−{ss:,}", f"−{non_act:,}",
           f"{unaccounted_change:+,}", f"{actual_change:+,}"]
wf_measure = ["absolute", "relative", "relative", "relative", "relative", "relative", "total"]

fig_wf = go.Figure(go.Waterfall(
    orientation="v",
    measure=wf_measure,
    x=wf_x,
    y=wf_y,
    text=wf_text,
    textposition="outside",
    textfont=dict(size=12, color=UI["text"]),
    connector=dict(line=dict(color=UI["border"], width=1)),
    increasing=dict(marker=dict(color=DATA["primary"])),
    decreasing=dict(marker=dict(color=DATA["secondary"])),
    totals=dict(marker=dict(color=DATA["muted"])),
    cliponaxis=False,
))
# Annotate the unaccounted bar in a distinct colour to flag data quality
# (Waterfall doesn't easily allow per-bar colours, so add an annotation marker)
fig_wf.update_layout(
    title=dict(text="How the waiting list moved this month",
               font=dict(size=14, color=UI["text_mid"]), x=0, y=0.97),
    height=360,
    margin=dict(l=20, r=20, t=60, b=50),
    paper_bgcolor=UI["bg"], plot_bgcolor=UI["bg"],
    font=dict(size=11, color=UI["label"]),
    showlegend=False,
    xaxis=dict(showgrid=False, zeroline=False, tickfont=dict(size=11)),
    yaxis=dict(showgrid=True, gridcolor=UI["border_lt"], zeroline=False, title=""),
)
st.plotly_chart(fig_wf, use_container_width=True)


# ─── 3-CHART ROW: consistent activity colours ──
def horizontal_bars_per_type(actuals, refs, labels, colours, ref_label, title,
                              fmt=lambda v: f"{v:,.0f}",
                              xaxis_title="", height=320):
    """
    Grouped horizontal bars with per-row colour.
    Each row's actual bar gets its own colour from `colours`.
    """
    fig = go.Figure()

    # Reference bars (plan/baseline) — single neutral colour, behind
    fig.add_trace(go.Bar(
        y=labels, x=refs, orientation="h",
        marker=dict(color=DATA["plan"]),
        name=ref_label,
        text=[fmt(v) for v in refs],
        textposition="inside",
        insidetextanchor="end",
        textfont=dict(size=11, color=UI["text_mid"]),
        width=0.36, offsetgroup=0,
        hovertemplate=f"{ref_label}: %{{x}}<extra></extra>",
    ))
    # Actuals — coloured per activity type
    fig.add_trace(go.Bar(
        y=labels, x=actuals, orientation="h",
        marker=dict(color=colours),
        name="Actual",
        text=[fmt(v) for v in actuals],
        textposition="inside",
        insidetextanchor="end",
        textfont=dict(size=11, color="white"),
        width=0.36, offsetgroup=1,
        hovertemplate="Actual: %{x}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=13, color=UI["text_mid"]), x=0, y=0.97),
        height=height,
        margin=dict(l=10, r=15, t=50, b=50),
        paper_bgcolor=UI["bg"], plot_bgcolor=UI["bg"],
        font=dict(size=11, color=UI["label"]),
        barmode="group",
        showlegend=True,
        legend=dict(orientation="h", y=-0.16, x=0, font=dict(size=11)),
        xaxis=dict(showgrid=True, gridcolor=UI["border_lt"], zeroline=False, title=xaxis_title),
        yaxis=dict(showgrid=False, zeroline=False, autorange="reversed", tickfont=dict(size=12)),
    )
    return fig


col1, col2, col3 = st.columns(3)

ACTIVITY_LABELS = ["First appts", "Follow-ups", "Surgeries"]
ACTIVITY_BAR_COLOURS = [ACTIVITY_COLOURS["first"], ACTIVITY_COLOURS["fu"], ACTIVITY_COLOURS["surgery"]]

rtt_share_first = float(current["rtt_share_first"]) * 100
rtt_share_fu_v = float(current["rtt_share_fu"]) * 100
rtt_share_surg_v = float(current["rtt_share_surg"]) * 100
bl_rtt_share_first = float(baseline["rtt_share_first"]) * 100
bl_rtt_share_fu = float(baseline["rtt_share_fu"]) * 100
bl_rtt_share_surg = float(baseline["rtt_share_surg"]) * 100
pct_18w_f = float(current["pct_18w_firsts"]) * 100
pct_18w_fu = float(current["pct_18w_fu"]) * 100
pct_18w_s = float(current["pct_18w_surg"]) * 100
bl_pct_18w_f = float(baseline["pct_18w_firsts"]) * 100
bl_pct_18w_fu = float(baseline["pct_18w_fu"]) * 100
bl_pct_18w_s = float(baseline["pct_18w_surg"]) * 100

with col1:
    fig_a = horizontal_bars_per_type(
        actuals=[firsts, fus, surg],
        refs=[plan_f, plan_fu_v, plan_s],
        labels=ACTIVITY_LABELS,
        colours=ACTIVITY_BAR_COLOURS,
        ref_label="Plan",
        title="Activity volume vs plan",
    )
    st.plotly_chart(fig_a, use_container_width=True)

with col2:
    fig_b = horizontal_bars_per_type(
        actuals=[rtt_share_first, rtt_share_fu_v, rtt_share_surg_v],
        refs=[bl_rtt_share_first, bl_rtt_share_fu, bl_rtt_share_surg],
        labels=ACTIVITY_LABELS,
        colours=ACTIVITY_BAR_COLOURS,
        ref_label=base_label,
        title="% used for RTT patients",
        fmt=lambda v: f"{v:.0f}%",
    )
    st.plotly_chart(fig_b, use_container_width=True)

with col3:
    fig_c = horizontal_bars_per_type(
        actuals=[pct_18w_f, pct_18w_fu, pct_18w_s],
        refs=[bl_pct_18w_f, bl_pct_18w_fu, bl_pct_18w_s],
        labels=ACTIVITY_LABELS,
        colours=ACTIVITY_BAR_COLOURS,
        ref_label=base_label,
        title="% of RTT used for 18+ week waiters",
        fmt=lambda v: f"{v:.0f}%",
    )
    st.plotly_chart(fig_c, use_container_width=True)


# ── PRODUCTIVITY & STOPS BY SOURCE — also use activity colours ──
sr_f = float(current["stop_rate_first"])
sr_fu = float(current["stop_rate_fu"])
sr_s = float(current["stop_rate_surg"])
bl_sr_f = float(baseline["bl_stop_rate_first"]) if "bl_stop_rate_first" in baseline.index else float(current["bl_stop_rate_first"])
bl_sr_fu = float(baseline["bl_stop_rate_fu"]) if "bl_stop_rate_fu" in baseline.index else float(current["bl_stop_rate_fu"])
bl_sr_s = float(baseline["bl_stop_rate_surg"]) if "bl_stop_rate_surg" in baseline.index else float(current["bl_stop_rate_surg"])

col_prod, col_src = st.columns(2)

with col_prod:
    labels_p = ["Per first appt", "Per follow-up", "Per surgery"]
    fig_prod = go.Figure()
    fig_prod.add_trace(go.Bar(
        x=labels_p, y=[bl_sr_f, bl_sr_fu, bl_sr_s],
        name=base_label, marker=dict(color=DATA["plan"]),
        text=[f"{v:.2f}" for v in [bl_sr_f, bl_sr_fu, bl_sr_s]],
        textposition="inside", insidetextanchor="end",
        textfont=dict(size=11, color=UI["text_mid"]),
        offsetgroup=0, width=0.36,
    ))
    fig_prod.add_trace(go.Bar(
        x=labels_p, y=[sr_f, sr_fu, sr_s],
        name="Actual",
        marker=dict(color=ACTIVITY_BAR_COLOURS),
        text=[f"{v:.2f}" for v in [sr_f, sr_fu, sr_s]],
        textposition="outside",
        textfont=dict(size=11, color=UI["text"]),
        offsetgroup=1, width=0.36, cliponaxis=False,
    ))
    fig_prod.update_layout(
        title=dict(text="Clock-stopping productivity",
                   font=dict(size=14, color=UI["text_mid"]), x=0, y=0.95),
        height=320, margin=dict(l=20, r=20, t=55, b=50),
        paper_bgcolor=UI["bg"], plot_bgcolor=UI["bg"],
        font=dict(size=11, color=UI["label"]),
        barmode="group", showlegend=True,
        legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=11)),
        xaxis=dict(showgrid=False, zeroline=False, tickfont=dict(size=11)),
        yaxis=dict(showgrid=True, gridcolor=UI["border_lt"], zeroline=False, title="Stops per RTT activity"),
    )
    st.plotly_chart(fig_prod, use_container_width=True)

with col_src:
    sources = ["First appts", "Follow-ups", "Surgeries", "Non-activity"]
    actuals_src = [sf, sfu, ss, non_act]
    bases_src = [bl_sf, bl_sfu, bl_ss, bl_non_act]
    source_colours = [ACTIVITY_COLOURS["first"], ACTIVITY_COLOURS["fu"],
                      ACTIVITY_COLOURS["surgery"], ACTIVITY_COLOURS["non_act"]]
    fig_src = go.Figure()
    fig_src.add_trace(go.Bar(
        x=sources, y=bases_src, name=base_label,
        marker=dict(color=DATA["plan"]),
        text=[f"{v:,}" for v in bases_src],
        textposition="inside", insidetextanchor="end",
        textfont=dict(size=11, color=UI["text_mid"]),
        offsetgroup=0, width=0.36,
    ))
    fig_src.add_trace(go.Bar(
        x=sources, y=actuals_src, name="Actual",
        marker=dict(color=source_colours),
        text=[f"{v:,}" for v in actuals_src],
        textposition="outside",
        textfont=dict(size=11, color=UI["text"]),
        offsetgroup=1, width=0.36, cliponaxis=False,
    ))
    fig_src.update_layout(
        title=dict(text="Clock stops by source",
                   font=dict(size=14, color=UI["text_mid"]), x=0, y=0.95),
        height=320, margin=dict(l=20, r=20, t=55, b=50),
        paper_bgcolor=UI["bg"], plot_bgcolor=UI["bg"],
        font=dict(size=11, color=UI["label"]),
        barmode="group", showlegend=True,
        legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=11)),
        xaxis=dict(showgrid=False, zeroline=False, tickfont=dict(size=11)),
        yaxis=dict(showgrid=True, gridcolor=UI["border_lt"], zeroline=False, title="Stops"),
    )
    st.plotly_chart(fig_src, use_container_width=True)


# ─────────────────────────────────────────────
# CASH-UP — built as inline-styled HTML tables (not pandas Styler)
# Styler can have its <style> block stripped by Streamlit; inline styles always render.
# ─────────────────────────────────────────────
st.markdown('<div class="section-h">Monthly Comparison Metrics</div>', unsafe_allow_html=True)

bl_f = int(baseline["firsts"]); bl_fu = int(baseline["follow_ups"]); bl_s = int(baseline["surgeries"])
bl_starts = int(baseline["rtt_starts"])
bl_total_stops_v = int(baseline["total_stops"]) if "total_stops" in baseline.index else 0
bl_act_stops = int(baseline["act_stops"]) if "act_stops" in baseline.index else 0
bl_wl = int(baseline["waiting_list"]) if "waiting_list" in baseline.index else actual_wl
bl_pct_u18 = float(baseline["pct_under_18"]) * 100 if "pct_under_18" in baseline.index else pct_u18
act_stops = int(current["act_stops"])
exp_act_stops = int(current["exp_act_stops"])


def delta_colour(val, sign, priority):
    """Return (text_colour, bg_colour) for a delta string."""
    if val in ("—", "", None, "at baseline prod") or priority is None or sign == 0:
        return UI["text_mid"], None
    is_up = val.startswith("▲")
    is_down = val.startswith("▼")
    if not (is_up or is_down):
        return UI["text_mid"], None
    good_dir = is_up if sign == 1 else is_down
    if priority == "high":
        return (SIGNAL["good"], SIGNAL["good_bg"]) if good_dir else (SIGNAL["bad"], SIGNAL["bad_bg"])
    if priority == "med":
        return (SIGNAL["good"], None) if good_dir else (SIGNAL["bad"], None)
    return UI["text_mid"], None


def cell(content, *, align="right", colour=None, bg=None, weight=None,
         font_family="mono", border_bottom=True, padding="9px 14px"):
    """Render a single <td> with inline styles."""
    style_parts = [
        f"font-size:13px",
        f"padding:{padding}",
        f"text-align:{align}",
        "font-variant-numeric:tabular-nums" if font_family == "mono" else "",
        f"color:{colour or UI['text']}",
        f"background-color:{bg}" if bg else f"background-color:{UI['bg']}",
        f"font-weight:{weight}" if weight else "",
        f"border-bottom:1px solid {UI['border_lt']}" if border_bottom else "",
    ]
    style = ";".join(p for p in style_parts if p)
    return f'<td style="{style}">{content}</td>'


def header_row(cols):
    """Build header row with inline styles."""
    cells = []
    for i, c in enumerate(cols):
        align = "left" if i == 0 else "right"
        style = (
            f"background-color:{UI['card']};"
            f"color:{UI['label']};"
            f"font-size:10px;"
            f"letter-spacing:0.06em;"
            f"text-transform:uppercase;"
            f"font-weight:600;"
            f"padding:10px 14px;"
            f"text-align:{align};"
            f"border-bottom:1px solid {UI['border']};"
        )
        cells.append(f'<th style="{style}">{c}</th>')
    return "<tr>" + "".join(cells) + "</tr>"


def make_table(title, rows, base_label, centred_title=False, plan_col_label="vs Plan"):
    """
    rows: list of (label, actual, vs_plan, vs_base, plan_sign, base_sign, priority,
                   actual_override_colour, actual_override_bg, actual_override_weight)
    plan_col_label: column header for the middle delta column (default "vs Plan").
    """
    show_plan_col = any(r[2] not in (None, "—", "") for r in rows)
    headers = ["Metric", "Actual"]
    if show_plan_col:
        headers.append(plan_col_label)
    headers.append(f"vs {base_label}")

    body_rows_html = []
    for r in rows:
        label = r[0]
        actual = r[1]
        vs_plan = r[2]
        vs_base = r[3]
        plan_sign = r[4]
        base_sign = r[5]
        priority = r[6]
        actual_override_col = r[7] if len(r) > 7 else None
        actual_override_bg = r[8] if len(r) > 8 else None
        actual_override_weight = r[9] if len(r) > 9 else None

        cells_html = []
        # Metric cell
        cells_html.append(cell(label, align="left", colour=UI["text_mid"],
                                bg=UI["bg"], font_family="sans"))
        # Actual cell
        cells_html.append(cell(
            actual,
            colour=actual_override_col or UI["text"],
            bg=actual_override_bg,
            weight=actual_override_weight or "500",
        ))
        # vs Plan
        if show_plan_col:
            col, bg = delta_colour(vs_plan, plan_sign, priority)
            cells_html.append(cell(vs_plan, colour=col, bg=bg,
                                    weight="500" if priority == "high" else None))
        # vs Base
        col, bg = delta_colour(vs_base, base_sign, priority)
        cells_html.append(cell(vs_base, colour=col, bg=bg,
                                weight="500" if priority == "high" else None))
        body_rows_html.append("<tr>" + "".join(cells_html) + "</tr>")

    table_style = (
        f"border-collapse:collapse;"
        f"border:1px solid {UI['border']};"
        f"border-radius:6px;"
        f"overflow:hidden;"
        f"width:100%;"
    )
    title_align = "center" if centred_title else "left"
    title_html = (
        f'<div style="font-size:11px;font-weight:600;letter-spacing:0.08em;'
        f'text-transform:uppercase;color:{UI["text_mid"]};margin:0 0 8px 0;'
        f'text-align:{title_align}">{title}</div>'
    )
    table_html = (
        f'<table style="{table_style}">'
        f"<thead>{header_row(headers)}</thead>"
        f"<tbody>{''.join(body_rows_html)}</tbody>"
        "</table>"
    )
    return title_html + table_html


# Rows for each section
demand_rows = [
    ("Referrals", f"{refs:,}", "—", fmt_pct_diff(refs, bl_refs), 0, -1, "med"),
    ("RTT clock starts", f"{starts:,}", fmt_pct_diff(starts, plan_starts), fmt_pct_diff(starts, bl_starts), -1, -1, "high"),
    ("Conversion to RTT", f"{starts/refs*100:.1f}%", "—",
     fmt_pp_diff(starts/refs*100, bl_starts/bl_refs*100 if bl_refs else 0), 0, 0, None),
]

activity_rows = [
    ("First appointments", f"{firsts:,}", fmt_pct_diff(firsts, plan_f), fmt_pct_diff(firsts, bl_f), 1, 1, "high"),
    ("Follow-up appointments", f"{fus:,}", fmt_pct_diff(fus, plan_fu_v), fmt_pct_diff(fus, bl_fu), 1, 1, "high"),
    ("Surgeries", f"{surg:,}", fmt_pct_diff(surg, plan_s), fmt_pct_diff(surg, bl_s), 1, 1, "high"),
    ("Total activity", f"{total_activity:,}", fmt_pct_diff(total_activity, plan_activity),
     fmt_pct_diff(total_activity, bl_f + bl_fu + bl_s), 1, 1, "high"),
]

stops_rows = [
    ("Expected activity stops", f"{exp_act_stops:,}", "—", "from baseline productivity", 0, 0, None),
    ("Actual activity stops", f"{act_stops:,}",
     fmt_pct_diff(act_stops, exp_act_stops),
     fmt_pct_diff(act_stops, bl_act_stops), 1, 1, "high"),
    ("Non-activity stops", f"{non_act:,}", "—", fmt_pct_diff(non_act, bl_non_act), 0, 1, "med"),
    ("Total clock stops", f"{total_stops:,}", fmt_pct_diff(total_stops, plan_stops),
     fmt_pct_diff(total_stops, bl_total_stops_v), 1, 1, "high"),
]

# Waiting list — net list change row gets overridden colour
if actual_change > 0:
    list_change_col, list_change_bg = SIGNAL["bad"], SIGNAL["bad_bg"]
elif actual_change < 0:
    list_change_col, list_change_bg = SIGNAL["good"], SIGNAL["good_bg"]
else:
    list_change_col, list_change_bg = UI["text_mid"], None

# Unaccounted change colour: amber if material in either direction
unacc_col = SIGNAL["warn"] if abs(unaccounted_change) >= 20 else UI["text_mid"]
unacc_bg = SIGNAL["warn_bg"] if abs(unaccounted_change) >= 20 else None

bl_accounted_change = int(baseline["accounted_list_change"]) if "accounted_list_change" in baseline.index else 0
bl_unaccounted_change = int(baseline["unaccounted_change"]) if "unaccounted_change" in baseline.index and not pd.isna(baseline["unaccounted_change"]) else 0
bl_actual_change = int(baseline["actual_list_change"]) if "actual_list_change" in baseline.index and not pd.isna(baseline["actual_list_change"]) else bl_accounted_change

wait_rows = [
    ("Accounted change (starts − stops)", f"{accounted_change:+,}", "—",
     fmt_abs_diff(accounted_change, bl_accounted_change), 0, -1, "med",
     None, None, None),
    ("Unaccounted change", f"{unaccounted_change:+,}", "—",
     fmt_abs_diff(unaccounted_change, bl_unaccounted_change), 0, 0, "med",
     unacc_col, unacc_bg, "600"),
    ("Net list change", f"{actual_change:+,}", "—",
     fmt_abs_diff(actual_change, bl_actual_change), 0, -1, "high",
     list_change_col, list_change_bg, "600"),
    ("Waiting list size", f"{actual_wl:,}", fmt_pct_diff(actual_wl, plan_wl),
     fmt_pct_diff(actual_wl, bl_wl), -1, -1, "high",
     None, None, None),
    ("% under 18 weeks", f"{pct_u18:.1f}%", fmt_pp_diff(pct_u18, plan_pct_u18),
     fmt_pp_diff(pct_u18, bl_pct_u18), 1, 1, "high",
     None, None, None),
]

# Pad demand/activity/stops rows to same tuple length
def pad_rows(rows, n=10):
    return [r + (None,) * (n - len(r)) for r in rows]

# Row 1: Demand | Activity
r1_c1, r1_c2 = st.columns([1, 1])
with r1_c1:
    st.markdown(
        f'<div class="small-table">{make_table("Demand", pad_rows(demand_rows), base_label)}</div>',
        unsafe_allow_html=True
    )
with r1_c2:
    st.markdown(
        f'<div class="small-table">{make_table("Activity delivered", pad_rows(activity_rows), base_label)}</div>',
        unsafe_allow_html=True
    )

# Row 2: Clock stops | Waiting list
r2_c1, r2_c2 = st.columns([1, 1])
with r2_c1:
    st.markdown(
        f'<div class="small-table">{make_table("Clock stops generated", pad_rows(stops_rows), base_label, plan_col_label="vs Plan / Expected")}</div>',
        unsafe_allow_html=True
    )
with r2_c2:
    st.markdown(
        f'<div class="small-table">{make_table("Waiting list", pad_rows(wait_rows), base_label)}</div>',
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────────
# DIAGNOSTIC
# ─────────────────────────────────────────────
def compute_diagnostic(row, bl_row):
    drivers = {}
    refs_excess = row["referrals"] - bl_row["referrals"]
    conv_rate = bl_row["rtt_starts"] / bl_row["referrals"] if bl_row["referrals"] else 0
    drivers["Higher referrals than baseline"] = -refs_excess * conv_rate

    actual_conv = row["rtt_starts"] / row["referrals"] if row["referrals"] else 0
    conv_drift = (actual_conv - conv_rate) * row["referrals"]
    drivers["Higher conversion to RTT"] = -conv_drift

    rtt_share_f = bl_row["rtt_firsts"] / bl_row["firsts"] if bl_row["firsts"] else 0
    rtt_share_fu = bl_row["rtt_fu"] / bl_row["follow_ups"] if bl_row["follow_ups"] else 0
    rtt_share_s = bl_row["rtt_surg"] / bl_row["surgeries"] if bl_row["surgeries"] else 0

    drivers["First appt shortfall vs plan"] = (row["firsts"] - row["plan_firsts"]) * rtt_share_f * bl_row["bl_stop_rate_first"]
    drivers["Follow-up shortfall vs plan"] = (row["follow_ups"] - row["plan_fu"]) * rtt_share_fu * bl_row["bl_stop_rate_fu"]
    drivers["Surgery shortfall vs plan"] = (row["surgeries"] - row["plan_surg"]) * rtt_share_s * bl_row["bl_stop_rate_surg"]

    drivers["Productivity drop — firsts"] = (row["stop_rate_first"] - bl_row["bl_stop_rate_first"]) * row["rtt_firsts"]
    drivers["Productivity drop — follow-ups"] = (row["stop_rate_fu"] - bl_row["bl_stop_rate_fu"]) * row["rtt_fu"]
    drivers["Productivity drop — surgeries"] = (row["stop_rate_surg"] - bl_row["bl_stop_rate_surg"]) * row["rtt_surg"]

    drivers["Fewer non-activity stops"] = row["non_act_stops"] - bl_row["bl_non_act_stops"]

    issues = [(k, v) for k, v in drivers.items() if v < -3]
    boosts = [(k, v) for k, v in drivers.items() if v > 3]

    if not issues and not boosts:
        return ("On plan", 0, "ok")
    if issues:
        issues.sort(key=lambda x: x[1])
        worst_label, worst_val = issues[0]
        return (worst_label, int(worst_val), "bad" if worst_val < -20 else "warn")
    boosts.sort(key=lambda x: -x[1])
    best_label, best_val = boosts[0]
    return (f"Beating plan: {best_label.lower()}", int(best_val), "ok")


# ─────────────────────────────────────────────
# SPECIALTY BREAKDOWN — built as inline-styled HTML table
# ─────────────────────────────────────────────
if selected_specialty == "All Specialties":
    st.markdown('<div class="section-h">Specialty Breakdown</div>', unsafe_allow_html=True)

    spec_month_df = df_all[df_all["month"] == selected_month].copy()

    idx = MONTHS.index(selected_month)
    bl_target_month = MONTHS[max(0, idx - 1)]

    bl_month_df = df_all[df_all["month"] == bl_target_month].copy()
    if len(bl_month_df) == 0:
        bl_month_df = df_all[df_all["month"] == MONTHS[0]].copy()
    bl_indexed = bl_month_df.set_index("specialty")

    spec_rows = []
    for _, r in spec_month_df.iterrows():
        spec = r["specialty"]
        bl_r = bl_indexed.loc[spec]

        gap = int(r["waiting_list"] - r["plan_waiting_list"])

        diag_label, diag_val, diag_status = compute_diagnostic(r, bl_r)
        diag_display = diag_label

        spec_rows.append({
            "specialty": spec,
            "refs": int(r["referrals"]),
            "refs_ref": int(bl_r["referrals"]),
            "starts": int(r["rtt_starts"]),
            "starts_plan": int(r["plan_rtt_starts"]),
            "firsts": int(r["firsts"]),
            "firsts_plan": int(r["plan_firsts"]),
            "fu": int(r["follow_ups"]),
            "fu_plan": int(r["plan_fu"]),
            "surg": int(r["surgeries"]),
            "surg_plan": int(r["plan_surg"]),
            "stops": int(r["total_stops"]),
            "stops_plan": int(r["plan_total_stops"]),
            "list_change": int(r["actual_list_change"]) if not pd.isna(r["actual_list_change"]) else int(r["accounted_list_change"]),
            "wl_gap": gap,
            "pct18": float(r["pct_under_18"]) * 100,
            "pct18_plan": float(r["plan_pct_under_18"]) * 100,
            "diag_label": diag_display,
            "diag_status": diag_status,
        })

    # Sort by wait list vs plan, worst first
    spec_rows.sort(key=lambda x: -x["wl_gap"])

    # Build the HTML table
    headers = [
        "Specialty",
        f"Refs (vs {base_label.lower()})",
        "Starts (vs plan)",
        "Firsts (vs plan)",
        "FU (vs plan)",
        "Surg (vs plan)",
        "Stops (vs plan)",
        "List Δ",
        "Wait list vs plan",
        f"% &lt;18w (vs plan)",
        "Biggest issue",
    ]

    def vol_cell_colour(diff, invert=False):
        if abs(diff) < 5:
            return UI["text"], None
        is_pos = diff > 0
        if invert:
            return (SIGNAL["good"], None) if not is_pos else (SIGNAL["bad"], None)
        return (SIGNAL["good"], None) if is_pos else (SIGNAL["bad"], None)

    def list_change_colour(v):
        if v > 0:
            return SIGNAL["bad"], SIGNAL["bad_bg"], "600"
        if v < 0:
            return SIGNAL["good"], SIGNAL["good_bg"], "600"
        return UI["text_mid"], None, None

    def wl_gap_colour(v):
        if v > 50:
            return SIGNAL["bad"], SIGNAL["bad_bg"], "600"
        if v < -50:
            return SIGNAL["good"], SIGNAL["good_bg"], "600"
        return UI["text_mid"], None, None

    def pct18_colour(actual_pct, plan_pct):
        diff = actual_pct - plan_pct
        if diff >= 0.5:
            return SIGNAL["good"], "500"
        if diff <= -0.5:
            return SIGNAL["bad"], "500"
        return UI["text_mid"], None

    def diag_colour(status):
        return {
            "ok":   (SIGNAL["good"], SIGNAL["good_bg"]),
            "warn": (SIGNAL["warn"], SIGNAL["warn_bg"]),
            "bad":  (SIGNAL["bad"],  SIGNAL["bad_bg"]),
        }.get(status, (UI["text_mid"], None))

    body_html = []
    for r in spec_rows:
        cells = []
        cells.append(cell(r["specialty"], align="left", colour=UI["text"], weight="500", font_family="sans"))

        # Refs (vs prior period)
        col, bg = vol_cell_colour(r["refs"] - r["refs_ref"], invert=True)
        cells.append(cell(f"{r['refs']:,} ({r['refs_ref']:,})", colour=col, bg=bg))

        # Starts (vs plan)
        col, bg = vol_cell_colour(r["starts"] - r["starts_plan"], invert=True)
        cells.append(cell(f"{r['starts']:,} ({r['starts_plan']:,})", colour=col, bg=bg))

        # Firsts (vs plan)
        col, bg = vol_cell_colour(r["firsts"] - r["firsts_plan"], invert=False)
        cells.append(cell(f"{r['firsts']:,} ({r['firsts_plan']:,})", colour=col, bg=bg))

        # FU (vs plan)
        col, bg = vol_cell_colour(r["fu"] - r["fu_plan"], invert=False)
        cells.append(cell(f"{r['fu']:,} ({r['fu_plan']:,})", colour=col, bg=bg))

        # Surg (vs plan)
        col, bg = vol_cell_colour(r["surg"] - r["surg_plan"], invert=False)
        cells.append(cell(f"{r['surg']:,} ({r['surg_plan']:,})", colour=col, bg=bg))

        # Stops (vs plan)
        col, bg = vol_cell_colour(r["stops"] - r["stops_plan"], invert=False)
        cells.append(cell(f"{r['stops']:,} ({r['stops_plan']:,})", colour=col, bg=bg))

        # List Δ
        col, bg, weight = list_change_colour(r["list_change"])
        cells.append(cell(f"{r['list_change']:+,}", colour=col, bg=bg, weight=weight))

        # Wait list vs plan
        col, bg, weight = wl_gap_colour(r["wl_gap"])
        cells.append(cell(f"{r['wl_gap']:+,}", colour=col, bg=bg, weight=weight))

        # % <18w (vs plan)
        col, weight = pct18_colour(r["pct18"], r["pct18_plan"])
        cells.append(cell(f"{r['pct18']:.1f}% ({r['pct18_plan']:.1f}%)", colour=col, weight=weight))

        # Biggest issue
        col, bg = diag_colour(r["diag_status"])
        cells.append(cell(r["diag_label"], align="left", colour=col, bg=bg, weight="500", font_family="sans"))

        body_html.append("<tr>" + "".join(cells) + "</tr>")

    spec_table = (
        f'<table style="border-collapse:collapse;border:1px solid {UI["border"]};'
        f'border-radius:8px;overflow:hidden;width:100%">'
        f"<thead>{header_row(headers)}</thead>"
        f"<tbody>{''.join(body_html)}</tbody>"
        "</table>"
    )
    st.markdown(spec_table, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# WHAT-IF SCENARIO MODELLING (single specialty only)
# ─────────────────────────────────────────────
if selected_specialty != "All Specialties":
    st.markdown('<div class="section-h">What-If Scenario</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div style="font-size:13px; color:{UI["text_mid"]}; margin-bottom:16px; max-width:800px">'
        'Adjust the levers below to model how changes to demand, capacity, targeting, or '
        'productivity would have affected this month\'s outcomes. Compare the actual result '
        'with the modelled scenario on the right.'
        '</div>',
        unsafe_allow_html=True
    )

    # Sliders in a 2-row × 4-column grid (last cell empty in row 2)
    sl_row1 = st.columns(4)
    sl_row2 = st.columns(4)

    with sl_row1[0]:
        wf_refs = st.slider("Referrals %", -50, 50, 0, 1, key="wf_refs",
                            help="% change in referrals received (which feeds clock starts via the baseline conversion rate)")
    with sl_row1[1]:
        wf_firsts = st.slider("First appts %", -50, 50, 0, 1, key="wf_firsts",
                              help="% change in first appointment volume")
    with sl_row1[2]:
        wf_fus = st.slider("Follow-ups %", -50, 50, 0, 1, key="wf_fus",
                           help="% change in follow-up appointment volume")
    with sl_row1[3]:
        wf_surgs = st.slider("Surgeries %", -50, 50, 0, 1, key="wf_surgs",
                             help="% change in surgical activity volume")
    with sl_row2[0]:
        wf_18w_pp = st.slider("18+ week targeting (pp)", -30, 30, 0, 1, key="wf_18w",
                              help="Percentage-point change in the share of RTT activity given to 18+ week waiters. Affects how stops are distributed between long and short waiters.")
    with sl_row2[1]:
        wf_prod = st.slider("Productivity %", -30, 30, 0, 1, key="wf_prod",
                            help="% change in stops generated per unit of RTT activity (applies equally to firsts, follow-ups, and surgeries)")
    with sl_row2[2]:
        wf_non_act = st.slider("Non-activity stops %", -50, 50, 0, 1, key="wf_non_act",
                               help="% change in non-activity stops (e.g. admin closures, patient declines)")
    with sl_row2[3]:
        st.markdown("")  # spacer

    # ── Compute scenario ──
    # Base values (re-pulled to avoid coupling with banner-scope variables)
    base_refs = int(current["referrals"])
    base_starts = int(current["rtt_starts"])
    base_conv_rate = base_starts / base_refs if base_refs else 0
    base_firsts = int(current["firsts"])
    base_fus = int(current["follow_ups"])
    base_surgs = int(current["surgeries"])
    base_rtt_firsts = int(current["rtt_firsts"])
    base_rtt_fus = int(current["rtt_fu"])
    base_rtt_surgs = int(current["rtt_surg"])
    base_rtt_share_first = base_rtt_firsts / base_firsts if base_firsts else 0
    base_rtt_share_fu = base_rtt_fus / base_fus if base_fus else 0
    base_rtt_share_surg = base_rtt_surgs / base_surgs if base_surgs else 0
    base_sr_f = float(current["stop_rate_first"])
    base_sr_fu = float(current["stop_rate_fu"])
    base_sr_s = float(current["stop_rate_surg"])
    base_stops_f = int(current["stops_from_firsts"])
    base_stops_fu = int(current["stops_from_fu"])
    base_stops_s = int(current["stops_from_surg"])
    base_non_act = int(current["non_act_stops"])
    base_total_stops = int(current["total_stops"])
    base_act_change = int(current["actual_list_change"]) if not pd.isna(current["actual_list_change"]) else (base_starts - base_total_stops)
    base_wl = int(current["waiting_list"])
    base_pct_u18 = float(current["pct_under_18"])
    base_pct_18w_avg = (
        float(current["pct_18w_firsts"]) * base_stops_f +
        float(current["pct_18w_fu"]) * base_stops_fu +
        float(current["pct_18w_surg"]) * base_stops_s
    ) / max(base_stops_f + base_stops_fu + base_stops_s, 1)

    # Prior month waiting list (start-of-month)
    prev_wl = base_wl - base_act_change if not pd.isna(current["actual_list_change"]) else base_wl

    # Actual breakdown of stops by waiter age (using current month's split)
    base_stops_over18 = (
        base_stops_f * float(current["pct_18w_firsts"]) +
        base_stops_fu * float(current["pct_18w_fu"]) +
        base_stops_s * float(current["pct_18w_surg"])
    )
    base_stops_under18 = (base_stops_f + base_stops_fu + base_stops_s) - base_stops_over18

    # ── Scenario values ──
    # Short-circuit when no levers are touched: scenario must equal actual exactly.
    all_zero = (wf_refs == 0 and wf_firsts == 0 and wf_fus == 0 and wf_surgs == 0
                and wf_18w_pp == 0 and wf_prod == 0 and wf_non_act == 0)

    if all_zero:
        sc_refs = base_refs
        sc_starts = base_starts
        sc_firsts = base_firsts
        sc_fus = base_fus
        sc_surgs = base_surgs
        sc_rtt_firsts = base_rtt_firsts
        sc_rtt_fus = base_rtt_fus
        sc_rtt_surgs = base_rtt_surgs
        sc_sr_f = base_sr_f
        sc_sr_fu = base_sr_fu
        sc_sr_s = base_sr_s
        sc_stops_f = base_stops_f
        sc_stops_fu = base_stops_fu
        sc_stops_s = base_stops_s
        sc_act_stops = base_stops_f + base_stops_fu + base_stops_s
        sc_non_act = base_non_act
        sc_total_stops = base_total_stops
        sc_pct_18w_avg = base_pct_18w_avg
    else:
        sc_refs = int(round(base_refs * (1 + wf_refs / 100)))
        sc_starts = int(round(sc_refs * base_conv_rate))  # conversion rate held constant
        sc_firsts = int(round(base_firsts * (1 + wf_firsts / 100)))
        sc_fus = int(round(base_fus * (1 + wf_fus / 100)))
        sc_surgs = int(round(base_surgs * (1 + wf_surgs / 100)))
        sc_rtt_firsts = int(round(sc_firsts * base_rtt_share_first))
        sc_rtt_fus = int(round(sc_fus * base_rtt_share_fu))
        sc_rtt_surgs = int(round(sc_surgs * base_rtt_share_surg))
        prod_mul = 1 + wf_prod / 100
        sc_sr_f = base_sr_f * prod_mul
        sc_sr_fu = base_sr_fu * prod_mul
        sc_sr_s = base_sr_s * prod_mul
        sc_stops_f = int(round(sc_rtt_firsts * sc_sr_f))
        sc_stops_fu = int(round(sc_rtt_fus * sc_sr_fu))
        sc_stops_s = int(round(sc_rtt_surgs * sc_sr_s))
        sc_act_stops = sc_stops_f + sc_stops_fu + sc_stops_s
        sc_non_act = int(round(base_non_act * (1 + wf_non_act / 100)))
        sc_total_stops = sc_act_stops + sc_non_act

        # Apply 18+ targeting shift — clamp share to [0, 1]
        sc_pct_18w_shift = wf_18w_pp / 100  # pp → fraction
        sc_pct_18w_avg = max(0.0, min(1.0, base_pct_18w_avg + sc_pct_18w_shift))

    sc_stops_over18 = int(round(sc_act_stops * sc_pct_18w_avg))
    sc_stops_under18 = sc_act_stops - sc_stops_over18
    # Add non-activity stops proportionally to actual list split
    sc_non_act_over18 = int(round(sc_non_act * (1 - base_pct_u18)))
    sc_non_act_under18 = sc_non_act - sc_non_act_over18
    sc_total_stops_over18 = sc_stops_over18 + sc_non_act_over18
    sc_total_stops_under18 = sc_stops_under18 + sc_non_act_under18

    # Carry unaccounted change into the scenario — it's data-quality drift,
    # not something the scenario levers should affect. This ensures the
    # zero-slider scenario reproduces actual exactly.
    sc_act_change = sc_starts - sc_total_stops + unaccounted_change
    sc_wl = prev_wl + sc_act_change

    # ── Display: side-by-side comparison ──
    # Compute the actual breakdown using the SAME formulas as the scenario,
    # so zero-slider scenario == actual by construction (no rounding drift).
    base_act_stops_total = base_stops_f + base_stops_fu + base_stops_s
    base_stops_over18_int = int(round(base_act_stops_total * base_pct_18w_avg))
    base_stops_under18_int = base_act_stops_total - base_stops_over18_int
    base_non_act_over18_int = int(round(base_non_act * (1 - base_pct_u18)))
    base_non_act_under18_int = base_non_act - base_non_act_over18_int
    actual_total_stops_over18_int = base_stops_over18_int + base_non_act_over18_int
    actual_total_stops_under18_int = base_stops_under18_int + base_non_act_under18_int

    # % under 18 weeks under scenario
    start_under18 = prev_wl * base_pct_u18
    start_over18 = prev_wl * (1 - base_pct_u18)

    # Estimate breach-overs (pathways aging from under-18 to over-18 during the month)
    # by solving for the rate that produced this month's actual change in % under 18 weeks
    actual_end_under18 = base_wl * base_pct_u18
    breach_overs_estimate = start_under18 + base_starts - actual_total_stops_under18_int - actual_end_under18
    breach_overs_estimate = max(0, breach_overs_estimate)
    # As a rate per under-18 pathway (held constant in the scenario)
    breach_rate = breach_overs_estimate / max(start_under18, 1)

    sc_breach_overs = breach_rate * start_under18
    sc_end_under18 = start_under18 + sc_starts - sc_total_stops_under18 - sc_breach_overs
    sc_end_over18 = start_over18 + sc_breach_overs - sc_total_stops_over18
    sc_end_under18 = max(0, sc_end_under18)
    sc_end_over18 = max(0, sc_end_over18)
    if all_zero:
        # Short-circuit to actual: the breach-rate solve introduces minor
        # rounding drift even when no levers are touched.
        sc_pct_u18_new = base_pct_u18
    else:
        sc_pct_u18_new = sc_end_under18 / max(sc_end_under18 + sc_end_over18, 1)

    def outcome_row(label, actual, scenario, fmt=lambda v: f"{v:,.0f}", reverse_signal=False):
        """One row of the outcome comparison: label | actual | scenario | delta"""
        diff = scenario - actual
        if abs(diff) < 0.5:
            delta_str = "—"
            delta_col = UI["text_mid"]
        else:
            sign = "▲" if diff > 0 else "▼"
            # Direction interpretation
            if reverse_signal:
                good = diff < 0
            else:
                good = diff > 0
            delta_col = SIGNAL["good"] if good else SIGNAL["bad"]
            delta_str = f"{sign} {fmt(abs(diff))}"

        return (
            f"<tr>"
            f'<td style="font-size:13px;padding:10px 16px;color:{UI["text_mid"]};border-bottom:1px solid {UI["border_lt"]};background-color:{UI["bg"]}">{label}</td>'
            f'<td style="font-size:13px;padding:10px 16px;text-align:right;color:{UI["text"]};font-variant-numeric:tabular-nums;border-bottom:1px solid {UI["border_lt"]};background-color:{UI["bg"]}">{fmt(actual)}</td>'
            f'<td style="font-size:13px;padding:10px 16px;text-align:right;color:{UI["text"]};font-weight:500;font-variant-numeric:tabular-nums;border-bottom:1px solid {UI["border_lt"]};background-color:{UI["bg"]}">{fmt(scenario)}</td>'
            f'<td style="font-size:13px;padding:10px 16px;text-align:right;color:{delta_col};font-weight:500;font-variant-numeric:tabular-nums;border-bottom:1px solid {UI["border_lt"]};background-color:{UI["bg"]}">{delta_str}</td>'
            f"</tr>"
        )

    int_fmt = lambda v: f"{int(round(v)):,}"
    pct_fmt = lambda v: f"{v*100:.1f}%"
    signed_fmt = lambda v: f"{int(round(v)):+,}"

    rows_html = []
    rows_html.append(outcome_row("RTT clock starts", base_starts, sc_starts, int_fmt, reverse_signal=True))
    rows_html.append(outcome_row("Stops on <18 week waiters", actual_total_stops_under18_int, sc_total_stops_under18, int_fmt))
    rows_html.append(outcome_row("Stops on 18+ week waiters", actual_total_stops_over18_int, sc_total_stops_over18, int_fmt))
    rows_html.append(outcome_row("Total clock stops", base_total_stops, sc_total_stops, int_fmt))
    # Use signed format for list change so signs are visible
    rows_html.append(outcome_row("PTL change", base_act_change, sc_act_change, signed_fmt, reverse_signal=True))
    rows_html.append(outcome_row("End-of-month PTL", base_wl, sc_wl, int_fmt, reverse_signal=True))
    rows_html.append(outcome_row("% under 18 weeks", base_pct_u18, sc_pct_u18_new, pct_fmt))

    header_cells = "".join([
        f'<th style="background-color:{UI["card"]};color:{UI["label"]};font-size:10px;letter-spacing:0.06em;text-transform:uppercase;font-weight:600;padding:10px 16px;text-align:left;border-bottom:1px solid {UI["border"]}">Outcome</th>',
        f'<th style="background-color:{UI["card"]};color:{UI["label"]};font-size:10px;letter-spacing:0.06em;text-transform:uppercase;font-weight:600;padding:10px 16px;text-align:right;border-bottom:1px solid {UI["border"]}">Actual</th>',
        f'<th style="background-color:{UI["card"]};color:{UI["label"]};font-size:10px;letter-spacing:0.06em;text-transform:uppercase;font-weight:600;padding:10px 16px;text-align:right;border-bottom:1px solid {UI["border"]}">Scenario</th>',
        f'<th style="background-color:{UI["card"]};color:{UI["label"]};font-size:10px;letter-spacing:0.06em;text-transform:uppercase;font-weight:600;padding:10px 16px;text-align:right;border-bottom:1px solid {UI["border"]}">Change</th>',
    ])

    table_html = (
        f'<table style="border-collapse:collapse;border:1px solid {UI["border"]};'
        f'border-radius:8px;overflow:hidden;width:100%;margin-top:18px">'
        f'<thead><tr>{header_cells}</tr></thead>'
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)

    # Caveat note about modelling
    st.markdown(
        f'<div style="font-size:11px;color:{UI["label"]};margin-top:14px;font-style:italic;max-width:780px;line-height:1.5">'
        '<strong>Modelling notes:</strong> RTT clock starts scale with referrals at the current month\'s conversion rate (held constant). '
        'Stops are split between under-18 and 18+ week waiters using the current month\'s actual targeting. '
        'The % under 18 weeks calculation uses an estimated breach-over rate solved from the current month\'s actuals, '
        'so it captures the directional effect of the scenario but is not a precise PTL ageing model.'
        '</div>',
        unsafe_allow_html=True
    )
