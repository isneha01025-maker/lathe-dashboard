"""
Lathe Machine Condition Monitoring Dashboard
Run:  python -m streamlit run lathe_app.py
Keep the lathe CSV (lathe_sensor_dataset*.csv) in the same folder as this file.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Lathe Condition Monitoring", page_icon="🛠️", layout="wide")

REQUIRED_COLUMNS = [
    "sample_id", "timestamp_s", "spindle_temp_C", "coolant_temp_C", "ambient_temp_C",
    "vibration_x_g", "vibration_y_g", "vibration_z_g", "spindle_speed_rpm",
]
GREEN, ORANGE, RED, BLUE = "#2ca02c", "#ff9f1c", "#d62728", "#1f77b4"

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.5rem;}
      div[data-testid="stMetric"] {
          background: rgba(128,128,128,0.08); border-radius: 10px; padding: 10px 14px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ data
@st.cache_data
def load(src) -> pd.DataFrame:
    df = pd.read_csv(src)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    df = df[REQUIRED_COLUMNS].copy()
    for c in REQUIRED_COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().sort_values("timestamp_s").reset_index(drop=True)
    # Resultant acceleration magnitude. This is NOT calibrated vibration RMS.
    df["vibration_magnitude_g"] = np.sqrt(
        df.vibration_x_g**2 + df.vibration_y_g**2 + df.vibration_z_g**2
    )
    df["time_h"] = df.timestamp_s / 3600
    return df


st.sidebar.title("🛠️ Lathe Monitor")
uploaded = st.sidebar.file_uploader("Upload lathe CSV (optional)", type="csv")
local_files = sorted(Path(__file__).parent.glob("lathe_sensor_dataset*.csv"))
try:
    if uploaded is not None:
        df = load(uploaded)
    elif local_files:
        df = load(local_files[0])
        st.sidebar.caption(f"Using: {local_files[0].name}")
    else:
        st.error("No lathe_sensor_dataset*.csv found next to this file. Add it or upload one.")
        st.stop()
except Exception as e:  # noqa: BLE001
    st.error(f"Could not read the CSV: {e}")
    st.stop()

if df.empty:
    st.error("No valid numeric records were found in the CSV.")
    st.stop()

# ------------------------------------------------------------------ sidebar settings
SENSORS = {
    "spindle_temp_C": ("Spindle temperature", "°C", 65.0, 70.0, 90.0),
    "coolant_temp_C": ("Coolant temperature", "°C", 32.0, 35.0, 50.0),
    "vibration_magnitude_g": ("Vibration magnitude", "g", 0.45, 0.80, 1.5),
}

st.sidebar.header("Health limits")
st.sidebar.caption("Defaults ≈ 95th / 99th percentile of your data. Use your machine manual limits if you have them.")
limits = {}
for col, (label, unit, w, c, _) in SENSORS.items():
    with st.sidebar.expander(label):
        warn = st.number_input(f"Warning > ({unit})", value=w, key=f"w_{col}", format="%.2f")
        crit = st.number_input(f"Critical > ({unit})", value=c, key=f"c_{col}", format="%.2f")
        limits[col] = (warn, crit)

st.sidebar.header("Analysis")
window = st.sidebar.slider("Recent window (samples)", 20, 500, 100, step=10)
warn_pct = st.sidebar.slider("Machine WARNING if abnormal % above", 1, 30, 10)
crit_pct = st.sidebar.slider("Machine CRITICAL if abnormal % above", 5, 60, 25)
z_thresh = st.sidebar.slider("Statistical anomaly sensitivity (z-score)", 2.0, 6.0, 3.5, 0.5)


# ------------------------------------------------------------------ scoring
def worst_status(row) -> int:
    s = 0
    for col, (warn, crit) in limits.items():
        if row[col] > crit:
            s = max(s, 2)
        elif row[col] > warn:
            s = max(s, 1)
    return s


def robust_z(series: pd.Series) -> pd.Series:
    med = series.median()
    mad = (series - med).abs().median() or 1e-9
    return 0.6745 * (series - med) / mad


df = df.copy()
df["status"] = df.apply(worst_status, axis=1)
df["status_label"] = df["status"].map({0: "OK", 1: "Warning", 2: "Critical"})
for c in SENSORS:
    df[f"z_{c}"] = robust_z(df[c])
df["stat_anomaly"] = (df[[f"z_{c}" for c in SENSORS]].abs() > z_thresh).any(axis=1)

# which sensor triggers most alerts
alerts_by_sensor = {
    SENSORS[c][0]: int((df[c] > limits[c][0]).sum()) for c in SENSORS
}
main_culprit = max(alerts_by_sensor, key=alerts_by_sensor.get)

recent = df.tail(window)
abnormal_pct = 100 * (recent.status > 0).mean()
critical_pct = 100 * (recent.status == 2).mean()
latest = df.iloc[-1]
health_score = max(0.0, 100 - abnormal_pct - critical_pct)

if latest.status == 2 or abnormal_pct >= crit_pct:
    overall, colour, icon = "CRITICAL", RED, "🔴"
    advice = "Stop and inspect the machine: check spindle bearings, tool/chuck balance and coolant flow."
elif latest.status == 1 or abnormal_pct >= warn_pct:
    overall, colour, icon = "WARNING", ORANGE, "🟠"
    advice = "Machine is usable but unusual readings are appearing. Schedule an inspection and keep monitoring."
else:
    overall, colour, icon = "HEALTHY", GREEN, "🟢"
    advice = "All sensors are within limits. No action needed."

# ------------------------------------------------------------------ header
st.title("Lathe Machine Condition Monitoring")
st.caption(
    f"{len(df):,} samples · {df.time_h.min():.2f} h – {df.time_h.max():.2f} h · "
    "vibration magnitude is the resultant acceleration (not calibrated RMS)"
)
st.markdown(
    f"""
    <div style="padding:18px 24px;border-radius:12px;background:{colour}22;
                border-left:8px solid {colour};margin-bottom:14px">
      <span style="font-size:1.9rem;font-weight:700;color:{colour}">{icon} Machine status: {overall}</span><br>
      <span>Last <b>{len(recent)}</b> samples: <b>{abnormal_pct:.1f}%</b> abnormal,
      <b>{critical_pct:.1f}%</b> critical. Latest sample: <b>{latest.status_label}</b>.</span><br>
      <span><b>Recommendation:</b> {advice}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_over, tab_trend, tab_anom, tab_data = st.tabs(
    ["📊 Overview", "📈 Sensor trends", "🚨 Anomalies", "🗂️ Data & export"]
)


# ------------------------------------------------------------------ helpers
def gauge(value, title, unit, warn, crit, max_val):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number={"suffix": f" {unit}", "valueformat": ".2f"},
        title={"text": title},
        gauge={
            "axis": {"range": [0, max_val]}, "bar": {"color": BLUE},
            "steps": [
                {"range": [0, warn], "color": "#c8e6c9"},
                {"range": [warn, crit], "color": "#ffe0b2"},
                {"range": [crit, max_val], "color": "#ffcdd2"},
            ],
            "threshold": {"line": {"color": "red", "width": 4}, "value": crit},
        },
    ))
    fig.update_layout(height=240, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def trend(data, col, smooth):
    label, unit, *_ = SENSORS[col]
    warn, crit = limits[col]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.time_h, y=data[col], mode="lines", name="raw",
                             line=dict(width=1, color="rgba(31,119,180,0.45)")))
    if smooth > 1:
        fig.add_trace(go.Scatter(x=data.time_h, y=data[col].rolling(smooth, min_periods=1).mean(),
                                 mode="lines", name=f"{smooth}-pt average", line=dict(width=2.5, color=BLUE)))
    bad = data[data[col] > warn]
    fig.add_trace(go.Scatter(x=bad.time_h, y=bad[col], mode="markers", name="over warning",
                             marker=dict(color=RED, size=6)))
    fig.add_hline(y=warn, line_dash="dash", line_color=ORANGE, annotation_text="warning")
    fig.add_hline(y=crit, line_dash="dash", line_color=RED, annotation_text="critical")
    fig.update_layout(title=label, xaxis_title="time (h)", yaxis_title=unit, height=320,
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
    return fig


# ------------------------------------------------------------------ overview
with tab_over:
    k = st.columns(5)
    k[0].metric("Health score", f"{health_score:.0f} / 100")
    k[1].metric("Spindle temp", f"{latest.spindle_temp_C:.1f} °C",
                f"{latest.spindle_temp_C - recent.spindle_temp_C.mean():+.1f} vs avg", delta_color="inverse")
    k[2].metric("Coolant temp", f"{latest.coolant_temp_C:.1f} °C",
                f"{latest.coolant_temp_C - recent.coolant_temp_C.mean():+.1f} vs avg", delta_color="inverse")
    k[3].metric("Vibration", f"{latest.vibration_magnitude_g:.3f} g",
                f"{latest.vibration_magnitude_g - recent.vibration_magnitude_g.mean():+.3f} vs avg",
                delta_color="inverse")
    k[4].metric("Spindle speed", f"{latest.spindle_speed_rpm:.0f} rpm")

    g = st.columns(3)
    for ui, (col, (label, unit, _, _, mx)) in zip(g, SENSORS.items()):
        w, c = limits[col]
        ui.plotly_chart(gauge(latest[col], label, unit, w, c, mx), width="stretch")

    a, b = st.columns(2)
    counts = df.status_label.value_counts().reindex(["OK", "Warning", "Critical"]).fillna(0)
    pie = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=0.55,
                           marker=dict(colors=[GREEN, ORANGE, RED])))
    pie.update_layout(title="Samples by status (whole dataset)", height=320, margin=dict(l=10, r=10, t=40, b=10))
    a.plotly_chart(pie, width="stretch")

    bar = go.Figure(go.Bar(x=list(alerts_by_sensor.keys()), y=list(alerts_by_sensor.values()),
                           marker_color=[BLUE, "#17becf", "#9467bd"]))
    bar.update_layout(title="Warning-level alerts by sensor", yaxis_title="samples", height=320,
                      margin=dict(l=10, r=10, t=40, b=10))
    b.plotly_chart(bar, width="stretch")
    st.info(f"Most alerts come from **{main_culprit}** "
            f"({alerts_by_sensor[main_culprit]} samples over the warning limit).")

# ------------------------------------------------------------------ trends
with tab_trend:
    c1, c2, c3 = st.columns([2, 2, 1])
    view = c1.radio("Range", ["Recent window", "Whole dataset"], horizontal=True)
    smooth = c2.slider("Smoothing (points)", 1, 50, 10)
    data = recent if view == "Recent window" else df

    t1, t2 = st.columns(2)
    t1.plotly_chart(trend(data, "spindle_temp_C", smooth), width="stretch")
    t2.plotly_chart(trend(data, "coolant_temp_C", smooth), width="stretch")
    t3, t4 = st.columns(2)
    t3.plotly_chart(trend(data, "vibration_magnitude_g", smooth), width="stretch")

    axes = go.Figure()
    for ax, name in (("vibration_x_g", "X"), ("vibration_y_g", "Y"), ("vibration_z_g", "Z")):
        axes.add_trace(go.Scatter(x=data.time_h, y=data[ax], mode="lines", name=name, line=dict(width=1)))
    axes.update_layout(title="Vibration by axis", xaxis_title="time (h)", yaxis_title="g", height=320,
                       margin=dict(l=10, r=10, t=40, b=10))
    t4.plotly_chart(axes, width="stretch")

    s1, s2 = st.columns(2)
    sc = go.Figure(go.Scatter(
        x=data.spindle_speed_rpm, y=data.vibration_magnitude_g, mode="markers",
        marker=dict(color=data.status, colorscale=[[0, GREEN], [0.5, ORANGE], [1, RED]],
                    cmin=0, cmax=2, size=5, opacity=0.7)))
    sc.update_layout(title="Spindle speed vs vibration", xaxis_title="rpm", yaxis_title="g",
                     height=320, margin=dict(l=10, r=10, t=40, b=10))
    s1.plotly_chart(sc, width="stretch")

    corr_cols = ["spindle_temp_C", "coolant_temp_C", "ambient_temp_C",
                 "vibration_magnitude_g", "spindle_speed_rpm"]
    corr = data[corr_cols].corr().round(2)
    heat = go.Figure(go.Heatmap(z=corr.values, x=corr_cols, y=corr_cols, zmin=-1, zmax=1,
                                colorscale="RdBu_r", text=corr.values, texttemplate="%{text}"))
    heat.update_layout(title="Sensor correlation", height=320, margin=dict(l=10, r=10, t=40, b=10))
    s2.plotly_chart(heat, width="stretch")

# ------------------------------------------------------------------ anomalies
with tab_anom:
    n_crit, n_warn = int((df.status == 2).sum()), int((df.status == 1).sum())
    n_stat = int(df.stat_anomaly.sum())
    m = st.columns(4)
    m[0].metric("Critical samples", n_crit)
    m[1].metric("Warning samples", n_warn)
    m[2].metric("Statistical anomalies", n_stat)
    m[3].metric("Abnormal rate", f"{100 * (df.status > 0).mean():.1f}%")
    st.caption("Limit-based status uses your thresholds. Statistical anomalies use a robust "
               "z-score, so they flag readings unusual for this machine even below the limits.")

    tl = go.Figure()
    tl.add_trace(go.Scatter(x=df.time_h, y=df.vibration_magnitude_g, mode="lines", name="vibration",
                            line=dict(width=1, color="rgba(31,119,180,0.5)")))
    for lvl, colr, nm in ((1, ORANGE, "Warning"), (2, RED, "Critical")):
        sub = df[df.status == lvl]
        tl.add_trace(go.Scatter(x=sub.time_h, y=sub.vibration_magnitude_g, mode="markers", name=nm,
                                marker=dict(color=colr, size=7)))
    st_sub = df[df.stat_anomaly]
    tl.add_trace(go.Scatter(x=st_sub.time_h, y=st_sub.vibration_magnitude_g, mode="markers",
                            name="Statistical anomaly",
                            marker=dict(symbol="x", color="black", size=7)))
    tl.update_layout(title="Anomaly timeline (on vibration)", xaxis_title="time (h)", yaxis_title="g",
                     height=380, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(tl, width="stretch")

    events = df[(df.status > 0) | df.stat_anomaly][[
        "sample_id", "time_h", "status_label", "stat_anomaly", "spindle_temp_C",
        "coolant_temp_C", "vibration_magnitude_g", "spindle_speed_rpm"]]
    st.subheader(f"Abnormal events ({len(events)})")
    st.dataframe(events.sort_values("time_h", ascending=False), width="stretch", height=320)
    st.download_button("Download events as CSV", events.to_csv(index=False).encode(),
                       "lathe_abnormal_events.csv", "text/csv")

# ------------------------------------------------------------------ data
with tab_data:
    st.subheader("Summary statistics")
    st.dataframe(df[REQUIRED_COLUMNS[2:] + ["vibration_magnitude_g"]].describe().round(3).T,
                 width="stretch")
    st.subheader("Raw data")
    st.dataframe(df, width="stretch", height=380)
    st.download_button("Download full processed data", df.to_csv(index=False).encode(),
                       "lathe_processed.csv", "text/csv")