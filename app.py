"""Streamlit view of the held-out forecasts and a Manhattan zone map.

    streamlit run app.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from demand import data as D
from demand import plots
from demand.evaluate import metrics

ROOT = Path(__file__).resolve().parent
SERIES = ["model_1h", "model_24h", "last_value", "same_hour_last_week"]


@st.cache_data
def load():
    zones = json.loads((ROOT / "data" / "derived" / "manhattan_zones.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(ROOT / "results" / "test_predictions.csv.gz", parse_dates=["hour"])
    result = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    return {int(z["id"]): z for z in zones["zones"]}, predictions, result


def main():
    st.set_page_config(page_title="Manhattan taxi pickup forecasts", layout="wide")
    st.title("Hourly yellow-taxi pickups by Manhattan zone")
    st.info("Recorded yellow-taxi pickups are a proxy for observed ride activity. "
            "They are not Uber demand and not ride requests. All values are from the held-out test period.")
    zones, predictions, result = load()
    totals = predictions.groupby("zone")["actual"].sum().sort_values(ascending=False)
    first, last = predictions["hour"].min().date(), predictions["hour"].max().date()

    controls, chart, mapping = st.columns([1, 2.2, 1.4])
    zone = controls.selectbox("Zone", list(totals.index), format_func=lambda i: zones[i]["name"])
    start = controls.date_input("From", value=last - pd.Timedelta(days=13), min_value=first, max_value=last)
    days = controls.slider("Days", 1, 31, 7)
    shown = controls.multiselect("Forecasts", SERIES, default=["model_1h", "same_hour_last_week"])
    begin = pd.Timestamp(start)
    window = predictions[(predictions["hour"] >= begin)
                         & (predictions["hour"] < begin + pd.Timedelta(days=days))]
    selected = window[window["zone"] == zone].set_index("hour")

    chart.subheader(zones[zone]["name"])
    chart.line_chart(selected[["actual", *shown]], y_label="pickups per hour")
    scores = pd.DataFrame([{"forecast": name, **metrics(selected["actual"], selected[name])}
                           for name in SERIES])
    chart.caption("Errors for this zone and window (WAPE = total absolute error / total pickups).")
    chart.dataframe(scores, hide_index=True)

    layer = mapping.radio("Map shows", ["Observed pickups per hour", "1 h model WAPE"])
    if layer.startswith("Observed"):
        values = window.groupby("zone")["actual"].mean().to_dict()
        figure = plots.map_figure(zones, values, "pickups / hour", "Selected window", highlight=zone)
    else:
        error = (window["actual"] - window["model_1h"]).abs().groupby(window["zone"]).sum()
        total = window.groupby("zone")["actual"].sum()
        values = (error / total.where(total > 0)).fillna(1).clip(upper=1).to_dict()
        figure = plots.map_figure(zones, values, "WAPE (capped at 1)", "Selected window",
                                  highlight=zone, cmap="Blues", vmax=1)
    mapping.pyplot(figure)
    plt.close(figure)

    st.subheader("Full test period, all Manhattan zones")
    st.dataframe(pd.DataFrame([
        {"horizon": horizon, "method": name, "kind": info["kind"], **info["test"]}
        for horizon, block in result["horizons"].items() for name, info in block["methods"].items()]),
        hide_index=True)


main()
