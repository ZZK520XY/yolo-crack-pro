import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import pydeck as pdk

from rd_common import sidebar_db_selector

st.header("地图 Map")

db_path = sidebar_db_selector()
if not Path(db_path).exists():
    st.error(f"未找到数据库：{db_path}")
    st.stop()

@st.cache_data
def load_frames_dets(db_path_str: str):
    dbp = Path(db_path_str)
    conn = sqlite3.connect(dbp)
    frames = pd.read_sql_query(
        "SELECT id, ts_ms, frame_idx, infer_ms, lat, lon, speed, overlay_path FROM frames ORDER BY id ASC",
        conn,
    )
    dets = pd.read_sql_query("SELECT frame_id, conf, severity FROM detections", conn)
    conn.close()

    if len(dets) > 0 and len(frames) > 0:
        per = dets.groupby("frame_id").agg(
            n_det=("conf", "count"),
            max_conf=("conf", "max"),
            max_sev=("severity", "max"),
        ).reset_index()
        frames = frames.merge(per, left_on="id", right_on="frame_id", how="left")
        frames.drop(columns=["frame_id"], inplace=True, errors="ignore")
    frames["n_det"] = frames.get("n_det", 0).fillna(0).astype(int)
    frames["max_conf"] = frames.get("max_conf", 0.0).fillna(0.0)
    frames["max_sev"] = frames.get("max_sev", -1).fillna(-1).astype(int)
    frames["t"] = pd.to_datetime(frames["ts_ms"], unit="ms")

    return frames

frames = load_frames_dets(str(db_path))
if len(frames) == 0:
    st.info("该 DB 还没有 frames。请先去 Live 跑一段视频。")
    st.stop()

tabs = st.tabs(["趋势（无需GPS）", "热力图/轨迹（GPS）"])

with tabs[0]:
    st.subheader("事件趋势（无需 GPS）")
    st.caption("按时间窗口统计事件帧数/严重帧数（sev_ui 采用 max_conf 分位数三分位）。")

    window = st.selectbox("时间窗口", ["5S", "10S", "30S", "1min", "5min"], index=0)
    rule = {"5S": "5S", "10S": "10S", "30S": "30S", "1min": "1min", "5min": "5min"}[window]

    df = frames.copy()
    df["sev_ui"] = -1
    ev = df[df["n_det"] > 0]
    if len(ev) >= 5:
        q33 = float(ev["max_conf"].quantile(0.33))
        q66 = float(ev["max_conf"].quantile(0.66))
        if q66 <= q33:
            q33, q66 = 0.33, 0.66
        df.loc[df["n_det"] > 0, "sev_ui"] = 0
        df.loc[(df["n_det"] > 0) & (df["max_conf"] >= q33), "sev_ui"] = 1
        df.loc[(df["n_det"] > 0) & (df["max_conf"] >= q66), "sev_ui"] = 2
        st.caption(f"sev_ui 阈值：q33={q33:.2f}, q66={q66:.2f}")

    g = df.set_index("t").resample(rule).agg(
        event_frames=("n_det", lambda x: int((x > 0).sum())),
        severe_frames=("sev_ui", lambda x: int((x == 2).sum())),
        avg_infer=("infer_ms", "mean"),
    ).reset_index()

    fig = plt.figure()
    plt.plot(g["t"], g["event_frames"])
    plt.title("event frames over time")
    plt.xlabel("time")
    plt.ylabel("count")
    st.pyplot(fig, clear_figure=True, use_container_width=True)

    fig2 = plt.figure()
    plt.plot(g["t"], g["severe_frames"])
    plt.title("severe frames (sev_ui=2) over time")
    plt.xlabel("time")
    plt.ylabel("count")
    st.pyplot(fig2, clear_figure=True, use_container_width=True)

with tabs[1]:
    st.subheader("热力图/轨迹（GPS）")
    st.caption("需要 frames 表里有 lat/lon。当前 Live 默认写 NULL；接入 GPS 后会自动展示。")

    gps = frames.dropna(subset=["lat", "lon"]).copy()
    if len(gps) == 0:
        st.info("当前 DB 没有 GPS 点（lat/lon 都是 NULL）。接入 GPS 后再看这里。")
        st.stop()

    gps = gps[gps["n_det"] > 0].copy()
    if len(gps) == 0:
        st.info("当前有 GPS，但没有事件帧（n_det>0）。")
        st.stop()

    gps["lat"] = gps["lat"].astype(float)
    gps["lon"] = gps["lon"].astype(float)

    center_lat = float(gps["lat"].mean())
    center_lon = float(gps["lon"].mean())

    heat_layer = pdk.Layer(
        "HeatmapLayer",
        data=gps,
        get_position="[lon, lat]",
        get_weight="max_conf",
        radius_pixels=60,
    )

    scatter = pdk.Layer(
        "ScatterplotLayer",
        data=gps,
        get_position="[lon, lat]",
        get_radius=6,
        get_fill_color=[255, 0, 0, 120],
        pickable=True,
    )

    view_state = pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=14)

    st.pydeck_chart(
        pdk.Deck(
            layers=[heat_layer, scatter],
            initial_view_state=view_state,
            tooltip={"text": "id={id}\nconf={max_conf}\nsev={max_sev}"},
        ),
        use_container_width=True,
    )

    st.subheader("点表")
    st.dataframe(
        gps[["id", "t", "lat", "lon", "max_conf", "max_sev", "overlay_path"]].tail(200),
        use_container_width=True,
        height=320,
    )
