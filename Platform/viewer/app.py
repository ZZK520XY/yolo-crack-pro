import sqlite3
from datetime import datetime

import pandas as pd
import streamlit as st

from rd_common import BASE_DIR, sidebar_db_selector, get_meta

st.set_page_config(page_title="Road Doctor Platform", layout="wide")

st.title("道路裂缝检测平台（Road Doctor）")
st.caption("实时检测 / 历史回放 / 地图 / 系统状态")

db_path = sidebar_db_selector()

meta = get_meta(db_path)
with st.expander("当前数据源信息（meta）", expanded=False):
    st.write(f"DB：`{db_path}`")
    if len(meta) == 0:
        st.info("该 DB 暂无 meta 信息（正常，不影响使用）。")
    else:
        st.json(meta)

if not db_path.exists():
    st.error(f"未找到数据库：{db_path}")
    st.stop()

conn = sqlite3.connect(db_path)
frames = pd.read_sql_query(
    "SELECT id, ts_ms, frame_idx, infer_ms, overlay_path FROM frames ORDER BY id DESC LIMIT 5000",
    conn,
)
dets = pd.read_sql_query(
    "SELECT frame_id, conf, severity FROM detections",
    conn,
)
conn.close()

if len(frames) == 0:
    st.info("数据库里还没有 frames 记录。请先去 Live 页处理一段视频。")
    st.stop()

# ---- 每帧聚合：n_det/max_conf/max_sev ----
if len(dets) > 0:
    per = dets.groupby("frame_id").agg(
        n_det=("conf", "count"),
        max_conf=("conf", "max"),
        max_sev=("severity", "max"),
    ).reset_index()
    frames = frames.merge(per, left_on="id", right_on="frame_id", how="left")
else:
    frames["n_det"] = 0
    frames["max_conf"] = 0.0
    frames["max_sev"] = -1

frames["n_det"] = frames["n_det"].fillna(0).astype(int)
frames["max_conf"] = frames["max_conf"].fillna(0.0)
frames["max_sev"] = frames["max_sev"].fillna(-1).astype(int)

frames["time"] = frames["ts_ms"].apply(
    lambda x: datetime.fromtimestamp(x / 1000).strftime("%Y-%m-%d %H:%M:%S")
)

# ---- UI 分级（sev_ui）：用于平台展示（更稳）----
frames["sev_ui"] = -1
events = frames[frames["n_det"] > 0].copy()
if len(events) >= 5:
    q33 = float(events["max_conf"].quantile(0.33))
    q66 = float(events["max_conf"].quantile(0.66))
    if q66 <= q33:
        q33, q66 = 0.33, 0.66
    frames.loc[frames["n_det"] > 0, "sev_ui"] = 0
    frames.loc[(frames["n_det"] > 0) & (frames["max_conf"] >= q33), "sev_ui"] = 1
    frames.loc[(frames["n_det"] > 0) & (frames["max_conf"] >= q66), "sev_ui"] = 2
    st.caption(f"sev_ui 分级阈值（基于 max_conf 分位数）：q33={q33:.2f}, q66={q66:.2f}")
else:
    st.caption("事件帧数量较少，sev_ui 暂使用 -1/0（不分级）。")
    frames.loc[frames["n_det"] > 0, "sev_ui"] = 0

# ---- KPI ----
total_frames = int(frames["id"].count())
event_frames = int((frames["n_det"] > 0).sum())
sev_ui2_frames = int((frames["sev_ui"] == 2).sum())
avg_infer = float(frames["infer_ms"].mean())
p95_infer = float(frames["infer_ms"].quantile(0.95))

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Frames", total_frames)
c2.metric("事件帧(n_det>0)", event_frames)
c3.metric("严重帧(sev_ui=2)", sev_ui2_frames)
c4.metric("平均耗时(ms)", f"{avg_infer:.1f}")
c5.metric("P95耗时(ms)", f"{p95_infer:.1f}")

# ---- 分布对比 ----
st.divider()
st.subheader("严重度分布对比")

db_counts = frames["max_sev"].value_counts().to_dict()
db_none = int(db_counts.get(-1, 0))
db_0 = int(db_counts.get(0, 0))
db_1 = int(db_counts.get(1, 0))
db_2 = int(db_counts.get(2, 0))

ui_counts = frames["sev_ui"].value_counts().to_dict()
ui_none = int(ui_counts.get(-1, 0))
ui_0 = int(ui_counts.get(0, 0))
ui_1 = int(ui_counts.get(1, 0))
ui_2 = int(ui_counts.get(2, 0))

left, right = st.columns(2, gap="large")
with left:
    st.markdown("### DB 原始严重度（按每帧最大 severity）")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("无检测(-1)", db_none)
    a2.metric("轻微(0)", db_0)
    a3.metric("中等(1)", db_1)
    a4.metric("严重(2)", db_2)

with right:
    st.markdown("### 平台展示分级（sev_ui）")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("无检测(-1)", ui_none)
    b2.metric("轻微(0)", ui_0)
    b3.metric("中等(1)", ui_1)
    b4.metric("严重(2)", ui_2)

# ---- 最近事件表 ----
st.divider()
st.subheader("最近事件（可在 History 里详细回放）")

recent = frames[frames["n_det"] > 0].copy()
show_cols = ["id", "time", "frame_idx", "infer_ms", "n_det", "max_conf", "max_sev", "sev_ui", "overlay_path"]
show = recent.head(30)[show_cols]

st.dataframe(show, use_container_width=True, height=360)
st.caption("提示：进入 History 页可以缩略图浏览、查看大图与检测明细，并导出 CSV。")
