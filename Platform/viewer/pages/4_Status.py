import sqlite3
from datetime import datetime
from pathlib import Path
import time

import pandas as pd
import streamlit as st

from rd_common import (
    BASE_DIR,
    FRAMES_DIR,
    sidebar_db_selector,
    dir_size_bytes,
    human_bytes,
)

st.header("系统状态 Status")

db_path = sidebar_db_selector()
db_path = Path(db_path)

if not db_path.exists():
    st.error(f"未找到数据库：{db_path}")
    st.stop()

conn = sqlite3.connect(db_path)
frames = pd.read_sql_query("SELECT id, ts_ms, infer_ms, overlay_path FROM frames ORDER BY id DESC LIMIT 5000", conn)
dets = pd.read_sql_query("SELECT id, frame_id, conf, severity FROM detections ORDER BY id DESC LIMIT 20000", conn)
conn.close()

n_frames = int(len(frames))
n_dets = int(len(dets))
avg_infer = float(frames["infer_ms"].mean()) if n_frames else 0.0
p95_infer = float(frames["infer_ms"].quantile(0.95)) if n_frames else 0.0
last_ts = int(frames["ts_ms"].iloc[0]) if n_frames else None
last_time = datetime.fromtimestamp(last_ts / 1000).strftime("%Y-%m-%d %H:%M:%S") if last_ts else "-"

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("frames 记录数", n_frames)
c2.metric("detections 记录数", n_dets)
c3.metric("平均推理耗时(ms)", f"{avg_infer:.1f}")
c4.metric("P95耗时(ms)", f"{p95_infer:.1f}")
c5.metric("最近一次记录时间", last_time)

st.divider()
st.subheader("磁盘占用")

db_size = db_path.stat().st_size
frames_size = dir_size_bytes(FRAMES_DIR)
proj_size = dir_size_bytes(BASE_DIR)

d1, d2, d3 = st.columns(3)
d1.metric("DB 大小", human_bytes(db_size))
d2.metric("runs/frames 大小", human_bytes(frames_size))
d3.metric("项目目录大小", human_bytes(proj_size))

st.divider()
st.subheader("最近 10 分钟（可靠性/稳定性）")

now_ms = int(time.time() * 1000)
ten_min_ago = now_ms - 10 * 60 * 1000

recent_frames = frames[frames["ts_ms"] >= ten_min_ago].copy()
recent_n_frames = int(len(recent_frames))

if recent_n_frames > 0 and len(dets) > 0:
    recent_ids = set(recent_frames["id"].tolist())
    recent_dets = dets[dets["frame_id"].isin(recent_ids)]
else:
    recent_dets = dets.iloc[0:0]

recent_event_frames = 0
recent_sev2_frames = 0
if recent_n_frames > 0 and len(recent_dets) > 0:
    per = recent_dets.groupby("frame_id").agg(
        n_det=("conf", "count"),
        max_sev=("severity", "max"),
    ).reset_index()
    recent_frames = recent_frames.merge(per, left_on="id", right_on="frame_id", how="left")
    recent_frames["n_det"] = recent_frames["n_det"].fillna(0).astype(int)
    recent_frames["max_sev"] = recent_frames["max_sev"].fillna(-1).astype(int)

    recent_event_frames = int((recent_frames["n_det"] > 0).sum())
    recent_sev2_frames = int((recent_frames["max_sev"] == 2).sum())

r1, r2, r3, r4 = st.columns(4)
r1.metric("近10分钟 frames", recent_n_frames)
r2.metric("近10分钟 事件帧", recent_event_frames)
r3.metric("近10分钟 严重帧(sev=2)", recent_sev2_frames)
r4.metric("近10分钟 detections", int(len(recent_dets)))

st.divider()
st.subheader("最近记录（用于排障）")
if n_frames == 0:
    st.info("暂无数据。")
else:
    show = frames.head(20).copy()
    show["time"] = show["ts_ms"].apply(lambda x: datetime.fromtimestamp(x / 1000).strftime("%Y-%m-%d %H:%M:%S"))
    st.dataframe(show[["id", "time", "infer_ms", "overlay_path"]], use_container_width=True, height=360)
