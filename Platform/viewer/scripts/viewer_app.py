import os
import sqlite3
from pathlib import Path
import pandas as pd
import streamlit as st
from datetime import datetime

st.set_page_config(page_title="Road Doctor Viewer", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "road_doctor.db"

@st.cache_data
def load_data(db_path: Path):
    conn = sqlite3.connect(db_path)
    frames = pd.read_sql_query("SELECT * FROM frames ORDER BY id DESC", conn)
    dets = pd.read_sql_query("SELECT * FROM detections ORDER BY id DESC", conn)
    conn.close()

    # 时间戳转可读时间
    frames["time"] = frames["ts_ms"].apply(lambda x: datetime.fromtimestamp(x/1000).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])

    # 每帧统计
    if len(dets) > 0:
        per = dets.groupby("frame_id").agg(
            n_det=("id", "count"),
            max_conf=("conf", "max"),
            max_sev=("severity", "max"),
        ).reset_index()
        frames = frames.merge(per, left_on="id", right_on="frame_id", how="left")
        frames.drop(columns=["frame_id"], inplace=True)
    frames["n_det"] = frames["n_det"].fillna(0).astype(int)
    frames["max_conf"] = frames["max_conf"].fillna(0.0)
    frames["max_sev"] = frames["max_sev"].fillna(-1).astype(int)

    return frames, dets

def resolve_path(p: str) -> Path:
    # 兼容 runs\frames\xxx.jpg / runs/frames/xxx.jpg
    p = (p or "").replace("\\", "/")
    path = Path(p)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path

st.title("道路裂缝检测平台 - 回放与查询（第3步）")

if not DB_PATH.exists():
    st.error(f"没找到数据库：{DB_PATH}")
    st.stop()

frames, dets = load_data(DB_PATH)

# ---- Sidebar filters ----
st.sidebar.header("筛选条件")
only_with_det = st.sidebar.checkbox("只看有检测的帧", value=True)
min_conf = st.sidebar.slider("最小置信度（按帧内最大 conf）", 0.0, 1.0, 0.25, 0.01)
sev_opt = st.sidebar.multiselect("严重度（按帧内最大 severity）", options=[-1, 0, 1, 2], default=[1, 2],
                                 format_func=lambda x: "无检测" if x == -1 else f"severity={x}")
limit = st.sidebar.slider("最多显示帧数", 50, 2000, 300, 50)

f = frames.copy()
if only_with_det:
    f = f[f["n_det"] > 0]
f = f[f["max_conf"] >= min_conf]
f = f[f["max_sev"].isin(sev_opt)]
f = f.head(limit)

st.subheader("帧列表")
st.caption("提示：先用筛选缩小范围，再在下方选择某一帧查看截图与检测明细。")

show_cols = ["id", "time", "frame_idx", "infer_ms", "n_det", "max_conf", "max_sev", "overlay_path"]
st.dataframe(f[show_cols], use_container_width=True, height=320)

# ---- Select a frame ----
if len(f) == 0:
    st.warning("当前筛选条件下没有数据。")
    st.stop()

def label_func(frame_id: int):
    row = f[f["id"] == frame_id].iloc[0]
    return f'#{row["id"]} | {row["time"]} | det={row["n_det"]} | max_conf={row["max_conf"]:.2f} | sev={row["max_sev"]}'

frame_id = st.selectbox("选择要回放的帧（按筛选结果）", options=f["id"].tolist(), format_func=label_func)

row = frames[frames["id"] == frame_id].iloc[0]
overlay_path = resolve_path(row["overlay_path"])

col1, col2 = st.columns([1.2, 1.0], gap="large")

with col1:
    st.subheader("叠加截图")
    if overlay_path.exists():
        st.image(str(overlay_path), use_container_width=True)
        st.caption(str(overlay_path))
    else:
        st.error(f"找不到截图文件：{overlay_path}\n\n请确认 road_doctor.db 和 runs/frames 在同一目录结构下。")

with col2:
    st.subheader("该帧检测明细")
    d = dets[dets["frame_id"] == frame_id].copy()
    if len(d) == 0:
        st.info("该帧没有检测结果。")
    else:
        d = d.sort_values("conf", ascending=False)
        st.dataframe(d[["id", "cls", "conf", "x1", "y1", "x2", "y2", "area_px", "severity"]], use_container_width=True, height=360)

        st.download_button(
            "导出该帧 detections 为 CSV",
            data=d.to_csv(index=False).encode("utf-8"),
            file_name=f"detections_frame_{frame_id}.csv",
            mime="text/csv"
        )

st.divider()
st.subheader("导出事件（按当前筛选条件）")
st.caption("导出帧级事件表（可用于后续 GIS/地图、统计分析）")
export_df = f[["id", "ts_ms", "time", "frame_idx", "infer_ms", "n_det", "max_conf", "max_sev", "lat", "lon", "speed", "overlay_path"]].copy()
st.download_button(
    "导出筛选后的 frames 为 CSV",
    data=export_df.to_csv(index=False).encode("utf-8"),
    file_name="frames_filtered.csv",
    mime="text/csv"
)
