import time
import sqlite3
import json  # <--- 新增：用于将 Mask 轮廓序列化
import random # <--- 新增：用于给模拟 GPS 加点真实噪声
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

# 引入 rd_common 中定义的全局路径（确保你已经按上一步修改了 rd_common.py）
from rd_common import (
    BASE_DIR,
    UPLOADS_DIR,
    sidebar_db_selector,
    create_new_db_for_run,
    ensure_schema,
    set_meta,
)

st.header("实时检测 Live（视频导入 / 实时采集）")
st.caption("说明：先用 MP4 导入跑通平台闭环（写库+截图+回放）。实时采集提供『分段处理』方案，稳定优先。")

db_path = sidebar_db_selector()

# ---------- Model ----------
st.subheader("模型")
default_weight = BASE_DIR / "weights" / "best.pt"
weight_path_str = st.text_input("模型权重路径", value=str(default_weight))
weight_path = Path(weight_path_str)

col_a, col_b = st.columns([1, 1])
with col_a:
    if st.button("新建 DB（用于本次实验/新模型对比）"):
        new_db = create_new_db_for_run(weight_path if weight_path.exists() else default_weight)
        st.session_state["rd_db_path"] = str(new_db)
        st.success(f"已创建并切换 DB：{new_db}")
        st.rerun()

with col_b:
    st.info(f"当前写入 DB：{db_path}")

# ---------- Input Mode ----------
st.subheader("输入与模拟设置")
mode = st.radio("选择输入来源", ["视频文件（MP4）", "实时（摄像头/RTSP，分段处理）"], horizontal=True)

col_c, col_d = st.columns(2)
with col_c:
    imgsz = st.selectbox("推理分辨率 (imgsz)", [640, 960, 1280], index=0)
    conf = st.slider("置信度阈值 (conf)", 0.0, 1.0, 0.25, 0.01)
with col_d:
    save_every = st.slider("每隔N帧保存一次截图（降低DB/磁盘压力）", 1, 30, 5, 1)
    # 🚀 核心新增：GPS 模拟开关
    sim_gps = st.checkbox("🌍 开启虚拟 GPS 轨迹模拟 (用于测试热力图)", value=True, help="开启后，将模拟车辆以 60km/h 的速度行驶，生成经纬度写入数据库。")

with st.expander("严重度阈值（可调，避免 severity 全部=2）", expanded=False):
    st.caption("severity 基于『检测区域面积 / 帧面积』的比例。阈值可按数据集/画面调整。")
    thr0 = st.slider("sev=0 上限比例", 0.0001, 0.05, 0.0020, 0.0001, format="%.4f")
    thr1 = st.slider("sev=1 上限比例", 0.0005, 0.20, 0.0200, 0.0005, format="%.4f")


def severity_from_ratio(r: float, t0: float, t1: float) -> int:
    if r < t0:
        return 0
    if r < t1:
        return 1
    return 2


@st.cache_resource
def load_model(w: str) -> YOLO:
    return YOLO(w)


def init_db(dbp: Path) -> sqlite3.Connection:
    ensure_schema(dbp)
    conn = sqlite3.connect(dbp, check_same_thread=False)
    return conn


def save_uploaded_video(uploaded) -> Optional[Path]:
    if uploaded is None:
        return None
    suffix = Path(uploaded.name).suffix.lower() or ".mp4"
    ts = int(time.time() * 1000)
    out = UPLOADS_DIR / f"upload_{ts}{suffix}"
    out.write_bytes(uploaded.getbuffer())
    return out


def process_capture(
    cap: cv2.VideoCapture,
    model: YOLO,
    conn: sqlite3.Connection,
    imgsz_: int,
    conf_: float,
    save_every_: int,
    thr0_: float,
    thr1_: float,
    sim_gps_: bool, # <--- 新增参数
    max_frames: Optional[int] = None,
):
    cur = conn.cursor()
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0 else 0

    prog = st.progress(0)
    img_box = st.empty()
    msg = st.empty()

    frame_idx = 0
    saved_frames = 0
    t_start = time.time()

    # 🚀 虚拟 GPS 初始化基准点 (例如：上海市某路段)
    current_lat = 31.230416
    current_lon = 121.473701

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            if max_frames is not None and frame_idx > max_frames:
                break

            t0 = time.time()
            r = model.predict(frame, imgsz=imgsz_, conf=conf_, iou=0.5, verbose=False)[0]
            infer_ms = (time.time() - t0) * 1000.0

            vis = r.plot()  # BGR
            vis_rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            img_box.image(vis_rgb, use_container_width=True)

            fps = frame_idx / max(time.time() - t_start, 1e-6)
            msg.info(f"frame={frame_idx}  infer={infer_ms:.1f}ms  fps~{fps:.2f}  saved={saved_frames}")

            # 跳帧保存策略
            if frame_idx % save_every_ != 0:
                if total:
                    prog.progress(min(frame_idx / total, 1.0))
                continue

            ts_ms = int(time.time() * 1000)
            overlay_rel = Path("runs") / "frames" / f"{ts_ms}_{frame_idx}.jpg"
            overlay_abs = BASE_DIR / overlay_rel
            cv2.imwrite(str(overlay_abs), vis)
            saved_frames += 1

            # 🚀 虚拟 GPS 坐标推算
            if sim_gps_:
                # 假设车速 60km/h (约16.6m/s)。假设视频 30fps，每帧间距约 0.55米。
                # 1纬度约 111公里，0.55米约等于 0.000005度
                # 引入少量随机噪声，模拟真实 GPS 的轨迹偏移
                current_lat += 0.000005 + random.uniform(-0.000001, 0.000001)
                current_lon += 0.000005 + random.uniform(-0.000001, 0.000001)
                db_lat = round(current_lat, 6)
                db_lon = round(current_lon, 6)
                db_speed = round(random.uniform(58.0, 62.0), 1)
            else:
                db_lat, db_lon, db_speed = None, None, None

            # 写入 frames 表 (现在有 GPS 数据了！)
            cur.execute(
                """
                INSERT INTO frames (ts_ms, frame_idx, infer_ms, lat, lon, speed, raw_path, overlay_path)
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (ts_ms, frame_idx, infer_ms, db_lat, db_lon, db_speed, str(overlay_rel).replace("\\", "/")),
            )
            frame_id = cur.lastrowid

            boxes = r.boxes
            masks = getattr(r, "masks", None)
            frame_area = int(frame.shape[0] * frame.shape[1])
            mask_polys = masks.xy if (masks is not None and getattr(masks, "xy", None) is not None) else None

            if boxes is not None and len(boxes) > 0:
                for i in range(len(boxes)):
                    b = boxes[i]
                    c = float(b.conf.item())
                    cls = int(b.cls.item()) if b.cls is not None else None
                    x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())

                    area_px = int(max((x2 - x1) * (y2 - y1), 0))
                    mask_poly_json = None # 初始化 JSON 字段
                    
                    if mask_polys is not None and i < len(mask_polys):
                        poly = mask_polys[i]
                        if poly is not None and len(poly) >= 3:
                            area_px = int(abs(cv2.contourArea(poly.astype(np.float32))))
                            # 🚀 核心修改：将 Numpy 的轮廓数组转化为 Python List，并进行 JSON 序列化
                            mask_poly_json = json.dumps(poly.tolist())

                    r_area = area_px / max(frame_area, 1)
                    sev = severity_from_ratio(r_area, thr0_, thr1_)

                    # 写入 detections 表 (用 mask_poly_json 替换了 NULL)
                    cur.execute(
                        """
                        INSERT INTO detections (frame_id, cls, conf, x1, y1, x2, y2, area_px, severity, mask_poly)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (frame_id, cls, c, x1, y1, x2, y2, area_px, sev, mask_poly_json),
                    )

            conn.commit()

            if total:
                prog.progress(min(frame_idx / total, 1.0))

    finally:
        cap.release()


# ---------- Mode: MP4 ----------
if mode == "视频文件（MP4）":
    st.subheader("视频输入")

    uploaded = st.file_uploader("上传 MP4（推荐）", type=["mp4", "mov", "avi", "m4v", "mpeg4"])
    video_path_fallback = st.text_input("MP4 路径（可选：不上传时用于手动路径）", value=str((BASE_DIR / "assets" / "test.mp4")))

    video_path: Optional[Path] = None
    if uploaded is not None:
        video_path = save_uploaded_video(uploaded)
        st.success(f"已保存上传视频：{video_path}")
    else:
        video_path = Path(video_path_fallback)

    run = st.button("开始处理（写入DB+保存截图）", type="primary")

    if run:
        if not weight_path.exists():
            st.error(f"找不到模型：{weight_path}，请确保已放入 weights/ 文件夹下。")
            st.stop()
        if video_path is None or not video_path.exists():
            st.error(f"找不到视频：{video_path}")
            st.stop()

        model = load_model(str(weight_path))
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            st.error("视频打开失败（编码/路径问题）。")
            st.stop()

        conn = init_db(db_path)
        set_meta(db_path, "last_run_at", time.strftime("%Y-%m-%d %H:%M:%S"))
        set_meta(db_path, "model_weight", str(weight_path))
        set_meta(db_path, "source_type", "mp4")
        set_meta(db_path, "source_path", str(video_path))
        set_meta(db_path, "imgsz", str(imgsz))
        set_meta(db_path, "conf", str(conf))
        set_meta(db_path, "save_every", str(save_every))

        t0 = time.time()
        try:
            process_capture(
                cap=cap,
                model=model,
                conn=conn,
                imgsz_=imgsz,
                conf_=conf,
                save_every_=save_every,
                thr0_=thr0,
                thr1_=thr1,
                sim_gps_=sim_gps, # 传递 GPS 模拟开关
            )
        finally:
            conn.close()

        st.success(f"处理完成！耗时 {time.time()-t0:.1f}s。现在去左侧 History 或 Map 页查看结果吧！")

# ---------- Mode: Real-time (segment) ----------
else:
    st.subheader("实时采集（分段处理，稳定优先）")
    st.info("说明：这里采用『分段采集』：每次采集 N 帧，跑完后可再次点击继续。")

    src = st.text_input("摄像头索引/RTSP 地址", value="0", help="本地摄像头一般填 0；RTSP 填 rtsp://...")
    max_frames = st.slider("本次处理最大帧数", 30, 600, 180, 30)

    run_rt = st.button("开始实时分段处理（写入DB+保存截图）", type="primary")

    if run_rt:
        if not weight_path.exists():
            st.error(f"找不到模型：{weight_path}")
            st.stop()

        model = load_model(str(weight_path))

        cap = cv2.VideoCapture(int(src)) if src.strip().isdigit() else cv2.VideoCapture(src)
        if not cap.isOpened():
            st.error("打开视频源失败（摄像头占用/RTSP地址不通）。")
            st.stop()

        conn = init_db(db_path)
        set_meta(db_path, "last_run_at", time.strftime("%Y-%m-%d %H:%M:%S"))
        set_meta(db_path, "model_weight", str(weight_path))
        set_meta(db_path, "source_type", "realtime_segment")
        set_meta(db_path, "source_path", str(src))
        set_meta(db_path, "imgsz", str(imgsz))
        set_meta(db_path, "conf", str(conf))
        set_meta(db_path, "save_every", str(save_every))

        t0 = time.time()
        try:
            process_capture(
                cap=cap,
                model=model,
                conn=conn,
                imgsz_=imgsz,
                conf_=conf,
                save_every_=save_every,
                thr0_=thr0,
                thr1_=thr1,
                sim_gps_=sim_gps, # 传递 GPS 模拟开关
                max_frames=max_frames,
            )
        finally:
            conn.close()

        st.success(f"本段完成！耗时 {time.time()-t0:.1f}s。可继续再点一次，或去 Map 页看轨迹。")

    st.divider()
    st.subheader("WebRTC 真正实时（可选增强）")
    st.caption("如果你想在浏览器里真正实时预览/推理，推荐 streamlit-webrtc。没装也不影响其它功能。")

    try:
        import av  # noqa: F401
        from streamlit_webrtc import webrtc_streamer, WebRtcMode  # noqa: F401
        st.success("检测到 streamlit-webrtc 已安装。你可以在此基础上做『实时预览』增强。")
        st.code("pip install -U streamlit-webrtc av", language="bash")
        st.caption("提示：WebRTC 场景下『写 DB』建议用队列/线程同步，先做只预览更稳。")
    except Exception:
        st.warning("未安装 streamlit-webrtc（或 VSCode 解释器未指向你的运行环境）。如需 WebRTC：")
        st.code("pip install -U streamlit-webrtc av", language="bash")