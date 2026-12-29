from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

# ==========================================
# 1. 核心路径定义 (绝对路径严格锁定)
# ==========================================
# 项目根目录 (rd_common.py 所在的目录)
BASE_DIR = Path(__file__).resolve().parent

# 静态资源与模型目录
WEIGHTS_DIR = BASE_DIR / "weights"
ASSETS_DIR = BASE_DIR / "assets"

# 动态产生的数据目录 (全部约束在 runs/ 目录下)
RUNS_DIR = BASE_DIR / "runs"
FRAMES_DIR = RUNS_DIR / "frames"
UPLOADS_DIR = RUNS_DIR / "uploads"
DB_DIR = RUNS_DIR / "db"

# 确保所有核心目录一定存在，如果被误删则自动重建
for d in [WEIGHTS_DIR, ASSETS_DIR, RUNS_DIR, FRAMES_DIR, UPLOADS_DIR, DB_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 默认关键文件路径 (暴露给外部调用)
DEFAULT_WEIGHT_PATH = WEIGHTS_DIR / "best.pt"
DEFAULT_VIDEO_PATH = ASSETS_DIR / "test.mp4"
DEFAULT_DB_PATH = DB_DIR / "road_doctor.db"  # <--- 核心修改：数据库唯一法定位置

# ==========================================
# 2. 数据库建表与操作逻辑
# ==========================================
def _connect(db_path: Path) -> sqlite3.Connection:
    # check_same_thread=False 允许跨线程/多页面共享同一连接
    return sqlite3.connect(str(db_path), check_same_thread=False)

def ensure_schema(db_path: Path) -> None:
    """Create tables if missing (safe for existing DBs)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = _connect(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS frames (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts_ms INTEGER NOT NULL,
            frame_idx INTEGER NOT NULL,
            infer_ms REAL NOT NULL,
            lat REAL, lon REAL, speed REAL,
            raw_path TEXT,
            overlay_path TEXT
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            frame_id INTEGER NOT NULL,
            cls INTEGER,
            conf REAL NOT NULL,
            x1 REAL, y1 REAL, x2 REAL, y2 REAL,
            area_px INTEGER,
            severity INTEGER,
            mask_poly TEXT
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        """
    )

    conn.commit()
    conn.close()

def get_meta(db_path: Path) -> Dict[str, str]:
    if not db_path.exists():
        return {}
    ensure_schema(db_path)
    conn = _connect(db_path)
    try:
        df = pd.read_sql_query("SELECT key, value FROM meta", conn)
    except Exception:
        df = pd.DataFrame(columns=["key", "value"])
    finally:
        conn.close()
    return {str(k): str(v) for k, v in zip(df["key"].tolist(), df["value"].tolist())}

def set_meta(db_path: Path, key: str, value: str) -> None:
    ensure_schema(db_path)
    conn = _connect(db_path)
    cur = conn.cursor()
    cur.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))
    conn.commit()
    conn.close()

def list_db_candidates() -> List[Path]:
    """列出所有可用的数据库文件，优先扫描 runs/db/"""
    cands: List[Path] = []
    cands.extend(sorted(DB_DIR.glob("*.db")))
    # 兼容处理：如果用户根目录下还有残留的 db，也扫出来，但以后不建议放根目录
    cands.extend(sorted(BASE_DIR.glob("*.db")))

    # 去重处理
    uniq: List[Path] = []
    seen = set()
    for p in cands:
        s = str(p.resolve())
        if s not in seen:
            seen.add(s)
            uniq.append(p)

    # 按照修改时间倒序排列，最新跑的排在最上面
    uniq.sort(key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True)
    return uniq

def _label_for_db(p: Path) -> str:
    try:
        rel = p.relative_to(BASE_DIR)
        rel_str = str(rel).replace("\\", "/")
    except Exception:
        rel_str = str(p)

    size = p.stat().st_size if p.exists() else 0
    mt = time.strftime("%m-%d %H:%M", time.localtime(p.stat().st_mtime)) if p.exists() else "-"
    return f"{rel_str}  ({size/1024/1024:.2f}MB, {mt})"

# ==========================================
# 3. Streamlit 页面共享组件
# ==========================================
def sidebar_db_selector(state_key: str = "rd_db_path") -> Path:
    """Sidebar DB selector shared across pages."""
    cands = list_db_candidates()
    default = DEFAULT_DB_PATH  # 强制默认为 runs/db/road_doctor.db

    if state_key not in st.session_state:
        if default.exists():
            st.session_state[state_key] = str(default)
        elif len(cands) > 0:
            st.session_state[state_key] = str(cands[0])
        else:
            st.session_state[state_key] = str(default)

    st.sidebar.subheader("数据源")

    if len(cands) == 0:
        st.sidebar.info("暂无 .db 文件。先去 Live 跑一段视频会自动生成。")
        db_path = Path(st.session_state[state_key])
        ensure_schema(db_path)
        return db_path

    labels = [_label_for_db(p) for p in cands]
    paths = [str(p) for p in cands]

    cur_path = str(Path(st.session_state[state_key]))
    idx = 0
    for i, p in enumerate(paths):
        if p == cur_path:
            idx = i
            break

    chosen_label = st.sidebar.selectbox(
        "选择数据库（支持多次实验/多模型对比）",
        options=labels,
        index=idx,
        help="建议：每次换模型/参数，点 Live 页的『新建 DB』生成一个新 db，方便对比。",
    )
    chosen_idx = labels.index(chosen_label)
    chosen_path = Path(paths[chosen_idx])
    st.session_state[state_key] = str(chosen_path)
    ensure_schema(chosen_path)
    return chosen_path

def create_new_db_for_run(weight_path: Path) -> Path:
    stem = weight_path.stem if weight_path else "run"
    ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    # 强制将新的 DB 生成在 runs/db/ 目录下
    db_path = DB_DIR / f"{stem}_{ts}.db"
    ensure_schema(db_path)
    set_meta(db_path, "created_at", ts)
    set_meta(db_path, "model_weight", str(weight_path))
    return db_path

# ==========================================
# 4. 文件与路径工具函数
# ==========================================
def resolve_media_path(p: str) -> Path:
    p = (p or "").replace("\\", "/")
    path = Path(p)
    return path if path.is_absolute() else (BASE_DIR / path)

def human_bytes(n: int) -> str:
    x = float(n)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if x < 1024.0:
            return f"{x:.2f} {unit}"
        x /= 1024.0
    return f"{x:.2f} PB"

def dir_size_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            total += f.stat().st_size
    return total