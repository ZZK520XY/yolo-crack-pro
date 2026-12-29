import os, time, json, sqlite3
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = "best.pt"
SRC = "test.mp4"
WIN = "Road Doctor - Step2"

OUT_DIR = Path("runs")
FRAMES_DIR = OUT_DIR / "frames"
RAW_DIR = OUT_DIR / "raw"
DB_PATH = Path("road_doctor.db")

SAVE_RAW = False          # 需要原图就改True
LOG_EVERY_N_FRAMES = 1    # 1=每帧都记；为了省空间可改成5或10
CONF_THR = 0.25

def init_db(db_path: Path):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS frames (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts_ms INTEGER NOT NULL,
        frame_idx INTEGER NOT NULL,
        infer_ms REAL NOT NULL,
        lat REAL, lon REAL, speed REAL,
        raw_path TEXT,
        overlay_path TEXT
    );
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        frame_id INTEGER NOT NULL,
        cls INTEGER,
        conf REAL NOT NULL,
        x1 REAL, y1 REAL, x2 REAL, y2 REAL,
        area_px INTEGER,
        severity INTEGER,
        mask_poly TEXT,
        FOREIGN KEY(frame_id) REFERENCES frames(id)
    );
    """)
    conn.commit()
    return conn

def severity_from_area(area_px: int, frame_area: int) -> int:
    # 简单可解释的规则：按mask面积占比划分 0/1/2
    if frame_area <= 0:
        return 0
    r = area_px / frame_area
    if r < 0.001:
        return 0   # 轻微
    elif r < 0.01:
        return 1   # 中等
    else:
        return 2   # 严重

def main():
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(SRC)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source: {SRC}")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    conn = init_db(DB_PATH)
    cur = conn.cursor()

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            t0 = time.time()
            results = model.predict(frame, imgsz=640, conf=CONF_THR, iou=0.5, verbose=False)
            infer_ms = (time.time() - t0) * 1000.0

            r0 = results[0]
            vis = r0.plot()

            cv2.putText(vis, f"Frame {frame_idx}  Infer {infer_ms:.1f} ms",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.imshow(WIN, vis)

            # 点X/ESC/q退出
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break

            # 落盘（可调频率）
            if frame_idx % LOG_EVERY_N_FRAMES != 0:
                continue

            ts_ms = int(time.time() * 1000)
            overlay_path = str(FRAMES_DIR / f"{ts_ms}_{frame_idx}.jpg")
            cv2.imwrite(overlay_path, vis)

            raw_path = None
            if SAVE_RAW:
                raw_path = str(RAW_DIR / f"{ts_ms}_{frame_idx}.jpg")
                cv2.imwrite(raw_path, frame)

            # 这里先不接GPS，lat/lon/speed 填NULL
            cur.execute("""
                INSERT INTO frames (ts_ms, frame_idx, infer_ms, lat, lon, speed, raw_path, overlay_path)
                VALUES (?, ?, ?, NULL, NULL, NULL, ?, ?)
            """, (ts_ms, frame_idx, infer_ms, raw_path, overlay_path))
            frame_id = cur.lastrowid

            frame_area = frame.shape[0] * frame.shape[1]

            # boxes
            boxes = r0.boxes
            masks = getattr(r0, "masks", None)

            # 如果没有检测，仍保存frame记录即可
            if boxes is not None and len(boxes) > 0:
                # mask 多边形（若有）
                mask_polys = None
                if masks is not None and masks.xy is not None:
                    mask_polys = masks.xy  # list of (N_i,2) arrays

                for i in range(len(boxes)):
                    b = boxes[i]
                    conf = float(b.conf.item())
                    cls = int(b.cls.item()) if b.cls is not None else None
                    x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())

                    # 面积：如果有mask就用mask像素面积；否则用bbox面积近似
                    area_px = int((x2 - x1) * (y2 - y1))
                    poly_json = None

                    if mask_polys is not None and i < len(mask_polys):
                        poly = mask_polys[i]
                        # 计算mask多边形面积（Shoelace）
                        if len(poly) >= 3:
                            x = poly[:, 0]; y = poly[:, 1]
                            area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
                            area_px = int(area)
                        poly_json = json.dumps(poly.tolist())

                    sev = severity_from_area(area_px, frame_area)

                    cur.execute("""
                        INSERT INTO detections (frame_id, cls, conf, x1, y1, x2, y2, area_px, severity, mask_poly)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (frame_id, cls, conf, x1, y1, x2, y2, area_px, sev, poly_json))

            conn.commit()

    finally:
        cap.release()
        cv2.destroyAllWindows()
        conn.close()

if __name__ == "__main__":
    main()
