import time
import cv2
from ultralytics import YOLO
#    摄像头：SRC = 0
#    视频：  SRC = "test.mp4"
MODEL_PATH = "best.pt"
SRC = 0
WIN = "Road Doctor - Step1"

def main():
    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(SRC)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source: {SRC}")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.time()
            results = model.predict(frame, imgsz=640, conf=0.25, iou=0.5, verbose=False)
            infer_ms = (time.time() - t0) * 1000.0

            vis = results[0].plot()
            cv2.putText(vis, f"Infer: {infer_ms:.1f} ms", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.imshow(WIN, vis)


            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break

            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):  
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
