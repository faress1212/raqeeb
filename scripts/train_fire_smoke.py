from pathlib import Path
from ultralytics import YOLO

PROJECT = Path(r"F:\LECTURES\IT\semester7\IT Project 1\Multi-Site-Surveillance")
DATA = PROJECT / "data" / "fire_smoke" / "raw" / "dfire" / "data.yaml"

if __name__ == "__main__":  # required on Windows (dataloader workers)
    model = YOLO("yolov8s.pt")
    model.train(
        data=str(DATA),
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        patience=10,
        project=str(PROJECT / "models" / "fire_smoke"),
        name="v1_dfire",
        exist_ok=True,
    )