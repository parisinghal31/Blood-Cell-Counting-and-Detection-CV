from ultralytics import YOLO

if __name__ == "__main__":
    # Load the YOLO11 model
    model = YOLO("yolo11n.pt")

    # Start training
    model.train(
        data="data.yaml",
        epochs=10,
        imgsz=640,
        batch=8,
        device="cpu"
    )