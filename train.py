from ultralytics import YOLO

def train_helmet_model():
    model = YOLO('yolov8n.pt')

    # Pass configuration directly as a Python dictionary to bypass .yaml lookup bugs entirely!
    results = model.train(
        data='/home/krishnanunni/flipkart_hackethon/helmet_dataset.yaml',
        epochs=50,
        imgsz=640,
        batch=16,
        device=0
    )

if __name__ == '__main__':
    train_helmet_model()