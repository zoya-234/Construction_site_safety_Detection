# from datasets import load_dataset

# ds = load_dataset("keremberke/construction-safety-object-detection", name="full")
# example = ds['train'][0]


# load the model

from ultralytics import YOLO

model = YOLO('yolov8s.pt')

# train model

model.train( 
    data='data.yaml',
    epochs=5,
    imgsz=640,
    batch=8,
    device='cpu'
)