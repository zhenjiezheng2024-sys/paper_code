import os
os.environ['CUDA_VISIBLE_DEVICES']='1'
import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/v10/yolov10n-attention3.yaml')
    model.train(
        data=r'/mnt/disk3//yolov12-main/dataset/scbdata.yaml',
                cache=False,
                imgsz=640,
                epochs=100,
                batch=16,
                # close_mosaic=10,
                workers=8,
                patience=0,
                device='1',
                # iou=0.5,
                optimizer='SGD', # using SGD
                # resume=r'', # last.pt path
                # amp=False, # close amp
                # fraction=0.2,
                project='runs/train',
                name='exp',
                )

# PIoU2