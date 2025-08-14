from ultralytics import YOLO

#model = YOLO("./models/yolo5_last.pt")
model = YOLO("yolov8x")


result = model.track("./input_videos/input_video.mp4",conf = 0.2,  save=True, project="./runs")
print(result)
