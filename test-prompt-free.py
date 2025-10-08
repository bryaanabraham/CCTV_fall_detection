from ultralytics import YOLOE

model = YOLOE("yoloe-11l-seg-pf.pt")

results = model.predict("test-images/fallen-1.jpg")

results[0].show()