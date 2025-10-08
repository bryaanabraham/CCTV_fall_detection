from ultralytics import YOLOE

model = YOLOE("yoloe-11l-seg.pt")

names = ["person fallen"]
model.set_classes(names, model.get_text_pe(names))

# Run detection on the given image
results = model.predict("test-images/fallen+notfallen.jpg")

# Show results
results[0].show()