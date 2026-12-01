"""Executable example for klygo.postprocessing.map_boxes."""

from klygo import postprocessing as post
from klygo.models.detection import results as outputs

frame = outputs.Detection(
    [
        outputs.Box([-2, 0, 30, 30], label="cat", score=0.9, class_id=0),
        outputs.Box([0, 0, 28, 28], label="cat", score=0.8, class_id=0),
        outputs.Box([32, 5, 48, 35], label="dog", score=0.4, class_id=1),
    ],
    source_id="example",
    image_size=(50, 40),
    names={0: "cat", 1: "dog"},
)

frame.transform(post.map_boxes(lambda box: (box.translate(1, 1), box)[1]))
print(frame.labels)
