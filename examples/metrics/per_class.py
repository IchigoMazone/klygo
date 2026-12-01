"""Runnable example for metrics.per_class."""
from klygo import metrics, utils
from klygo.models.detection import results as outputs

pred = outputs.Detection(
    [outputs.Box((0, 0, 20, 20), label="cat", score=0.9),
     outputs.Box((40, 40, 50, 50), label="cat", score=0.4)],
    source_id="example", image_size=(100, 100),
)
target = outputs.Detection(
    [outputs.Box((0, 0, 20, 20), label="cat")],
    source_id="example", image_size=(100, 100),
)

result = metrics.per_class(pred, target, verbose=True)
print(result)

# Configure the same metric for grouped execution.
evaluator = metrics.compose(metrics.per_class())
print(metrics.evaluate(pred, target, evaluator))
