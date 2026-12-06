# `postprocessing.Pipeline`

```python
postprocessing.Pipeline(operations)
```

Stores ordered operations and applies them as one atomic transaction for `Detection` and `Detections`. The original result remains unchanged if any stage raises.

## Returns

`None`.

## Errors

Raises `TypeError` for unsupported result or argument types. Numeric operations raise `ValueError` when a limit is outside its documented range. Mutation is validated before commit.

## Example

See [`Pipeline.py`](../../../examples/postprocessing/Pipeline.py).

```python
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

pipeline = post.Pipeline([post.threshold(0.5), post.top(1)])
pipeline(frame)
print(frame.labels)
```

## Tests

See [`test_postprocessing.py`](../../../test/postprocessing/test_postprocessing.py).
