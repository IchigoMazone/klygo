# Ultralytics native execution

YOLO and YOLO-World own predictor reuse and native result conversion.

The former `klygo.models.backend.ultralytics` import has been removed. Use a registered
model through `models.load`, or define a `models.Detector` subclass that owns
its native framework calls. Return standardized frames using
`outputs.build_detections(images, formatted, names=self.names)`.

Use the existing hooks for conversion and native model APIs for placement.
[Benchmark runtime inspection](common.md) selects native synchronization without
exposing a models.runtime namespace.

See [execution responsibilities and prediction sessions](../README.md),
[Detector](../../api/Detector.md), and the
[four-framework smoke workflow](../../../integration/native-execution-smoke.md).

Requested dtype is applied to model weights at load time through `.to()`.
Klygo does not override native predictor precision defaults or re-inject device
and precision arguments during prediction. Ultralytics may choose a different
inference dtype, including float32. `dtype=None` preserves native defaults.

YOLO-World prepares the vocabulary, calls native set_classes when it changes,
and calls the original model.predict directly. Raw model_stream returns the exact
upstream iterator through the native output-hook passthrough. Klygo does not copy
the model, reset its predictor or wrap that iterator to enable interleaved runs.
Finish or close an upstream stream before starting another prediction or changing
classes on the same instance. Predictor locking and stream execution retain the
installed Ultralytics behavior. Native/Managed base streaming remains owned by
Detector and does not turn on the backend's model_stream option.
