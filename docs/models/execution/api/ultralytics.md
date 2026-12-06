# Ultralytics native execution

YOLO and YOLO-World own predictor reuse and native result conversion.

The former `klygo.models.backend.ultralytics` import has been removed. Use a registered
model through `models.load`, or define a `models.Detector` subclass that owns
its native framework calls. Return standardized frames using
`outputs.build_detections(images, formatted, names=self.names)`.

[Detector convenience helpers](common.md) remain optional. Accelerator lifecycle
operations live in `models.runtime`, and reusable detection conversion stays
private beside the concrete wrappers.

See [execution responsibilities and prediction sessions](../README.md),
[Detector](../../api/Detector.md), and the
[four-framework smoke workflow](../../../integration/native-execution-smoke.md).

Requested dtype is applied to model weights at load time through `.to()`.
Klygo does not override native predictor precision defaults or re-inject device
and precision arguments during prediction. Ultralytics may choose a different
inference dtype, including float32. `dtype=None` preserves native defaults.
