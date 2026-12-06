# Native benchmark runtime selection

Concrete wrappers own preprocessing, model calls and output conversion. Device,
dtype and supported device_map are configured through `models.load()`.

`Detector.benchmark()` inspects its actual native model once to select a barrier:

| Model type | Synchronization |
| --- | --- |
| Torch, including nested RF-DETR native models | Torch CUDA/MPS |
| Keras with Torch | Torch CUDA/MPS |
| Keras with TensorFlow | TensorFlow sync_devices |
| TensorFlow SavedModel / Module | TensorFlow sync_devices |
| Paddle Layer | Parameter's native device |
| Custom synchronous model | No barrier |

The selected callback fences warmup and timed samples, including failures.
Importing an unrelated framework does not select it for a benchmark. No optional
framework is imported merely to inspect a model. Keras backend selection is fixed
before import; benchmark never switches it or creates a temporary model.

The report distinguishes `backend` (wrapper metadata), `runtime_backend` (native
execution engine), and `load_options` (requested device/dtype/device_map).
Benchmark does not convert, close, reload or release its borrowed model. Custom
asynchronous engines must implement their own native timing/barrier behavior.

The former `models.backend` and `models.runtime` namespaces are not exposed.
See [native execution](../README.md) and [Detector](../../api/Detector.md).
