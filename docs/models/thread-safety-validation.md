# Instance ownership validation

See the [normative contract](thread-safety.md). This document records evidence,
not a blanket certification of native libraries.

## Acceptance matrix

| Backend family | Concurrent native CPU evidence in this change | GPU acceptance |
| --- | --- | --- |
| Torch | TinyYOLOV2 independent instances, matched weights and outputs | Unverified |
| TensorFlow | Independent local SavedModel signatures and cold cache publication | Unverified |
| Ultralytics | Independent-wrapper fixtures, prompt/source and Raw iterator identity | Unverified |
| Hugging Face | Existing adapter tests; real concurrent native acceptance pending | Unverified |
| Torchvision | Existing adapter tests; real concurrent native acceptance pending | Unverified |
| Detectron2 | Adapter fixtures only; native acceptance pending | Unverified |
| MMDetection | Adapter fixtures only; native acceptance pending | Unverified |
| PaddleDetection | Adapter fixtures only; native acceptance pending | Unverified |
| SuperGradients | Adapter fixtures only; native acceptance pending | Unverified |
| RF-DETR | Adapter fixtures only; native acceptance pending | Unverified |
| Keras | Existing backend tests; real concurrent native acceptance pending | Unverified |
| KerasHub | Existing backend tests; real concurrent native acceptance pending | Unverified |
| KerasCV | Adapter fixtures only; native acceptance pending | Unverified |

The Torch model uses random weights; it verifies isolation and numeric parity,
not detection accuracy. TensorFlow uses a real locally exported synthetic graph,
not a pretrained zoo checkpoint. Fixtures establish Klygo orchestration behavior,
not upstream native thread safety. No backend is declared unsupported solely
because its acceptance environment is unavailable.

## Targeted checks

`test/models/test_thread_safety.py` covers overlapping independent inference,
Raw/Native/Managed output, different prompts/sources, early close, failure and
reuse, independent metadata, matched real Torch model state, real TensorFlow
signatures, nested and out-of-order log capture, unrelated stdout, caller RNG,
owned-worker seeding, cold cache publication and spawned-process cache locking.
Waits have deadlines. Windows locking is exercised locally; POSIX locking and
GPU overlap remain unverified.

Additional lifecycle and benchmark suites retain cleanup and failure regression
coverage. Tests requiring concurrent reuse of one instance have been replaced
with independent instances or sequential reuse. Native Raw iterator identity is
preserved.

## Measurement scope

A before/after probe uses Torch TinyYOLOV2 on CPU, 16 generated RGB images,
image size 32, batch 1, workers/prefetch 0 and two Torch threads. Each of the four
Native/Managed and eager/stream cases has two warmups and five timed repeats.
Medians are wall time for full consumption. CPU calls finish synchronously.
Python allocation peaks use tracemalloc and exclude native tensor allocations,
allocator caches and VRAM. Artifacts are under `artifacts/thread-safety/` locally.
These small synthetic measurements cannot establish production throughput gains.

| Case | Before median (ms) | After median (ms) | Before Python peak (bytes) | After Python peak (bytes) |
| --- | ---: | ---: | ---: | ---: |
| `native=True,stream=False` | 132.42 | 103.59 | 121174 | 120889 |
| `native=False,stream=True` | 144.86 | 125.56 | 265021 | 262990 |
| `native=True,stream=True` | 122.24 | 109.30 | 114202 | 112625 |
| `native=False,stream=False` | 146.65 | 123.23 | 259094 | 259269 |

The observed medians decreased by approximately 11–22% in this single local
probe. Run-to-run scheduling and warm caches can affect these values. Python
peaks were similar; native tensor memory savings were not measured.

## Shared-state audit

Detector state and hooks are instance-owned. The lazy module cache stores only
references to imported modules, not names, prompts or outputs. Mutable registry
metadata is cloned for instances. Remaining Klygo coordination locks protect
cache publication and progress/capture resources; native synchronization and
source queue cleanup are retained. Explicit warning policy and upstream native
registries still belong to process/backend setup.

## Verification result

Local Windows / Python 3.13 verification completed on 2026-12-09:

- `python -m unittest discover -s test -v`: 960 tests, 224.940 seconds,
  OK with 36 skipped tests; no failures or errors.
- New concurrency regression module: 13 tests passed independently.
- `python .agents/skills/klygo-module-guides/scripts/audit_public_api.py --all`:
  all module documentation, example and tutorial contracts passed.
- Focused whitespace checks on changed concurrency files passed.

Optional test dependencies were supplied from the local Torchvision, training
report, Ultralytics runtime and D-FINE dependency directories. Keras used its
Torch backend. Skipped tests and the acceptance matrix above remain explicit
limits; a passing repository suite does not certify all native GPU backends.
