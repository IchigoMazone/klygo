# Native training validation - 8 December 2026

These are execution smoke tests with representative models, not pretrained
accuracy results or acceptance of every registered variant. No Git push was made.

For usage, see the [training guide](README.md), [per-backend recipes](README.md#choose-a-complete-backend-guide), [Keras recipes](keras.md), and [checkpoint/report guide](checkpoints.md). Documentation examples do not add new GPU acceptance evidence.

## Tesla T4 results

| Backend | Representative model | Native train/resume | Klygo reload, native/managed and reference AP |
|---|---|---|---|
| Torch | Tiny YOLOv2, custom 2-class head | epochs 1 to 2, AMP | Pass |
| Torchvision | Faster R-CNN, custom head | epochs 1 to 2, AMP | Pass |
| Hugging Face | tiny DETR, Transformers 4.57.1 | float32 and FP16, fresh resume | Pass; device_map=auto also checked |
| Ultralytics | YOLO11n, 8.3.200 | interrupted checkpoint to epoch 2 | Pass |
| Keras | Tiny YOLOv2 | Torch and TensorFlow engines, optimizer iterations 2 to 4 | Pass; actual GPU devices checked |
| KerasCV | YOLOv8, small native backbone | epochs 1 to 2, optimizer iterations 2 to 4 | Pass |
| KerasHub | RetinaNet, small native ResNet | epochs 1 to 2, optimizer iterations 2 to 4 | Pass |
| RF-DETR | Nano, 1.13.0 | native Lightning last.ckpt resume | Pass; default/float32 and float16 inference |
| Detectron2 | Faster R-CNN R50 FPN | iterations 1 to 2, fresh weights equal | Pass |
| MMDetection | RTMDet Tiny, 3.3.0 | epochs 1 to 2, optimizer steps 2 to 4 | Pass |
| SuperGradients | YOLO-NAS S, 3.7.1 | epochs 1 to 2 | Pass; native TensorBoard report |
| TensorFlow OD | SSD MobileNet V2, TF 2.15.1 | steps 1 to 2, native SavedModel export | Pass with isolated tf-slim patch |
| PaddleDetection | PP-YOLOE+ S, release/2.8.1, PaddleGPU 3.2.2 | epochs 1 to 2 in separate processes | Pass; native VisualDL report |

YOLO-World was checked separately with Ultralytics 8.3.200 and the official CLIP
fork: native interrupted training/resume, fixed two-class checkpoint vocabulary,
native/managed inference and reference evaluation passed. Its default vocabulary
is available in metadata.model.default_classes and native model.names. The
wrapper's empty names is consistent with the existing open-vocabulary contract.

## D-FINE: background training fix

Stock KerasHub indexes empty targets before checking the target count. Its loss
also needs compact target offsets and valid-assignment masking for padded mixed
batches. The original nonempty diagnostic remains historical evidence; it did
not establish background support.

The explicit [dependency patch](../../examples/training/patch_keras_hub_dfine.py)
fixes the native matcher/loss rather than changing Klygo inference hooks or the
serialized model class. It verifies source checksums, backs up both originals,
rejects unknown/modified revisions and rolls back a failed write. Reviewed source
revisions are keras-hub 0.26.0 and 0.31.1. Run setup in a separate process before
importing KerasHub, then start a fresh training worker:

```bash
python -m examples.training.patch_keras_hub_dfine
KERAS_BACKEND=torch python -m examples.training.verify_dfine_background DATASET OUTPUT_TORCH --device cuda:0
KERAS_BACKEND=tensorflow python -m examples.training.verify_dfine_background DATASET OUTPUT_TF --device gpu:0
```

The native loss receives normalized center_xywh boxes, compact valid targets and
labels padded with -1. Image conversion is explicit; the task preprocessor is
restored before saving. Empty images keep negative classification supervision;
no dummy object is matched and no background sample is discarded.

T4 / keras-hub 0.26.0 / Torch and TensorFlow: background-only, mixed padded and complete batches
have finite fit losses; full .keras reload preserves exact model weights,
optimizer resumes from iteration 3 to 4, and native/managed inference plus common
COCO evaluation pass. This random-weight probe is not an accuracy result.
CPU / keras-hub 0.31.1: four regressions check empty-target gradients, target
offsets, valid positive assignment, patch idempotence and write-failure rollback.
JAX/XLA and static denoising-label configurations are not covered.

## Tested environments and constraints

Legacy groups use separate Python 3.10.22 environments. MMDetection uses Torch
2.1.2+cu121, MMEngine 0.10.7 and the official compiled MMCV 2.1.0 wheel.
Detectron2's extension was built for CPU; standard Faster R-CNN ran on T4 via
native Torchvision CUDA operations. Other Detectron2 custom CUDA ops are not
covered by that result.

SuperGradients 3.7.1 uses NumPy 1.23.0 and setuptools<81. PaddleDetection uses
OpenCV 4.5.5.64. Klygo's old NumPy>=2.0 and OpenCV>=4.10 floors prevented these
native installs. The floors are now NumPy>=1.23 and OpenCV>=4.5.5. In the NumPy
1.23 environment, 132 core tests passed with 6 dependency skips. The TensorFlow
round-trip test was excluded there because TensorFlow is absent; it remains in
the full local suite. These results do not mean all extras share one environment.

TF OD execution uses an isolated tf-slim compatibility patch: tfexample_decoder
calls public tf.compat.v1 control-flow functions instead of removed private
control_flow_ops functions. Native model_lib_v2 training, optimizer checkpoint
and exporter remain in use. Stock TF 2.15/tf-slim compatibility is not claimed.
See the [upstream issue](https://github.com/tensorflow/tensorflow/issues/63515).

KerasCV and KerasHub tasks can omit/reset compile state during load_model.
Tested resume uses native load_model(compile=False), the same compile recipe,
optimizer.build(trainable_variables), then load_weights from the full .keras
checkpoint. Optimizer iterations and weights were checked. Paddle resume uses
a fresh Python process because native optimizer state is keyed by variable names.

## Fixes driven by real execution

- Convert PathLike checkpoints to strings at Detectron2, MMDetection,
  SuperGradients and Paddle native-loader boundaries.
- Accept MMDetection's standard InferencerLoader/ndarray loaders after its
  inferencer rewrites the test pipeline.
- Keep RF-DETR native results unchanged; omit its reserved non-object slot only
  in managed conversion. Preserve explicit sparse foreground IDs. Capture the
  background ID before dtype conversion returns a native inference facade.
- Read RF-DETR metrics.csv and completed epochs; merge sparse wide CSV rows
  without a later blank erasing a metric. Explicit NaN remains missing.
- Read timestamped MMEngine logs across native resume sessions.
- Ignore text/config TensorBoard tensors and SG System monitoring coordinates;
  normalize actual SG validation AP/loss and TF total-loss tags.
- Read native VisualDL using LogReader(file_path=...), get_tags and event.id.

Native event coordinates are preserved, not fabricated optimizer-step counts.
Missing native AP, precision, recall, F1, wall time or epochs remain missing.
Reference AP is separate. Synthetic random-weight data is an execution probe,
not a model-quality benchmark or comparison between training recipes.

## Evidence and limits

The [executed notebook](https://colab.research.google.com/drive/1QhoOL3pcY4AGZd5Q1J7nWCsQCx-Zp5uB)
contains code, commands, failures and successful runs. Runtime artifacts are in
/content/klygo-t4-84ea0a8f; they may expire with Colab. The local machine-readable
record is artifacts/training/t4-verification.json.

The runtime started from source snapshot
0e2a6c188d6f709970fbd9948c9ca9b99fd766efd7079480b89a861ff285e8ce
and received incremental source patches in normal Colab cells. The exact Keras
example transfer SHA256 was checked as
bdff4624d8141a8eaecef34d2da122f3bb095f5dfac43e02b09fb206b808b5c0.
The entire final local tree is not claimed to be the initial uploaded snapshot;
local full-suite validation is recorded separately.

Standalone notebooks for all 13 groups, broader
architecture/platform/dtype acceptance, complete metadata edge cases, independent
reference-evaluator acceptance, multi-seed comparisons and CI remain incomplete.
Grounding DINO, Locate Anything and Florence-2 training stay outside this spec.

## Documentation refresh - 9 December 2026

The per-backend pages supersede the old combined native-backends page. They
include complete data/config construction, native train/resume/export, actual
CLI availability, run layouts and Klygo reload/report calls. Repository recipe
listings are synchronized with their executable sources. HF exports now use
`export/`, which the run resolver already prefers; old `best_export/` folders
remain usable when selected explicitly.

Newly assembled native-guide recipes and RF-DETR CLI settings have not all been
rerun in their GPU environments. Historical T4 results above remain separate
from this source/documentation validation. The D-FINE multi-epoch reference uses
the reviewed small graph/target encoder; the previous T4 evidence concerns its
separate background diagnostic, not that new recipe.

### Current CPU recipe checks

Torch Tiny YOLOv2 and Keras Tiny YOLOv2 (Torch engine) were each run through
repository CLI training at epoch 1, full-state resume to epoch 2, run-directory
inference reload with two custom names and native report reading. Both passed
on the local CPU. Logs and machine-readable results are in
`artifacts/training-guides/latest.json` locally.

The new D-FINE reference recipe reached its native preprocessor constructor but
stopped because tensorflow-text is unavailable in this Windows environment.
It did not reach fit and is not counted as a new D-FINE acceptance result. Its
historical Linux/T4 diagnostic results above are unchanged. Remaining native
backend guide snippets have source/syntax review rather than new GPU execution.

### Repository verification for this refresh

- Full repository suite: 963 tests in 222.681 seconds, OK with 36 skips.
- Final focused guide/CLI/integration/checkpoint/report suite after the integration
  cleanup: 29 tests in 21.598 seconds, all passed, including the additional
  caller-owned Torchvision Raw/Native/Managed regression.
- All 14 model-guide Python snippets compile and reload IDs match the registry.
  Full recipe listings match the executable modules.
- Public API/documentation/example/tutorial structural audit: all modules passed.
- Native four-framework integration smoke was migrated to registered wrappers;
  its pretrained end-to-end run was not repeated. The overview notebook received
  prose corrections only, not a newly executed notebook acceptance result.

## Generic Torch trainer acceptance - 9 December 2026

The public API is now `training.torch.train(model, train_loader, optimizer, ...)`.
The existing Torch/Torchvision detection recipe builds its task-specific model,
data, loss and full-set AP evaluator, then delegates optimization/checkpointing to
this function. Other frameworks keep their native training entry points.

Local Windows / Python 3.13 / Torch CPU evidence:

- Final repository suite: 987 tests in 145.724 seconds, OK with 37 skips.
- Trainer module: 23 tests in 7.765 seconds, OK with one CUDA skip.
- Actual CPU classification, segmentation and custom regression optimization;
  real random-weight Tiny YOLOv2 and Torchvision Faster R-CNN native training loss.
- Caller-built models/optimizers, default/custom losses, nested input structures,
  whole-loader validation, custom metrics, epoch/plateau schedulers and clipping.
- CPU bfloat16 AMP, optional validation/TensorBoard, early stopping and failures.
- Fresh checkpoint resume matches continuous CPU weights, momentum state, steps,
  scheduler and Torch RNG exactly on the deterministic dropout/shuffled fixture.
  Separate validation-loader generators are restored too.
- Atomic publication failure and interrupted CSV recovery retain a usable completed
  checkpoint. Explicit rollback from best resets last/history; mismatched best files
  and unrelated run/optimizer/metadata configurations fail clearly.
- Registered Tiny checkpoint reload preserves names/preprocessing through models.load;
  explicit inference class-name/image-size overrides keep existing precedence.
- Reports retain six fields, preserve custom metrics, and agree with the recorded
  monitor/mode. Existing aggregate_runs/curves work without another schema.
- Actual detection example CLI: train epoch 1, resume to epoch 2, run-directory
  reload with custom names and native report reading passed. The local evidence is
  `artifacts/generic-training/latest.json`.
- All module API/docs/example/tutorial audits passed, including the new training API.
- Both new training notebooks ran their recipe cells twice in clean local kernels.
  The network dependency-installation cell was deliberately not executed; these
  runs use the checked-out source, not newly installed Colab/GPU code.

CUDA/FP16 execution was unavailable and skipped, not inferred from CPU success.
These random/synthetic fixtures are execution evidence, not model-quality results.
The trainer changes process RNG by design: do not run independent seeded training
sessions concurrently in one process. Exact persistent-worker, distributed or
cross-hardware reproducibility is outside its single-optimizer contract.

### Archived example activation state

The legacy `examples/training/torch_detection.py` is retained with
`EXAMPLE_ACTIVE=False`. Its CLI exits before optional Torch imports and its
train/main entry points do not invoke the trainer. Historical recipe execution
above predates this deactivation. The official training.torch.train API and
examples/training/train.py remain active.


## Active Faster R-CNN example: direct native COCO loading

The `examples.training.faster_rcnn` recipe was exercised locally on CPU using
the synthetic YOLO fixture converted with `mode="preserve"`. Seven focused
workflow/documentation tests passed. The native Faster R-CNN trained for one
epoch and resumed to epoch two at size 64, with finite losses (2.00304 and
1.90691). The tests checked xywh-to-xyxy conversion, empty background targets,
report loading, run-directory inference reload, preserved foreground names and
resize configuration, and managed prediction on one image. No custom Dataset
class or datasets.load() participates in this recipe.

This checks execution rather than convergence. GPU/AMP, the default size 320,
pretrained fine-tuning, and validation mAP were not exercised in this check.


## Training guide alignment: 13 backend groups

The twelve guides alongside Torchvision were reviewed against their current
recipe sources and native format/loader contracts. Each now identifies setup
and data, complete source, CLI/resume, weights, reload/reports and validation
limits. Configuration and checkpoint metadata are named dictionaries where
applicable, not a fabricated universal native-trainer argument.

The disabled combined Torch/Torchvision recipe remains disabled. The active
`examples.training.tiny_yolov2` recipe uses direct native CocoDetection loading
and training.torch.train, with separate model metadata. A local CPU run at
size 64 converted the synthetic YOLO fixture, trained epoch one, resumed to
epoch two, and reloaded the run for managed prediction. Losses were finite
(1.67009 and 1.36265); names, image size and four completed optimizer steps
were preserved. The corresponding Faster R-CNN integration also passed.

The other native backends were not newly trained in this documentation pass.
Code compilation, source-listing synchronization and guide-contract checks
are separate from historical T4 evidence and do not establish convergence.

The complete guide test suite passed (7 tests). After the final section
reordering, all 3 documentation-only tests passed again. The public API audit
passed all 16 modules with --skip-examples; unrelated backend examples were
not executed by that audit. Both native detection integration tests passed
separately as described above.


## Direct native training docs and CLI correction

This revision supersedes the preceding guide layout that displayed local
examples.training train() wrappers or example CLIs as training entry points.
Only Torch/Torchvision use training.torch.train. HF shows Trainer.train, the
Keras family shows compile/fit, and other backends retain their own training
APIs or upstream-provided commands. Native return values and reports.load are
separate. No repository example/diagnostic CLI is a library training CLI.
The explicit D-FINE dependency patch command remains a prerequisite rather
than a training CLI.

Seven guide tests passed, including Python compilation, native call checks and
rejection of custom train() wrappers/example CLI instructions. Both direct
Torch/Torchvision source snippets passed CPU training, full-state resume,
report and inference reload checks at size 64. The complete Keras snippet also
passed CPU native fit/resume with the Torch engine: optimizer iterations 2 to 4,
two report epochs, preserved names and managed inference after run reload.
These tests execute the source printed in docs, not its old recipe wrapper.
The initial Keras test attempt failed because the test configuration override
replaced the later output Path conversion; fixing the test to override only
initial configuration assignments produced the successful native run.

The all-module documentation audit passed for 16 modules with --skip-examples.
Other native backends were source/API reviewed and syntax checked, not newly
trained on GPU; their historical T4 evidence remains separate.


## Native loaders, independent Keras engines and Paddle Python entry

Official training snippets no longer import any examples namespace. HF now
uses native torchvision.datasets.CocoDetection for converted COCO data and
AutoImageProcessor/AutoModelForObjectDetection/Trainer directly. Its actual
collator and COCOeval callback passed CPU component tests for category-ID
remapping, unchanged annotations, empty targets, nonempty/empty predictions
and model-mode restoration. Fixed synthetic predictions yielded AP 0.5/0.0;
these are evaluator tests, not trained model accuracy. Full pinned HF training
and GPU were not repeated.

Keras, KerasCV, KerasHub and D-FINE provide separate self-contained Torch and
TensorFlow cells with backend selection before import. The plain Keras cells
both passed actual CPU native fit, resume and inference reload at size 64.
Optimizer iterations advanced from 2 to 4 and reports retained both epochs.
Native loss/targets/full-model state were retained; the AP callback now uses
public Klygo metrics.map_score with explicit threshold/NMS/clip/top processing,
rather than the old example-only reference COCO helper. This evaluator change
is documented explicitly and is not called reference COCOeval.

PaddleDetection now shows ppdet.engine.Trainer with native load_weights,
resume_weights and train(validate=True). These match release/2.8.1 source; the
new Python entry was compiled/API checked, not executed without the missing
PaddleDetection environment. KerasCV/Hub/D-FINE optional native fit was not
repeated in this revision. The public API docs audit passed all 16 modules with
--skip-examples. Historical T4 evidence remains separate.
