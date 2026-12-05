# Detection vocabulary refactor

Reference: `1555c4df506c35ce08bcc81671f85df488d5a435` on
`improvements_and_optimization`. See the [vocabulary contract](execution/README.md#prompt-and-vocabulary-contract)
and [benchmark coverage](api/benchmark.md#vocabulary-and-native-stream-coverage).

## Wrapper audit

| Wrapper | Vocabulary | Source / preserved IDs |
| --- | --- | --- |
| YOLODetect | Closed | Native names, native class filter |
| YOLOWorldDetect | Prompt-defined | Ordered prompt; actual checkpoint defaults captured in metadata |
| GroundingDinoDetect | Prompt-defined | GroundingPrompt and processor text labels |
| Florence2Detect | Generated | TaskPrompt; session-local first appearance |
| LocateAnythingDetect | Prompt-defined | One response per ordered prompt label |
| RFDETRDetect | Closed | Native class_names; sparse COCO category IDs where applicable |
| SuperGradientsYOLONASDetect | Closed | Native _class_names |
| FasterRCNNDetect | Closed | Weight categories; reserved background/N/A slots omitted without renumbering |
| Detectron2FasterRCNNDetect | Closed | MetadataCatalog thing_classes / model indices |
| MMDetRTMDetDetect | Closed | Native dataset_meta classes |
| PaddlePPYOLOEDetect | Closed | COCO model index order |
| TensorFlowSSDMobileNetV2Detect | Closed | Sparse COCO category IDs and existing label_offset |
| DFineDetect | Closed | COCO model index order |
| KerasHubRetinaNetDetect | Closed | Sparse COCO category IDs |
| KerasCVYOLOV8Detect | Closed | PASCAL VOC model index order |
| KerasTinyYOLOV2Detect | Closed | PASCAL VOC model index order |
| TorchTinyYOLOV2Detect | Closed | PASCAL VOC model index order |

All wrappers retain their native payload conversion/processor boundaries. Model
names are fixed or empty; no duplicate original_names attributes remain. Raw
benchmark adapters use local mappings too. Managed results expose only
actually detected classes; IDs remain native, prompt-ordered or session-stable. Ordinary manually built
annotations/datasets retain their existing active-name mutation semantics.

## Executed comparison and limits

The same lightweight FakeYOLO checkpoint fixture, prompt `dog/cat`, 32 input
frames, batch 1, no warmup and one full consumption were run against the actual
reference and refactored source. The reference called set_classes **64** times;
the refactored source called it **1** time. Fixture wall times were approximately
0.01685 and 0.01691 seconds respectively. The fixture has no real text encoder;
these numbers do not establish an inference speedup.

No local YOLO-World pretrained checkpoint or CUDA execution was available for a
matched real-model/GPU comparison. The reported 256-second run has not been
reproduced or attributed to one stage. Tests cover independent native predictor
locks, early close, failure recovery, interleaved/concurrent calls, immutable
previous snapshots, sparse IDs, empty results, packed output and configuration
isolation. Native lazy wrappers preserve yielded backend objects; their iterator
is guarded so native state remains valid during actual inference.

## Previous refactor validation (d5d9b3e)

- Full available repository suite: `python -B -m unittest discover -s test -t . -q`:
  878 tests, 34 environment/data opt-in skips, no failures. Skipped capabilities
  include CuPy/CUDA, unavailable symlinks, COCO15 artifacts and optional local checkpoints.
- Final vocabulary/raw-adapter edge suite after the custom-default guard: 15 tests passed.
- Public API/documentation audit across all modules passed (example execution disabled).
- Updated benchmark notebook executed twice in separate clean local kernels;
  Colab itself was not executed.
- Cached pretrained TensorFlow SSD MobileNet V2: native dictionary preserved,
  one real COCO image, 100 detections, fixed 80-class model vocabulary retained,
  native/managed/benchmark calls succeeded on CPU. One measured prepared-input
  benchmark iteration was 1078.84 ms; this is a smoke measurement, not a statistical
  performance comparison. No checkpoint download was needed.

## Active output names update

Frame names now contains only labels present in that frame. Collection names is
the union of detected labels (consumed frames so far for a stream). Empty outputs
return {}. Native, prompt-ordered and generated-session IDs are not renumbered.
Full-vocabulary container branches have been removed; fixed model names remains
the decoding lookup and generated session state remains local to predict.

Validation: 879 repository tests, 34 environment/data skips, no failures; updated
benchmark notebook executed twice from clean local kernels. The focused names
suite passed 67 tests. Benchmark validation snapshots frame names once per frame.
