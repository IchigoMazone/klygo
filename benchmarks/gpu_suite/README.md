# Six-mode Colab GPU suite

For a hardware comparison, follow [the other-GPU guide](OTHER_GPUS.md). It covers
commit/environment/input pinning, single-device selection, the complete matrix,
raw file export and an example methodology paragraph. Use
`raw_statistics.py bundle.json --output artifacts/benchmarks/statistics` for
repeat-level dispersion and paired overhead when the full bundle is available.

## Current inference contract

The current runner uses predict(raw=True), predict(native=True) and Managed on
one detector instance. Raw bypasses only the base Media pipeline; forward hooks
remain active. Native now uses the shared Media batching/streaming pipeline for
all wrappers. Raw upstream source streaming remains specific to supported YOLO
sources. Video Raw with a different native decode batch is recorded N/A rather
than compared with a different workload.

Native streaming delivers payload batches; Managed delivers Detection frames.
The report labels the delivery unit and first_output_host_ms. Conversion for
parity uses the existing representative benchmark adapters after timing. Missing
confidence receives score 1.0 only in evaluation copies. Historical results below
used earlier mode definitions and cannot be treated as current-mode measurements.
See [mode migration](../../docs/models/inference-modes.md).

## Recorded NVIDIA L4 results (2026-11-11)

- **Post-optimization (`7729cb7`)**: The [optimized L4 rerun](colab_l4_optimized_2026_11_11/README.md)
  matches the 33-configuration, 172-case, 1,204-pass protocol on the same physical L4 GPU,
  cutting `managed` image overhead to `-4.5%–9.3%` (`+30.6%–68.7%` YOLO managed FPS) and
  reducing `native-stream` video TTFF from `1.1–1.7 s` to `23.6–53.0 ms` (`100%` parity PASS, `600s` stability PASS).
- **Baseline (`8b87298`)**: The [baseline L4 rerun](colab_l4_complete_2026_11_11/README.md)
  contains 33 configurations, 172 supported cases and 1,204 individual measured passes
  (controlled 25-config matrix, 600s stability probe, and `people`/`cars` real-video
  extensions). All parity checks pass and all archive manifests are verified.

## Recorded Tesla T4 results

The [complete rerun and original raw evidence](colab_t4_complete_2026_11_10/README.md)
contains 33 configurations, 172 supported cases and 1,204 individual measured
passes, including two real-video datasets. All selected parity flags pass;
archive SHA-256 values and every manifest entry were verified on recovery.


The [2026-11-10 Colab import](colab_t4_2026_11_10/README.md) records 25 selected
configurations, 124 supported cases and seven repeats per case, with all printed
parity flags passing. It includes the executed notebook, rounded FPS summaries,
a separate routing control check and complete 601.77-second stability telemetry.
The large matrix bundle was hidden in the saved Colab output; individual matrix
timings and latency/telemetry records are unavailable in this import. See the
report's evidence section before interpreting the results.

The companion [descriptive statistics](colab_t4_2026_11_10/STATISTICS.md)
report same-configuration overhead, throughput retention, batch scaling and the
observed stability distribution. Matrix confidence intervals remain unavailable
until individual timing samples are recovered or measured again.

## Preserve a complete run as files

Export the selected raw JSON reports explicitly; keep failed attempts separate.
This avoids the large HTML-output limit that affected the historical notebook.

```bash
PYTHONPATH=. python benchmarks/gpu_suite/export_bundle.py \
  --report artifacts/benchmarks/six-mode/images-b1/yolo.json \
  --stability artifacts/benchmarks/six-mode/stability.json \
  --expected-repeats 7 \
  --output artifacts/benchmarks/six-mode-results.zip
```

Repeat `--report` for every selected configuration. Use `--failed-report` for
unselected failed attempts. Omit `--stability` if no stability run was performed.
The exporter rejects incomplete repeats, inconsistent FPS/median/parity records,
duplicate configurations and missing explicit mode statuses. An actual parity
failure is preserved as FAIL rather than hidden or changed. It writes the full
bundle, the detailed Markdown report and a SHA256 manifest inside a new ZIP.
Validation checks structure and internal consistency; it cannot prove that a
measurement was performed correctly. It cannot turn the historical rounded
summary into raw evidence.

Download the ZIP directly in Colab after export:

```python
from google.colab import files as colab_files
colab_files.download("/content/klygo-six-mode/artifacts/benchmarks/six-mode-results.zip")
```

Recompute the historical descriptive report without a GPU:

```bash
PYTHONPATH=. python benchmarks/gpu_suite/statistics_report.py \
  --summary benchmarks/gpu_suite/colab_t4_2026_11_10/summary.json \
  --stability benchmarks/gpu_suite/colab_t4_2026_11_10/stability.json \
  --output artifacts/benchmarks/colab_t4_statistics
```

The suite measures registered YOLOv8n, YOLO11n, YOLO26n, YOLO-World v2 small,
Grounding DINO tiny/base, Faster R-CNN MobileNetV3 FPN and LocateAnything-3B,
plus the existing KerasHub D-FINE Nano integration. Nano/small representatives
cover the registry families; this is not every possible YOLO checkpoint size.

The current runner reports six rows: raw non-stream/source-stream, Native
non-stream/stream, and Managed non-stream/stream. Raw source-stream is N/A when
the upstream workflow does not support it. Native stream uses the shared Media
pipeline for every wrapper and yields one original forward payload per batch.
Native video supports the requested batch size subject to the backend signature;
it has no general batch-one restriction. Historical reports used the earlier
Native definition described in their pinned source revisions.

## Protocol

- Isolated model subprocesses; CUDA required unless CPU is explicitly requested.
- FP32 for detector families; LocateAnything uses FP16, one `person` query,
  `generation_mode=fast`, `max_new_tokens=512`, deterministic sampling disabled.
- Same weights, prompts, thresholds and effective inference batch across paths.
- One complete warmup per mode and seven measured repeats in alternating order.
- CUDA synchronization around each complete timed pass. Output conversion and
  parity checks occur after timing. First-frame and interval timestamps in those
  passes are host delivery observations, not isolated kernel timings.
- A separate latency diagnostic synchronizes at each result and reports P50,
  P95/P99 delivery intervals and pack-call latency. Non-stream/batched delivery
  has bursts; zero-length intervals do not imply zero inference latency.
- Throughput passes retain yielded results for untimed comparison. Their memory
  peaks include result retention; bounded streaming memory is checked separately
  by the non-retaining ten-minute stability probe.
- Sampled RSS/CPU and optional NVML utilization, power, clocks and temperature;
  Torch allocated/reserved VRAM peaks. Sampling cannot capture arbitrarily short
  peaks. NVML utilization is a device-window statistic, not exact per-call work.
- Numeric parity checks compare per-frame labels/counts and coordinates/scores
  with tolerances 0.01 pixel and 0.0001. Mismatches and errors remain in reports.
- Package versions, exact commit, runner hash, load time and input digest saved.

## Workloads

`images` uses predecoded 640x480 PIL packs with equal effective batch (one or
four images) in every supported path. Each timed pass repeats the pack eight
times. Decode is excluded in all paths. These short API-pack measurements expose
input handling and output overhead; they are not long-video throughput results.

`video` uses a controlled 120-frame 1280x720 moving bus clip, encoded as H.264
through Klygo media helpers. It includes decoding and source loading, and applies
to the Ultralytics models that own a real source decoder. It is not varied
production footage, webcam capture or a long stability qualification.

```bash
PYTHONPATH=. python benchmarks/gpu_suite/run.py --model yolo --batch 1 \
  --repeats 7 --output artifacts/benchmarks/six-mode/images-b1
PYTHONPATH=. python benchmarks/gpu_suite/run.py --model yolo --profile video \
  --video-frames 120 --batch 1 --repeats 7 \
  --output artifacts/benchmarks/six-mode/video-b1
```

LocateAnything requires the explicit `--allow-remote-code` flag and the pinned
official NVIDIA checkpoint. The image profile uses `--iterations` packs per
repeat (default eight), including LocateAnything. For a shorter autoregressive
smoke run, explicitly pass `--iterations 1` to `run.py`; the release orchestrator
does not forward an iterations option. A failed load,
truncated output or OOM is recorded as an error rather than fabricated FPS.

Runtime outputs belong under `artifacts/benchmarks/`. Published measured reports
are deliberately versioned only when requested; weights and generated inputs
are never committed. See [the benchmark criteria](../../docs/models/BENCHMARK_CRITERIA.md).

## D-FINE registry integration and corrected reference

The current D-FINE case uses `models.load("dfine_nano_coco")` and COCO class
names. Both paths execute native preprocessing, forward, and decoding once;
boxes are restored from the preset's center crop to original-image pixels.
The former harness resized before preprocessing and decoded against original
input dimensions, bypassing the native crop geometry. Historical D-FINE timings
and parity therefore use a different protocol: rerun compared revisions with
this corrected reference rather than directly claiming a speedup over them.
The raw reference calls the native stages independently of the Klygo wrapper.


## Comprehensive release suite

Use `evaluate_release.py` for the combined metrics, outputs/postprocessing,
mining, dataset/media, optional inference, scaling, charts, and report workflow.
The repository skill's `scripts/run_benchmark.py` delegates to this file rather
than maintaining a second implementation. Consult
[the repository skill](../../.agents/skills/klygo-multi-gpu-benchmark/SKILL.md)
for current CLI recipes and validation rules.

The synthetic mining fixture contains annotations without image sources.
Its current scoring weights are `rarity=0.5`, `coverage=0.3`, `boxes=0.2`,
recorded in `score_weights`; weighted selection includes recomputing these
scores, recorded in `select_includes_scoring`. Quality scoring remains in the
disk-backed benchmark. Do not directly compare these synthetic scoring times
with historical results whose scoring protocol is unrecorded.


### Isolated Locate execution and finalization

The release CLI supports `--locate-isolated`, `--locate-python`,
`--locate-venv`, `--locate-auto-fix` / `--no-locate-auto-fix`, and
`--locate-retries` (default two). Preflight and known dependency repairs operate
in a managed venv outside the report tree; the main/supplied environment is not
modified. Preserve `locate_runtime/` logs and raw attempts.

`--require-locate-results` includes Locate and blocks combined charts/report/ZIP
until all requested precisions have complete, parity-passing measurements. Any
explicitly requested Locate model is also gated. On failure, inspect
`completion.json` and `summary.partial.json`. Retry with `--locate-only` in the
same output directory to merge repaired Locate measurements with existing models
and scaling results, using the saved `run_config.json` contract. Recovery requires
the same inference-engine hash and comparable hardware/software; summary-only
historical folders without configuration/raw provenance require a fresh run.
The source report directory cannot contain the managed venv or the final ZIP.
