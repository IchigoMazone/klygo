# Changelog

## Unreleased

- Resolve `models.load(..., weights=run_directory)` to native best/last checkpoints, training configs and recorded class metadata; reject ambiguous runs.

- Add predict(raw=True): preserve the exact source and forward payload while
  bypassing only the base Media pipeline. Forward hooks remain active.
- Move Native onto Managed's batching, scheduling and streaming pipeline. Native
  preserves payloads per batch; migrate old Media-bypass calls to raw=True.
- Update compatibility/representative/GPU benchmark modes and evaluation scopes.
- Provide an explicit checksum-verified KerasHub D-FINE background-training patch.

- Define instance-owned inference sessions; remove shared-instance prediction locks,
  isolate benchmark capture/RNG behavior and coordinate shared cold caches.
- Replace obsolete refactor/combined training notes with complete backend guides,
  checkpoint layouts, native CLI boundaries and synchronized recipe sources.
- Standardize HF final exports as `export/` and expose existing training recipe
  batch/size/seed/worker controls through their CLIs.
- Add lazy `training.torch.train` for caller-owned Torch models/loaders, custom
  steps, native optimizer/AMP/scheduler resume and monitor-consistent reports.
- Delegate the existing Torch detection recipe to the generic trainer.
