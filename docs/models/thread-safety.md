# Instance ownership and concurrency contract

Status: normative API policy. Backend acceptance is tracked separately in
[validation](thread-safety-validation.md). This policy does not certify every
native backend as thread-safe.

## Ownership

- Each inference thread owns its detector and native model instances. Multiple
  instances may run concurrently when their native backend supports it and
  resources permit it. Do not share mutable predictors, hooks, source iterators,
  video readers, or output directories between independent sessions.
- A detector supports one active inference session at a time. This includes
  configuration, preprocessing, model calls, postprocessing, iteration and
  cleanup. Raw, Native and Managed follow the same ownership rule.
- Create, use, consume and close a session in its owner thread by default.
  Transferring an instance between threads requires native backend support.
- Sharing an instance requires application-owned serialization around the whole
  session, including complete iterator consumption or close. A lock around only
  `predict()` is insufficient for lazy output. Serialization does not override
  backend thread affinity.
- Do not change prompt, metadata, weights, device, dtype, device_map or native
  predictor configuration while that instance has an active session. Do not tear
  down its resources until the session finishes.

Klygo does not provide a `thread_safe` flag, a universal cross-backend lock, or
an automatic overlap guard. Unsupported overlap may produce incorrect results
rather than an exception. Independent instances must not share mutable native
objects simply because their wrappers are different.

## Streams and failure handling

A stream remains active between yields until exhausted, explicitly closed, or
unwound after failure. Always close an abandoned iterator in its owner thread:

```python
stream = detector.predict(source, stream=True, verbose=False)
try:
    for frame in stream:
        consume(frame)
finally:
    stream.close()
```

For `predict(raw=True)`, the original native return object is preserved, including
iterator identity. Use that backend's cleanup API when available. Raw is not
wrapped to add scheduling or thread guarantees. Native and Managed preserve
Klygo source cleanup, exception propagation and failed-call state rollback.
Previous returned results retain independent metadata snapshots.

CPU decode/prefetch workers only prepare independent inputs. They do not invoke
or replicate the detector. `workers` and `prefetch` do not enable simultaneous
inference on one instance. Native synchronization and reader/queue cleanup remain
necessary even after shared-instance inference locks are removed.

## Shared resources and process configuration

Set backend environment variables, device visibility, framework thread counts,
logging handlers and warning policy before starting inference threads. Do not
concurrently reconfigure process globals or replace stdout/stderr. Explicit
`suppress_warnings()` is process-wide; model construction does not implicitly
change warning policy.

Cold publication of Klygo's COCO128 and TensorFlow zoo caches is serialized by
resource path across threads and processes. Locks recheck the cache after
acquisition. Persistent small lock files are coordination markers, not cached
models. Different cache paths remain independent. Upstream libraries retain
responsibility for their own download/cache behavior.

Benchmark Python stdout/stderr capture routes writes to the calling context;
unrelated threads retain their normal output. Native file-descriptor output is
isolated only inside owned worker processes. Child threads started by a native
library are not automatically associated with the parent's capture context.

Do not call global session clearing, allocator configuration, or RNG resets while
other instances are active in that process. CUDA cache clearing does not unload
live tensors. Shared GPU memory and native device-wide synchronization can still
cause contention, out-of-memory errors or distorted timing.

## Benchmark seed and cleanup policy

Benchmarks on a caller-owned live detector measure its existing state. They do
not reseed or rewind process-global RNG. Reports record the requested `seed`,
`seed_applied=False` and `seed_scope="caller_rng"`; repeated seeds do not promise
identical random draws on this path.

Owned benchmark worker processes apply the requested seed and record
`seed_applied=True`, `seed_scope="isolated_worker"`. This keeps deterministic
setup outside other live instances' process. Native deterministic-algorithm
limitations still apply. Worker cleanup releases only owned resources. Borrowed
models are not moved, unloaded or subjected to global session clearing.

Each benchmark run needs its own output directory. Resume is for a single run
owner; concurrent writers to one run directory are unsupported. Accelerator
benchmarks should run without competing workloads for meaningful timing.

## Implementation and acceptance requirements

Keep mutable model/prompt/configuration state instance- or session-local. Remove
locks and snapshot switching whose sole purpose is overlapping sessions on one
instance. Retain exception cleanup, native synchronization, immutable output
snapshots and locks around genuinely shared resources. Do not add public APIs
solely to conceal unsupported same-instance overlap.

Validate independent instances with different prompts and sources, and verify
actual labels/coordinates rather than only successful returns. Cover complete
consumption, early close, exceptions, reuse, and one session closing while another
continues. Test concurrent cold cache initialization, context log routing and
RNG isolation. Use bounded waits to expose deadlocks. Audit mutable module state.

Record CPU and GPU results separately for each backend. Mark unavailable native
acceptance as unverified, never infer it from mocked adapters or training tests.
Before/after measurements must identify data, warmup, repetitions, synchronization
and memory scope. Removing a lock alone is not evidence of an inference speedup.
