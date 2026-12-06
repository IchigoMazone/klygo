"""Best-effort sampled process RAM and native allocator memory, without resetting counters."""

import sys
import threading


class Resources:
    def __init__(self, runtime_backend, interval=0.02):
        self.backend, self.interval = runtime_backend, interval
        self.stop = threading.Event()
        self.peak_ram, self.peak_gpu = None, None
        self.cpu = []
        self.process = None
        try:
            import psutil

            self.process = psutil.Process()
            self.process.cpu_percent(None)
        except ImportError:
            pass
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self):
        if self.process is not None:
            ram = self.process.memory_info().rss
            self.peak_ram = max(self.peak_ram or 0, ram)
            self.cpu.append(self.process.cpu_percent(None))
        gpu = None
        if self.backend in {"torch", "keras-torch"}:
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_initialized():
                gpu = sum(
                    torch.cuda.memory_allocated(i)
                    for i in range(torch.cuda.device_count())
                )
        elif self.backend in {"tensorflow", "keras-tensorflow"}:
            tf = sys.modules.get("tensorflow")
            if tf is not None:
                devices = tf.config.list_logical_devices("GPU")
                if devices:
                    gpu = sum(
                        tf.config.experimental.get_memory_info(
                            d.name.split("device:")[-1]
                        )["current"]
                        for d in devices
                    )
        elif self.backend == "paddle":
            paddle = sys.modules.get("paddle")
            callback = getattr(
                getattr(getattr(paddle, "device", None), "cuda", None),
                "memory_allocated",
                None,
            )
            if callable(callback) and paddle.device.is_compiled_with_cuda():
                gpu = callback()
        if gpu is not None:
            self.peak_gpu = max(self.peak_gpu or 0, int(gpu))

    def _loop(self):
        while not self.stop.wait(self.interval):
            try:
                self._sample()
            except (RuntimeError, ValueError, AttributeError):
                # Optional allocator telemetry cannot turn valid inference into failure.
                pass

    def __enter__(self):
        try:
            self._sample()
        except (RuntimeError, ValueError, AttributeError):
            pass
        self.thread.start()
        return self

    def __exit__(self, *error):
        self.stop.set()
        self.thread.join(timeout=2)
        try:
            self._sample()
        except (RuntimeError, ValueError, AttributeError):
            pass

    def report(self):
        return {
            "peak_rss_bytes": self.peak_ram,
            "peak_native_allocator_bytes": self.peak_gpu,
            "cpu_percent_mean": sum(self.cpu) / len(self.cpu) if self.cpu else None,
            "sampling_interval_seconds": self.interval,
            "scope": "sampled process RSS and supported native allocator; includes dataset/adapter context; null means unavailable",
        }
