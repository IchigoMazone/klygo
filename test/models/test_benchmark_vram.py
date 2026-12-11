"""GPU placement identity and coordinator VRAM reporting."""

import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from klygo import files
from klygo.models import _benchmark_vram as vram


class TestBenchmarkVram(unittest.TestCase):
    def test_multigpu_map_records_distinct_cuda_devices_and_matches_uuid(self):
        gpu = Mock()
        gpu.is_initialized.return_value = True
        gpu.get_device_properties.side_effect = lambda index: SimpleNamespace(
            uuid=["GPU-second", "GPU-first"][index]
        )
        model = SimpleNamespace(
            model=SimpleNamespace(hf_device_map={
                "layer0": 0, "layer1": "cuda:1", "layer2": "cuda:1",
                "layer3": "cpu", "layer4": "disk",
            }),
        )
        before = {"first": (0, 21), "second": (1, 5), "unused": (2, 7)}
        after = {"first": (1, 24), "second": (0, 6), "unused": (2, 19)}
        with tempfile.TemporaryDirectory() as root:
            path = files.path(root) / vram.PLACEMENT_FILE
            with patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=gpu)}):
                vram._save_vram_devices(path, model)
            with patch.object(vram, "_gpu_memory", return_value=after):
                self.assertEqual(list(vram._vram_lines(before, path)), [
                    "VRAM cuda:0 | used before job: 5 MiB | used after worker exit: 6 MiB",
                    "VRAM cuda:1 | used before job: 21 MiB | used after worker exit: 24 MiB",
                ])

    def test_single_gpu_can_be_matched_when_backend_exposes_only_cuda_index(self):
        with tempfile.TemporaryDirectory() as root:
            path = files.path(root) / vram.PLACEMENT_FILE
            files.save(path, {"devices": {}, "indices": [0]}, verbose=False)
            with patch.object(vram, "_gpu_memory", return_value={"only": (0, 0)}):
                self.assertEqual(list(vram._vram_lines({"only": (0, 20)}, path)), [
                    "VRAM cuda:0 | used before job: 20 MiB | used after worker exit: 0 MiB",
                ])
