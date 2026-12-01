"""Ensure CUDA helpers are not exposed as top-level klygo modules."""

import importlib.util
import unittest

import klygo


class TestTorchCudaDelegation(unittest.TestCase):
    def test_cuda_is_not_a_top_level_klygo_module(self):
        self.assertNotIn("cuda", klygo.__all__)
        self.assertFalse(hasattr(klygo, "cuda"))
        self.assertIsNone(importlib.util.find_spec("klygo.cuda"))
        self.assertFalse(hasattr(klygo.utils, "is_cuda_available"))
        self.assertFalse(hasattr(klygo.utils, "get_gpu_name"))


if __name__ == "__main__":
    unittest.main()
