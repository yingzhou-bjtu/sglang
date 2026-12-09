"""MUSA JIT builds must activate TorchADA's CUDA compatibility headers."""

import unittest
from unittest.mock import patch

from sglang.kernels.jit.utils.compile import toolchain
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMusaJitToolchain(CustomTestCase):
    def test_musa_device_flags_force_cuda_compat_headers(self):
        with (
            patch.object(toolchain, "is_hip_runtime", return_value=False),
            patch.object(toolchain, "is_musa_runtime", return_value=True),
        ):
            flags = toolchain.base_cuda_flags()

        forced_headers = [
            flags[index + 1]
            for index, flag in enumerate(flags[:-1])
            if flag == "-include"
        ]
        self.assertEqual(
            forced_headers,
            ["cuda.h", "cuda_bf16.h", "cuda_fp8.h", "cuda_runtime.h"],
        )
        self.assertNotIn("cuda_fp16.h", flags)

    def test_non_musa_device_flags_do_not_force_compat_headers(self):
        with (
            patch.object(toolchain, "is_hip_runtime", return_value=False),
            patch.object(toolchain, "is_musa_runtime", return_value=False),
        ):
            flags = toolchain.base_cuda_flags()

        self.assertEqual(flags, ["-Xcompiler", "-fPIC"])


if __name__ == "__main__":
    unittest.main()
