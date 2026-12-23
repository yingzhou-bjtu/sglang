from __future__ import annotations

import os
from dataclasses import replace
from functools import lru_cache
from urllib.parse import urlsplit

from sglang.multimodal_gen.test.server.testcase_configs import (
    T2V_PROMPT,
    DiffusionSamplingParams,
    DiffusionServerArgs,
    DiffusionTestCase,
    MULTI_FRAME_I2I_sampling_params,
    MULTI_IMAGE_TI2I_sampling_params,
    T2I_sampling_params,
    T2V_sampling_params,
    TI2I_sampling_params,
    TI2V_sampling_params,
)


@lru_cache(maxsize=None)
def hf_cached_model(repo_id: str) -> str:
    """Resolve an HF repo id to the local cache snapshot prepared on MUSA runners."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id, local_files_only=True)


# Offline runners serve the original fixtures over loopback to keep URL edits.
_asset_port = os.environ.get("SGLANG_MUSA_TEST_ASSET_PORT")
_asset_args = ["--allowed-media-domains", "127.0.0.1"] if _asset_port else []


def _url_inputs(params: DiffusionSamplingParams) -> DiffusionSamplingParams:
    if not _asset_port:
        return params
    base = f"http://127.0.0.1:{int(_asset_port)}"

    def local_url(url: str) -> str:
        return f"{base}/{urlsplit(url).path.rsplit('/', 1)[-1]}"

    if isinstance(params.image_path, str):
        return replace(params, image_path=local_url(params.image_path))
    return replace(params, image_path=[local_url(url) for url in params.image_path])


MUSA_TI2I_sampling_params = replace(
    TI2I_sampling_params,
    image_path="/hf-cache/hub/musa-test-assets/TI2I_Qwen_Image_Edit_Input.jpg",
)

ONE_GPU_MUSA_CASES: list[DiffusionTestCase] = [
    DiffusionTestCase(
        "qwen_image_t2i_musa",
        DiffusionServerArgs(
            model_path=hf_cached_model("Qwen/Qwen-Image"),
            modality="image",
        ),
        T2I_sampling_params,
        run_consistency_check=False,
    ),
    DiffusionTestCase(
        "wan2_1_t2v_1.3b_musa",
        DiffusionServerArgs(
            model_path=hf_cached_model("Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
            modality="video",
            custom_validator="video",
            # Server warmup caps videos at 17 frames, while this test's
            # one-second request resolves to 24. Reuse the first real request
            # shape for an unmeasured warmup so first-shape initialization
            # stays outside the denoising performance metrics.
            extras=["--warmup-mode", "request"],
        ),
        DiffusionSamplingParams(
            prompt=T2V_PROMPT,
        ),
        run_consistency_check=False,
    ),
]


NIGHTLY_1_GPU_MUSA_CASES: list[DiffusionTestCase] = [
    DiffusionTestCase(
        "zimage_image_t2i_musa",
        DiffusionServerArgs(
            model_path=hf_cached_model("Tongyi-MAI/Z-Image-Turbo"),
            modality="image",
        ),
        T2I_sampling_params,
        run_consistency_check=False,
    ),
    DiffusionTestCase(
        "qwen_image_layered_i2i_musa",
        DiffusionServerArgs(
            model_path=hf_cached_model("Qwen/Qwen-Image-Layered"),
            modality="image",
            extras=_asset_args,
        ),
        _url_inputs(MULTI_FRAME_I2I_sampling_params),
        run_consistency_check=False,
    ),
    DiffusionTestCase(
        "fast_hunyuan_video_musa",
        DiffusionServerArgs(
            model_path=hf_cached_model("FastVideo/FastHunyuan-diffusers"),
            modality="video",
            custom_validator="video",
        ),
        T2V_sampling_params,
        run_consistency_check=False,
    ),
    DiffusionTestCase(
        "qwen_image_2512_t2i_musa",
        DiffusionServerArgs(
            model_path=hf_cached_model("Qwen/Qwen-Image-2512"),
            modality="image",
        ),
        T2I_sampling_params,
        run_consistency_check=False,
    ),
    DiffusionTestCase(
        "qwen_image_edit_t2i_musa",
        DiffusionServerArgs(
            model_path=hf_cached_model("Qwen/Qwen-Image-Edit"),
            modality="image",
        ),
        MUSA_TI2I_sampling_params,
        run_consistency_check=False,
    ),
    DiffusionTestCase(
        "qwen_image_edit_2509_ti2i_musa",
        DiffusionServerArgs(
            model_path=hf_cached_model("Qwen/Qwen-Image-Edit-2509"),
            modality="image",
            extras=_asset_args,
        ),
        _url_inputs(MULTI_IMAGE_TI2I_sampling_params),
        run_consistency_check=False,
    ),
]


ONE_GPU_NIGHTLY_MUSA_CASES: list[DiffusionTestCase] = (
    ONE_GPU_MUSA_CASES + NIGHTLY_1_GPU_MUSA_CASES
)


TWO_GPU_MUSA_CASES: list[DiffusionTestCase] = [
    DiffusionTestCase(
        "wan2_1_i2v_14b_480P_2gpu_musa",
        DiffusionServerArgs(
            model_path=hf_cached_model("Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"),
            modality="video",
            custom_validator="video",
            num_gpus=2,
            extras=_asset_args,
        ),
        _url_inputs(TI2V_sampling_params),
        run_consistency_check=False,
    ),
]
