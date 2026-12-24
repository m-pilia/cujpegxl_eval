# Copyright (c) 2026 Martino Pilia
# SPDX-License-Identifier: BSD-3-Clause

"""The names of machines and codecs in tables and figures."""

from __future__ import annotations

import run_configuration as rc

MACHINES = {rc.GTX_1080_TI: "GTX 1080 Ti", rc.RTX_5060: "RTX 5060 Laptop",
            rc.ORIN: "Jetson Orin Nano"}
_CODECS = {"nvjpeg": "nvJPEG", "nvjpeg2000": "nvJPEG2000", "nvenc-hevc": "NVENC HEVC",
           "nvenc-av1": "NVENC AV1"}
INPUTS = {"clic": "CLIC", "jpeg_ai": "JPEG AI",
          "jpeg_ai_without_adobe_rgb": "JPEG AI without Adobe RGB", "clic_rgb": "CLIC, RGB input",
          "uvg_v": "UVG sequences"}
METRICS = {"ssimulacra2": "SSIMULACRA2", "butteraugli": "Butteraugli", "ms_ssim": "MS-SSIM",
           "psnr": "PSNR", "psnr_y": "PSNR-Y"}


def codec(curve: str) -> str:
    name, _, settings = curve.partition(" ")
    settings = settings.replace("aq", "AQ (compression only)")
    return " ".join(part for part in (_CODECS.get(name, name), settings) if part)
