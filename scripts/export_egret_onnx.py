#!/usr/bin/env python3
"""Reproducible ONNX export, Conv-INT8 quantization, and 31-page parity gate for egret-medium.

Downloads official Apache-2.0 weights pinned by HuggingFace commit SHA for:
- IBM `docling-project/docling-layout-egret-medium` (`DFineForObjectDetection`)
- Baidu `PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx` (`inference.onnx`)

Exports `docling-layout-egret-medium` to static opset-17 FP32 ONNX
(`pixel_values: float32[1, 3, 640, 640]` -> `logits: float32[1, 300, 17]`,
`pred_boxes: float32[1, 300, 4]`), builds a static QDQ Conv-INT8 candidate calibrated on
16 representative pages from `samples/` + `tests/fixtures/` (keeping transformer
encoder/decoder/head `MatMul` ops in FP32), evaluates both FP32 and INT8 on the
31-page parity corpus from Spec Section 5.1, measures pinned 2-vCPU latency, selects the
winning `docling_layout_egret_medium.onnx`, and writes `SHA256SUMS.txt`,
`APACHE-2.0-LICENSE.txt`, and `NOTICE.txt` into the staging directory.

Usage (from a dev venv containing torch, transformers, huggingface-hub, onnx,
onnxscript, onnxruntime, pypdfium2, opencv-python-headless, pillow):
    python scripts/export_egret_onnx.py --output-dir /tmp/layout_models_v1_stage
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import pypdfium2 as pdfium
import torch
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from PIL import Image, ImageOps
from transformers import DFineForObjectDetection

REPO_ROOT = Path(__file__).resolve().parent.parent
LAYOUT_E2E_MANIFEST = REPO_ROOT / "tests" / "fixtures" / "layout_e2e" / "manifest.json"

EGRET_REPO_ID = "docling-project/docling-layout-egret-medium"
EGRET_REVISION = "77ede7cc7bed96d853c58f319734803d6ea2ea5c"
EGRET_INPUT_SIZE = 640
EGRET_NUM_QUERIES = 300
EGRET_NUM_CLASSES = 17
EGRET_TABLE_CLASS_ID = 8
EGRET_SCORE_THRESHOLD = 0.45
EGRET_NMS_IOU_THRESHOLD = 0.65

DOC_ORI_REPO_ID = "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx"
DOC_ORI_REVISION = "7330ab7039123e46af2dc03154b9969aa412c61d"
DOC_ORI_FILENAME = "inference.onnx"
DOC_ORI_EXPECTED_SHA256 = "af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92"
DOC_ORI_CONFIDENCE_THRESHOLD = 0.70

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

PARITY_REQUIRED_PAGES = 31
MAX_MEAN_IOU_DELTA = 0.02
PDF_RENDER_DPI = 200
MAX_IMAGE_DIM = 3200

APACHE_2_0_LICENSE = """\
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""


@dataclass(frozen=True, slots=True)
class CorpusPageSpec:
    """One evaluation or calibration page from the repository fixtures."""

    case_id: str
    rel_path: str
    page_number: int
    expected_tables: int
    group: str
    apply_ori_deskew: bool = False


@dataclass(frozen=True, slots=True)
class DetectedBox:
    """Single post-processed layout detection in original page pixel coordinates."""

    class_id: int
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True, slots=True)
class PageParityResult:
    """Per-page FP32 vs. INT8 comparison on the 31-page parity corpus."""

    index: int
    case_id: str
    group: str
    expected_tables: int
    fp32_tables: int
    int8_tables: int
    fp32_pass: bool
    int8_pass: bool
    mean_iou: float
    min_fp32_score: float | None
    min_int8_score: float | None


# 16 representative pages across samples/, feature_e2e/, scanned_scenarios/, and layout_e2e/.
CALIBRATION_SPECS: tuple[CorpusPageSpec, ...] = (
    CorpusPageSpec("cal_foo", "samples/foo.pdf", 1, 1, "samples", False),
    CorpusPageSpec("cal_foo_scanned", "samples/foo_scanned.pdf", 1, 1, "samples", True),
    CorpusPageSpec("cal_multiple_tables", "samples/multiple_tables.pdf", 1, 2, "samples", False),
    CorpusPageSpec(
        "cal_background_checks", "samples/background_checks.pdf", 1, 1, "samples", False
    ),
    CorpusPageSpec(
        "cal_lab_p1",
        "tests/fixtures/feature_e2e/lab_report_photos_charts_tables.pdf",
        1,
        0,
        "lab_report",
        False,
    ),
    CorpusPageSpec(
        "cal_lab_p2",
        "tests/fixtures/feature_e2e/lab_report_photos_charts_tables.pdf",
        2,
        2,
        "lab_report",
        False,
    ),
    CorpusPageSpec(
        "cal_lab_p3",
        "tests/fixtures/feature_e2e/lab_report_photos_charts_tables.pdf",
        3,
        0,
        "lab_report",
        False,
    ),
    CorpusPageSpec(
        "cal_prose_ru",
        "tests/fixtures/scanned_scenarios/prose_only_no_tables_russian.pdf",
        1,
        0,
        "scanned_scenarios",
        True,
    ),
    CorpusPageSpec(
        "cal_borderless_en",
        "tests/fixtures/scanned_scenarios/borderless_whitespace_english.pdf",
        1,
        1,
        "scanned_scenarios",
        True,
    ),
    CorpusPageSpec(
        "cal_arabic_rtl",
        "tests/fixtures/scanned_scenarios/arabic_rtl_steep_skew_noisy_invoice.pdf",
        1,
        1,
        "scanned_scenarios",
        True,
    ),
    CorpusPageSpec(
        "cal_faded_ko",
        "tests/fixtures/scanned_scenarios/faded_photocopy_korean.pdf",
        1,
        1,
        "scanned_scenarios",
        True,
    ),
    CorpusPageSpec(
        "cal_camera",
        "tests/fixtures/feature_e2e/oversized_camera_table.jpg",
        1,
        1,
        "feature_e2e",
        True,
    ),
    CorpusPageSpec(
        "cal_degraded",
        "tests/fixtures/feature_e2e/degraded_low_conf_scan.pdf",
        1,
        1,
        "feature_e2e",
        True,
    ),
    CorpusPageSpec(
        "cal_hard_01_prose",
        "tests/fixtures/layout_e2e/hard_01_two_col_prose.png",
        1,
        0,
        "layout_e2e",
        False,
    ),
    CorpusPageSpec(
        "cal_hard_03_booktabs",
        "tests/fixtures/layout_e2e/hard_03_booktabs_financial.png",
        1,
        1,
        "layout_e2e",
        False,
    ),
    CorpusPageSpec(
        "cal_hard_06_photo_kv",
        "tests/fixtures/layout_e2e/hard_06_photo_and_small_kv_table.png",
        1,
        1,
        "layout_e2e",
        False,
    ),
)


def build_parity_corpus_specs() -> list[CorpusPageSpec]:
    """Build the exact 31-page parity corpus specified in Spec Section 5.1."""
    specs: list[CorpusPageSpec] = [
        # 6 golden samples
        CorpusPageSpec("samples/foo.pdf#p1", "samples/foo.pdf", 1, 1, "samples", False),
        CorpusPageSpec(
            "samples/foo_scanned.pdf#p1", "samples/foo_scanned.pdf", 1, 1, "samples", True
        ),
        CorpusPageSpec(
            "samples/multiple_tables.pdf#p1",
            "samples/multiple_tables.pdf",
            1,
            2,
            "samples",
            False,
        ),
        CorpusPageSpec(
            "samples/twotables_1.pdf#p1", "samples/twotables_1.pdf", 1, 2, "samples", False
        ),
        CorpusPageSpec(
            "samples/warn_report.pdf#p1", "samples/warn_report.pdf", 1, 1, "samples", False
        ),
        CorpusPageSpec(
            "samples/background_checks.pdf#p1",
            "samples/background_checks.pdf",
            1,
            1,
            "samples",
            False,
        ),
        # 4 hybrid lab report pages
        CorpusPageSpec(
            "lab_report#p1",
            "tests/fixtures/feature_e2e/lab_report_photos_charts_tables.pdf",
            1,
            0,
            "lab_report",
            False,
        ),
        CorpusPageSpec(
            "lab_report#p2",
            "tests/fixtures/feature_e2e/lab_report_photos_charts_tables.pdf",
            2,
            2,
            "lab_report",
            False,
        ),
        CorpusPageSpec(
            "lab_report#p3",
            "tests/fixtures/feature_e2e/lab_report_photos_charts_tables.pdf",
            3,
            0,
            "lab_report",
            False,
        ),
        CorpusPageSpec(
            "lab_report#p4",
            "tests/fixtures/feature_e2e/lab_report_photos_charts_tables.pdf",
            4,
            1,
            "lab_report",
            False,
        ),
        # 6 multilingual scanned scenarios
        CorpusPageSpec(
            "prose_only_russian#p1",
            "tests/fixtures/scanned_scenarios/prose_only_no_tables_russian.pdf",
            1,
            0,
            "scanned_scenarios",
            True,
        ),
        CorpusPageSpec(
            "borderless_whitespace_en#p1",
            "tests/fixtures/scanned_scenarios/borderless_whitespace_english.pdf",
            1,
            1,
            "scanned_scenarios",
            True,
        ),
        CorpusPageSpec(
            "two_tables_german#p1",
            "tests/fixtures/scanned_scenarios/two_tables_same_page_german.pdf",
            1,
            2,
            "scanned_scenarios",
            True,
        ),
        CorpusPageSpec(
            "bilingual_hebrew_invoice#p1",
            "tests/fixtures/scanned_scenarios/bilingual_hebrew_english_tech_invoice.pdf",
            1,
            1,
            "scanned_scenarios",
            True,
        ),
        CorpusPageSpec(
            "arabic_rtl_steep_skew#p1",
            "tests/fixtures/scanned_scenarios/arabic_rtl_steep_skew_noisy_invoice.pdf",
            1,
            1,
            "scanned_scenarios",
            True,
        ),
        CorpusPageSpec(
            "faded_photocopy_korean#p1",
            "tests/fixtures/scanned_scenarios/faded_photocopy_korean.pdf",
            1,
            1,
            "scanned_scenarios",
            True,
        ),
        # 8 rotated / camera / degraded scans (upright & deskewed post-doc_ori)
        CorpusPageSpec(
            "rotated_90_cw_scan#p1",
            "tests/fixtures/feature_e2e/rotated_90_cw_scan.pdf",
            1,
            1,
            "feature_e2e",
            True,
        ),
        CorpusPageSpec(
            "rotated_180_upside_down#p1",
            "tests/fixtures/feature_e2e/rotated_180_upside_down_scan.pdf",
            1,
            1,
            "feature_e2e",
            True,
        ),
        CorpusPageSpec(
            "rotated_270_ccw_scan#p1",
            "tests/fixtures/feature_e2e/rotated_270_ccw_scan.pdf",
            1,
            1,
            "feature_e2e",
            True,
        ),
        CorpusPageSpec(
            "flipped_180_steep_skew#p1",
            "tests/fixtures/feature_e2e/flipped_180_steep_skew_scan.pdf",
            1,
            1,
            "feature_e2e",
            True,
        ),
        CorpusPageSpec(
            "rotated_90_booktabs_skew#p1",
            "tests/fixtures/feature_e2e/rotated_90_booktabs_steep_skew_scan.pdf",
            1,
            1,
            "feature_e2e",
            True,
        ),
        CorpusPageSpec(
            "oversized_camera_table#p1",
            "tests/fixtures/feature_e2e/oversized_camera_table.jpg",
            1,
            1,
            "feature_e2e",
            True,
        ),
        CorpusPageSpec(
            "degraded_low_conf_scan#p1",
            "tests/fixtures/feature_e2e/degraded_low_conf_scan.pdf",
            1,
            1,
            "feature_e2e",
            True,
        ),
        CorpusPageSpec(
            "sparse_faded_cells_scan#p1",
            "tests/fixtures/feature_e2e/sparse_faded_cells_scan.pdf",
            1,
            1,
            "feature_e2e",
            True,
        ),
    ]

    # 7 static hard-case fixtures from tests/fixtures/layout_e2e/manifest.json
    manifest_items = json.loads(LAYOUT_E2E_MANIFEST.read_text(encoding="utf-8"))
    for entry in manifest_items:
        specs.append(
            CorpusPageSpec(
                case_id=str(entry["name"]),
                rel_path=f"tests/fixtures/layout_e2e/{entry['file']}",
                page_number=1,
                expected_tables=len(entry["expected_tables"]),
                group="layout_e2e",
                apply_ori_deskew=False,
            )
        )

    if len(specs) != PARITY_REQUIRED_PAGES:
        raise RuntimeError(
            f"Expected {PARITY_REQUIRED_PAGES} parity corpus pages, built {len(specs)}"
        )
    return specs


class EgretOnnxWrapper(torch.nn.Module):
    """Thin wrapper exposing `(logits, pred_boxes)` tuple outputs for ONNX export."""

    def __init__(self, model: DFineForObjectDetection) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.model(pixel_values=pixel_values, return_dict=True)
        return outputs.logits, outputs.pred_boxes


class EgretCalibrationReader(CalibrationDataReader):
    """ONNX Runtime CalibrationDataReader yielding preprocessed `pixel_values` tensors."""

    def __init__(self, tensors: list[np.ndarray]) -> None:
        self._iter = iter([{"pixel_values": tensor} for tensor in tensors])

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _estimate_skew_angle(gray: np.ndarray, *, max_angle: float = 15.0) -> float:
    """Estimate small scan tilt angle in degrees via probabilistic Hough line detection."""
    h, w = gray.shape[:2]
    if h < 50 or w < 50:
        return 0.0
    max_dim = max(h, w)
    if max_dim > 1000:
        scale = 1000.0 / max_dim
        work = cv2.resize(
            gray,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work = gray
    blurred = cv2.GaussianBlur(work, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
    min_line_len = max(40, int(work.shape[1] * 0.12))
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 360.0,
        threshold=70,
        minLineLength=min_line_len,
        maxLineGap=10,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    angles: list[float] = []
    weights: list[float] = []
    for raw_x1, raw_y1, raw_x2, raw_y2 in lines.reshape(-1, 4):
        x1, y1, x2, y2 = int(raw_x1), int(raw_y1), int(raw_x2), int(raw_y2)
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < min_line_len:
            continue
        angle = math.degrees(math.atan2(dy, dx))
        if angle < -90.0:
            angle += 180.0
        elif angle > 90.0:
            angle -= 180.0
        if abs(angle) <= max_angle:
            angles.append(angle)
            weights.append(length)
    if not angles:
        return 0.0

    order = np.argsort(angles)
    sorted_angles = np.array(angles, dtype=np.float64)[order]
    sorted_weights = np.array(weights, dtype=np.float64)[order]
    cum_weights = np.cumsum(sorted_weights)
    median_idx = int(np.searchsorted(cum_weights, 0.5 * cum_weights[-1]))
    estimated = float(sorted_angles[min(median_idx, len(sorted_angles) - 1)])
    return 0.0 if abs(estimated) < 0.3 else estimated


def _deskew_image(image: Image.Image) -> Image.Image:
    """Rotate a slightly tilted scan back to horizontal with white border fill."""
    rgb_img = image if image.mode == "RGB" else image.convert("RGB")
    rgb = np.asarray(rgb_img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    angle = _estimate_skew_angle(gray)
    if angle == 0.0:
        return rgb_img

    h, w = rgb.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos_val = abs(rot_mat[0, 0])
    sin_val = abs(rot_mat[0, 1])
    new_w = round(h * sin_val + w * cos_val)
    new_h = round(h * cos_val + w * sin_val)
    rot_mat[0, 2] += (new_w / 2.0) - center[0]
    rot_mat[1, 2] += (new_h / 2.0) - center[1]
    rotated = cv2.warpAffine(
        rgb,
        rot_mat,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    return Image.fromarray(rotated)


def _predict_doc_ori(
    ori_sess: ort.InferenceSession, ori_input_name: str, rgb: np.ndarray
) -> tuple[int, float]:
    """Run PP-LCNet_x1_0_doc_ori and return `(rotate_cw_to_upright, confidence)`."""
    h, w = rgb.shape[:2]
    if w < h:
        new_w, new_h = 256, int(round(h * 256.0 / w))
    else:
        new_w, new_h = int(round(w * 256.0 / h)), 256
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    left = (new_w - 224) // 2
    top = (new_h - 224) // 2
    crop = resized[top : top + 224, left : left + 224]
    normed = (crop.astype(np.float32) * (1.0 / 255.0) - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.ascontiguousarray(normed.transpose(2, 0, 1)[None])
    probs = ori_sess.run(None, {ori_input_name: chw})[0][0]
    idx = int(np.argmax(probs))
    pred_deg = (0, 90, 180, 270)[idx]
    return (360 - pred_deg) % 360, float(probs[idx])


def _rotate_pil_cw(img: Image.Image, angle_cw: int) -> Image.Image:
    if angle_cw == 90:
        return img.transpose(Image.Transpose.ROTATE_270)
    if angle_cw == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if angle_cw == 270:
        return img.transpose(Image.Transpose.ROTATE_90)
    return img


def load_spec_rgb(
    spec: CorpusPageSpec,
    ori_sess: ort.InferenceSession,
    ori_input_name: str,
) -> np.ndarray:
    """Render/load one corpus page and apply `doc_ori` + Hough deskew when scanned."""
    path = REPO_ROOT / spec.rel_path
    if not path.is_file():
        raise FileNotFoundError(f"Corpus fixture missing: {path}")
    if path.suffix.lower() == ".pdf":
        doc = pdfium.PdfDocument(str(path))
        try:
            bitmap = doc[spec.page_number - 1].render(scale=PDF_RENDER_DPI / 72.0)
            img = bitmap.to_pil().convert("RGB")
        finally:
            doc.close()
    else:
        with Image.open(path) as raw_img:
            img = ImageOps.exif_transpose(raw_img).convert("RGB")
        if max(img.size) > MAX_IMAGE_DIM:
            scale = MAX_IMAGE_DIM / max(img.size)
            img = img.resize(
                (int(round(img.width * scale)), int(round(img.height * scale))),
                Image.Resampling.LANCZOS,
            )

    if spec.apply_ori_deskew:
        rot_cw, conf = _predict_doc_ori(ori_sess, ori_input_name, np.asarray(img))
        if conf >= DOC_ORI_CONFIDENCE_THRESHOLD and rot_cw != 0:
            img = _rotate_pil_cw(img, rot_cw)
        img = _deskew_image(img)
    return np.asarray(img.convert("RGB"))


def preprocess_egret(rgb: np.ndarray) -> np.ndarray:
    """Preprocess `(H, W, 3)` uint8 RGB into `float32[1, 3, 640, 640]` (no mean/std)."""
    resized = cv2.resize(rgb, (EGRET_INPUT_SIZE, EGRET_INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) * (1.0 / 255.0)
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None])


def box_iou(a: DetectedBox, b: DetectedBox) -> float:
    """Compute intersection-over-union of two boxes."""
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    return inter / max(1e-6, area_a + area_b - inter)


def nms_same_class(boxes: list[DetectedBox], iou_thr: float) -> list[DetectedBox]:
    """Apply greedy same-class NMS descending by score."""
    kept: list[DetectedBox] = []
    for box in sorted(boxes, key=lambda b: b.score, reverse=True):
        if any(k.class_id == box.class_id and box_iou(k, box) >= iou_thr for k in kept):
            continue
        kept.append(box)
    return kept


def detect_egret(sess: ort.InferenceSession, rgb: np.ndarray) -> list[DetectedBox]:
    """Run egret-medium ONNX inference and post-process detections."""
    h, w = rgb.shape[:2]
    chw = preprocess_egret(rgb)
    logits, pred_boxes = sess.run(None, {"pixel_values": chw})
    neg_logits = np.clip(-logits[0], -88.0, 88.0)
    probs = 1.0 / (1.0 + np.exp(neg_logits))
    class_ids = probs.argmax(axis=-1)
    scores = probs.max(axis=-1)
    raw: list[DetectedBox] = []
    for cid, sc, box in zip(class_ids, scores, pred_boxes[0], strict=True):
        score_val = float(sc)
        if score_val < EGRET_SCORE_THRESHOLD:
            continue
        cx, cy, bw, bh = (float(v) for v in box)
        raw.append(
            DetectedBox(
                class_id=int(cid),
                score=score_val,
                x1=max(0.0, min(float(w), (cx - bw / 2.0) * w)),
                y1=max(0.0, min(float(h), (cy - bh / 2.0) * h)),
                x2=max(0.0, min(float(w), (cx + bw / 2.0) * w)),
                y2=max(0.0, min(float(h), (cy + bh / 2.0) * h)),
            )
        )
    return nms_same_class(raw, EGRET_NMS_IOU_THRESHOLD)


def match_page_ious(fp32_boxes: list[DetectedBox], int8_boxes: list[DetectedBox]) -> list[float]:
    """Compute optimal 1-to-1 IoU matches for FP32 table detections against INT8."""
    if not fp32_boxes and not int8_boxes:
        return []
    if not fp32_boxes or not int8_boxes:
        return [0.0] * max(len(fp32_boxes), len(int8_boxes))

    n_f, n_i = len(fp32_boxes), len(int8_boxes)
    if n_f <= 6 and n_i <= 6:
        best_sum = -1.0
        best_vals: list[float] = [0.0] * n_f
        if n_i >= n_f:
            for perm in itertools.permutations(range(n_i), n_f):
                vals = [box_iou(fp32_boxes[r], int8_boxes[c]) for r, c in enumerate(perm)]
                if sum(vals) > best_sum:
                    best_sum = sum(vals)
                    best_vals = vals
            if n_i > n_f:
                best_vals.extend([0.0] * (n_i - n_f))
        else:
            for perm in itertools.permutations(range(n_f), n_i):
                vals = [0.0] * n_f
                for c, r in enumerate(perm):
                    vals[r] = box_iou(fp32_boxes[r], int8_boxes[c])
                if sum(vals) > best_sum:
                    best_sum = sum(vals)
                    best_vals = vals
        return best_vals

    # Fallback greedy matching for unexpectedly large box counts
    remaining = list(int8_boxes)
    matched: list[float] = []
    for bf in fp32_boxes:
        if not remaining:
            matched.append(0.0)
            continue
        best_idx = max(range(len(remaining)), key=lambda j: box_iou(bf, remaining[j]))
        matched.append(box_iou(bf, remaining.pop(best_idx)))
    if remaining:
        matched.extend([0.0] * len(remaining))
    return matched


def _set_static_onnx_shapes(model_proto: onnx.ModelProto) -> None:
    """Pin static input/output dimensions on the exported ONNX graph."""
    expected_in = (1, 3, EGRET_INPUT_SIZE, EGRET_INPUT_SIZE)
    expected_outs = (
        (1, EGRET_NUM_QUERIES, EGRET_NUM_CLASSES),
        (1, EGRET_NUM_QUERIES, 4),
    )
    for inp, dims in zip(model_proto.graph.input, (expected_in,), strict=True):
        for dim, val in zip(inp.type.tensor_type.shape.dim, dims, strict=True):
            dim.ClearField("dim_param")
            dim.dim_value = val
    for out, dims in zip(model_proto.graph.output, expected_outs, strict=True):
        for dim, val in zip(out.type.tensor_type.shape.dim, dims, strict=True):
            dim.ClearField("dim_param")
            dim.dim_value = val


def _verify_onnx_contract(model_path: Path) -> None:
    """Validate ONNX checker, opset 17, and exact static IO tensor contracts."""
    proto = onnx.load(str(model_path))
    onnx.checker.check_model(proto)
    opsets = {imp.domain: imp.version for imp in proto.opset_import}
    if opsets.get("") != 17:
        raise RuntimeError(f"{model_path.name}: expected default opset 17, got {opsets}")

    inputs = [
        (i.name, [d.dim_value for d in i.type.tensor_type.shape.dim], i.type.tensor_type.elem_type)
        for i in proto.graph.input
    ]
    outputs = [
        (o.name, [d.dim_value for d in o.type.tensor_type.shape.dim], o.type.tensor_type.elem_type)
        for o in proto.graph.output
    ]
    if inputs != [("pixel_values", [1, 3, 640, 640], onnx.TensorProto.FLOAT)]:
        raise RuntimeError(f"{model_path.name}: unexpected inputs {inputs}")
    if outputs != [
        ("logits", [1, 300, 17], onnx.TensorProto.FLOAT),
        ("pred_boxes", [1, 300, 4], onnx.TensorProto.FLOAT),
    ]:
        raise RuntimeError(f"{model_path.name}: unexpected outputs {outputs}")


def export_fp32_onnx(fp32_path: Path) -> tuple[float, float]:
    """Download pinned HF weights, export static opset-17 FP32 ONNX, and verify numerically."""
    torch.manual_seed(0)
    np.random.seed(0)
    print(f"[1/5] Downloading {EGRET_REPO_ID} @ {EGRET_REVISION}...")
    pt_model = DFineForObjectDetection.from_pretrained(EGRET_REPO_ID, revision=EGRET_REVISION).cpu()
    pt_model.eval()
    wrapper = EgretOnnxWrapper(pt_model).eval()

    probe = torch.rand(1, 3, EGRET_INPUT_SIZE, EGRET_INPUT_SIZE, dtype=torch.float32)
    with torch.no_grad():
        pt_logits, pt_boxes = wrapper(probe)

    print(f"[2/5] Exporting static opset-17 FP32 ONNX -> {fp32_path.name}...")
    torch.onnx.export(
        wrapper,
        (probe,),
        str(fp32_path),
        input_names=["pixel_values"],
        output_names=["logits", "pred_boxes"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    proto = onnx.load(str(fp32_path))
    _set_static_onnx_shapes(proto)
    onnx.save(proto, str(fp32_path))
    _verify_onnx_contract(fp32_path)

    sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_logits, ort_boxes = sess.run(None, {"pixel_values": probe.numpy()})
    max_logits_diff = float(np.abs(pt_logits.numpy() - ort_logits).max())
    max_boxes_diff = float(np.abs(pt_boxes.numpy() - ort_boxes).max())
    if max_logits_diff > 1e-3 or max_boxes_diff > 1e-3:
        raise RuntimeError(
            f"ONNX FP32 verification exceeded tolerance: "
            f"logits_diff={max_logits_diff:.6f}, boxes_diff={max_boxes_diff:.6f}"
        )
    print(
        f"      FP32 verified vs PyTorch: max_logits_diff={max_logits_diff:.6e}, "
        f"max_boxes_diff={max_boxes_diff:.6e}"
    )
    return max_logits_diff, max_boxes_diff


def _verify_int8_reduce_range(model_path: Path) -> None:
    """Ensure every INT8 Conv weight tensor fits in [-64, 64] for non-VNNI VPMADDUBSW safety.

    On x86-64 CPUs without VNNI (e.g., AVX2-only AMD EPYC Milan / older Intel), ONNX Runtime's
    U8S8 `QLinearConv` kernel uses `VPMADDUBSW` (`uint8 * int8 + uint8 * int8 -> saturating int16`).
    Restricting signed weights to 7 bits (`[-64, 64]` via `reduce_range=True`) bounds every pair sum
    to `255 * 64 * 2 = 32,640 <= 32,767`, preventing silent 16-bit saturation on white page pixels.
    """
    proto = onnx.load(str(model_path))
    int8_tensors = [
        onnx.numpy_helper.to_array(init)
        for init in proto.graph.initializer
        if init.data_type == onnx.TensorProto.INT8
    ]
    if not int8_tensors:
        raise RuntimeError(f"{model_path.name}: expected INT8 initializers in quantized model.")
    global_min = min(int(arr.min()) for arr in int8_tensors)
    global_max = max(int(arr.max()) for arr in int8_tensors)
    if global_min < -64 or global_max > 64:
        raise RuntimeError(
            f"{model_path.name}: INT8 weight range [{global_min}, {global_max}] exceeds "
            "[-64, 64] (`reduce_range=True` required for non-VNNI x86-64 VPMADDUBSW safety)."
        )


def quantize_conv_int8(
    fp32_path: Path,
    int8_path: Path,
    ori_sess: ort.InferenceSession,
    ori_input_name: str,
) -> None:
    """Produce static QDQ Conv-INT8 ONNX calibrated on 16 representative pages."""
    print(
        f"[3/5] Quantizing Conv ops to static QDQ INT8 (reduce_range=True; "
        f"{len(CALIBRATION_SPECS)} calibration pages; MatMul ops remain FP32)..."
    )
    calib_tensors = [
        preprocess_egret(load_spec_rgb(spec, ori_sess, ori_input_name))
        for spec in CALIBRATION_SPECS
    ]
    # Note: we intentionally bypass `quant_pre_process()` because ORT's pre-quant graph
    # rewrites distort HGNetV2 LearnableAffineBlock scales and degrade dense-table detection.
    # `reduce_range=True` (7-bit signed weights [-64, 64]) is mandatory so U8S8 QLinearConv never
    # saturates `VPMADDUBSW` (int16) on non-VNNI x86-64 AVX2/AVX-512 CPUs.
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=EgretCalibrationReader(calib_tensors),
        quant_format=QuantFormat.QDQ,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=True,
        reduce_range=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv"],
    )
    _verify_onnx_contract(int8_path)
    _verify_int8_reduce_range(int8_path)


def _create_cpu_session(model_path: Path, *, intra_threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = intra_threads > 4
    opts.log_severity_level = 3
    return ort.InferenceSession(
        str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )


def evaluate_parity_corpus(
    fp32_path: Path,
    int8_path: Path,
    ori_sess: ort.InferenceSession,
    ori_input_name: str,
) -> tuple[list[PageParityResult], int, int, float, float]:
    """Evaluate FP32 and INT8 across the exact 31-page Spec Section 5.1 corpus."""
    specs = build_parity_corpus_specs()
    sess_fp32 = _create_cpu_session(fp32_path, intra_threads=4)
    sess_int8 = _create_cpu_session(int8_path, intra_threads=4)

    results: list[PageParityResult] = []
    all_ious: list[float] = []
    fp32_pass_count = 0
    int8_pass_count = 0

    for idx, spec in enumerate(specs, start=1):
        rgb = load_spec_rgb(spec, ori_sess, ori_input_name)
        tables_fp32 = [
            b for b in detect_egret(sess_fp32, rgb) if b.class_id == EGRET_TABLE_CLASS_ID
        ]
        tables_int8 = [
            b for b in detect_egret(sess_int8, rgb) if b.class_id == EGRET_TABLE_CLASS_ID
        ]

        fp32_ok = len(tables_fp32) == spec.expected_tables
        int8_ok = len(tables_int8) == spec.expected_tables
        fp32_pass_count += int(fp32_ok)
        int8_pass_count += int(int8_ok)

        page_ious = match_page_ious(tables_fp32, tables_int8)
        all_ious.extend(page_ious)
        page_mean_iou = (
            statistics.mean(page_ious)
            if page_ious
            else (1.0 if not tables_fp32 and not tables_int8 else 0.0)
        )
        results.append(
            PageParityResult(
                index=idx,
                case_id=spec.case_id,
                group=spec.group,
                expected_tables=spec.expected_tables,
                fp32_tables=len(tables_fp32),
                int8_tables=len(tables_int8),
                fp32_pass=fp32_ok,
                int8_pass=int8_ok,
                mean_iou=page_mean_iou,
                min_fp32_score=min((b.score for b in tables_fp32), default=None),
                min_int8_score=min((b.score for b in tables_int8), default=None),
            )
        )

    mean_iou = statistics.mean(all_ious) if all_ious else 1.0
    mean_iou_delta = 1.0 - mean_iou
    return results, fp32_pass_count, int8_pass_count, mean_iou, mean_iou_delta


def measure_2vcpu_latency(
    model_path: Path, sample_rgb: np.ndarray, *, runs: int = 15
) -> dict[str, Any]:
    """Measure single-image inference latency pinned to 2 CPU cores (`{0, 1}`)."""
    with tempfile.NamedTemporaryFile(suffix=".npy") as tmp:
        np.save(tmp.name, preprocess_egret(sample_rgb))
        bench_code = (
            "import json, os, statistics, time, numpy as np, onnxruntime as ort\n"
            "if hasattr(os, 'sched_setaffinity'):\n"
            "    avail = sorted(os.sched_getaffinity(0))\n"
            "    if len(avail) >= 2:\n"
            "        os.sched_setaffinity(0, set(avail[:2]))\n"
            "opts = ort.SessionOptions()\n"
            "opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL\n"
            "opts.intra_op_num_threads = 2\n"
            "opts.inter_op_num_threads = 1\n"
            "opts.enable_cpu_mem_arena = False\n"
            "opts.log_severity_level = 3\n"
            f"sess = ort.InferenceSession({str(model_path)!r}, sess_options=opts, "
            "providers=['CPUExecutionProvider'])\n"
            f"x = np.load({tmp.name!r})\n"
            "for _ in range(3):\n"
            "    sess.run(None, {'pixel_values': x})\n"
            "times = []\n"
            f"for _ in range({runs}):\n"
            "    t0 = time.perf_counter()\n"
            "    sess.run(None, {'pixel_values': x})\n"
            "    times.append((time.perf_counter() - t0) * 1000.0)\n"
            "print(json.dumps({\n"
            "    'median_ms': round(statistics.median(times), 2),\n"
            "    'mean_ms': round(statistics.mean(times), 2),\n"
            "    'min_ms': round(min(times), 2),\n"
            "    'max_ms': round(max(times), 2),\n"
            "    'affinity': (\n"
            "        sorted(os.sched_getaffinity(0))\n"
            "        if hasattr(os, 'sched_getaffinity')\n"
            "        else None\n"
            "    ),\n"
            "}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", bench_code],
            check=True,
            capture_output=True,
            text=True,
        )
    return dict(json.loads(proc.stdout.strip()))


def build_notice_text(
    *,
    winning_variant: str,
    egret_sha256: str,
    egret_fp32_sha256: str,
    doc_ori_sha256: str,
    parity_score: int,
    mean_iou_delta: float,
) -> str:
    """Generate `NOTICE.txt` with full upstream attributions and Apache-2.0 Sec 4(b) notice."""
    if winning_variant == "INT8":
        egret_mod = (
            "Converted from IBM `docling-project/docling-layout-egret-medium` SafeTensors "
            f"weights (commit `{EGRET_REVISION}`) to static opset-17 FP32 ONNX "
            "(`docling_layout_egret_medium_fp32.onnx`, used on GPU CUDA/ROCm/MIGraphX EPs; "
            "`pixel_values: [1, 3, 640, 640]` -> `logits: [1, 300, 17]`, "
            "`pred_boxes: [1, 300, 4]`) and quantized to static QDQ Conv-INT8 "
            "(`docling_layout_egret_medium.onnx`, used on CPU EPs; per-channel 7-bit "
            "`reduce_range=True` QInt8 weights [-64, 64] for non-VNNI x86-64 AVX2/AVX-512 "
            "VPMADDUBSW safety, QUInt8 activations, MinMax calibrated on 16 representative "
            "document pages; transformer encoder/decoder/head MatMul ops retained in FP32). "
            f"Verified at {parity_score}/31 table-count parity and {mean_iou_delta:.4f} mean "
            "IoU delta vs. FP32 by `scripts/export_egret_onnx.py`."
        )
    else:
        egret_mod = (
            "Converted from IBM `docling-project/docling-layout-egret-medium` SafeTensors weights "
            f"(commit `{EGRET_REVISION}`) to static opset-17 FP32 ONNX (`pixel_values: "
            "[1, 3, 640, 640]` -> `logits: [1, 300, 17]`, `pred_boxes: [1, 300, 4]`). Static "
            "Conv-INT8 was evaluated and rejected by the 31-page parity gate "
            f"({parity_score}/31, delta={mean_iou_delta:.4f}); FP32 selected by "
            "`scripts/export_egret_onnx.py`."
        )

    return f"""Layout Base Models v2 — Third-Party Attribution & Modification Notices
======================================================================

This release bundles Apache License 2.0 layout and document orientation ONNX
models redistributed for `pdf-to-csv-table-extractor`
(https://github.com/vitali84/pdf-to-csv-table-extactor). See
`APACHE-2.0-LICENSE.txt` for the full license text.

1. IBM `docling-project/docling-layout-egret-medium` (Apache-2.0)
   - Upstream repository: https://huggingface.co/docling-project/docling-layout-egret-medium
   - Pinned upstream commit: {EGRET_REVISION}
   - Citation: Nikolaos Livathinos, Christoph Auer, Ahmed Nassar, Rafael Teixeira de Lima,
     Maksym Lysak, Brown Ebouky, Cesar Berrospi, Michele Dolfi, Panagiotis Vagenas,
     Matteo Omenetti, Kasper Dinkla, Yusik Kim, Valery Weber, Lucas Morin, Ingmar Meijer,
     Viktor Kuropiatnyk, Tim Strohmeyer, A. Said Gurbuz, and Peter W. J. Staar,
     "Advanced Layout Analysis Models for Docling", arXiv:2509.11720 (2025),
     https://arxiv.org/abs/2509.11720
   - Docling project: https://github.com/docling-project/docling (arXiv:2408.09869)
   - CPU Artifact: `docling_layout_egret_medium.onnx` ({winning_variant})
   - CPU SHA-256: `{egret_sha256}`
   - GPU Artifact: `docling_layout_egret_medium_fp32.onnx` (FP32)
   - GPU SHA-256: `{egret_fp32_sha256}`
   - Modification Notice (Apache-2.0 Section 4(b)):
     {egret_mod}

2. `Peterande/D-FINE` (Apache-2.0)
   - Upstream repository: https://github.com/Peterande/D-FINE
   - Attribution: Upstream D-FINE object-detection architecture underlying
     `docling-layout-egret-medium` (`DFineForObjectDetection`).

3. Baidu `PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx` (Apache-2.0)
   - Upstream repository: https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx
   - Pinned upstream commit: {DOC_ORI_REVISION}
   - PaddleOCR project: https://github.com/PaddlePaddle/PaddleOCR
   - Artifact: `pp_lcnet_doc_ori.onnx`
   - SHA-256: `{doc_ori_sha256}`
   - Modification Notice:
     Unmodified mirror of `inference.onnx` from commit `{DOC_ORI_REVISION}`
     for single-origin release reliability and SHA-256 verification.
"""


def write_release_bundle(
    *,
    output_dir: Path,
    winning_model_path: Path,
    fp32_model_path: Path,
    winning_variant: str,
    doc_ori_src: Path,
    parity_score: int,
    mean_iou_delta: float,
) -> dict[str, str]:
    """Write all 6 release files (CPU INT8, GPU FP32, doc_ori, license, notice, sums)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    egret_dst = output_dir / "docling_layout_egret_medium.onnx"
    egret_fp32_dst = output_dir / "docling_layout_egret_medium_fp32.onnx"
    ori_dst = output_dir / "pp_lcnet_doc_ori.onnx"
    license_dst = output_dir / "APACHE-2.0-LICENSE.txt"
    notice_dst = output_dir / "NOTICE.txt"
    sums_dst = output_dir / "SHA256SUMS.txt"

    shutil.copyfile(winning_model_path, egret_dst)
    shutil.copyfile(fp32_model_path, egret_fp32_dst)
    shutil.copyfile(doc_ori_src, ori_dst)
    license_dst.write_text(APACHE_2_0_LICENSE, encoding="utf-8")

    egret_sha = sha256_file(egret_dst)
    egret_fp32_sha = sha256_file(egret_fp32_dst)
    ori_sha = sha256_file(ori_dst)
    notice_text = build_notice_text(
        winning_variant=winning_variant,
        egret_sha256=egret_sha,
        egret_fp32_sha256=egret_fp32_sha,
        doc_ori_sha256=ori_sha,
        parity_score=parity_score,
        mean_iou_delta=mean_iou_delta,
    )
    notice_dst.write_text(notice_text, encoding="utf-8")

    artifacts = [egret_dst, egret_fp32_dst, ori_dst, license_dst, notice_dst]
    checksums: dict[str, str] = {}
    lines: list[str] = []
    for path in sorted(artifacts, key=lambda p: p.name):
        digest = sha256_file(path)
        checksums[path.name] = digest
        lines.append(f"{digest}  {path.name}")
    sums_dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksums


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export, Conv-INT8 quantize, and parity-gate egret-medium ONNX."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Staging directory where the 5 release artifacts will be written (outside git).",
    )
    parser.add_argument(
        "--candidates-dir",
        type=Path,
        default=None,
        help="Optional directory to retain intermediate fp32 and int8 ONNX candidates.",
    )
    parser.add_argument(
        "--latency-runs",
        type=int,
        default=15,
        help="Number of timed 2-vCPU runs per model candidate (default: 15).",
    )
    parser.add_argument(
        "--json-report",
        type=Path,
        default=None,
        help="Optional path to save full machine-readable parity & latency report JSON.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_dir = args.output_dir.resolve()
    candidates_dir = args.candidates_dir.resolve() if args.candidates_dir is not None else None
    for flag_name, target_dir in (
        ("--output-dir", output_dir),
        ("--candidates-dir", candidates_dir),
    ):
        if target_dir is not None and target_dir.is_relative_to(REPO_ROOT):
            raise ValueError(
                f"{flag_name} ({target_dir}) must be outside the git repository ({REPO_ROOT}) "
                "so ONNX binaries are never committed."
            )

    print("[0/5] Downloading pinned PP-LCNet_x1_0_doc_ori_onnx...")
    doc_ori_cached = Path(
        hf_hub_download(
            repo_id=DOC_ORI_REPO_ID,
            filename=DOC_ORI_FILENAME,
            revision=DOC_ORI_REVISION,
        )
    )
    doc_ori_sha = sha256_file(doc_ori_cached)
    if doc_ori_sha != DOC_ORI_EXPECTED_SHA256:
        raise RuntimeError(
            f"doc_ori SHA-256 mismatch: expected {DOC_ORI_EXPECTED_SHA256}, got {doc_ori_sha}"
        )
    ori_sess = _create_cpu_session(doc_ori_cached, intra_threads=4)
    ori_input_name = ori_sess.get_inputs()[0].name

    with tempfile.TemporaryDirectory() as tmpdir:
        work_dir = candidates_dir if candidates_dir is not None else Path(tmpdir)
        work_dir.mkdir(parents=True, exist_ok=True)
        fp32_path = work_dir / "docling_layout_egret_medium_fp32.onnx"
        int8_path = work_dir / "docling_layout_egret_medium_int8.onnx"

        max_logits_diff, max_boxes_diff = export_fp32_onnx(fp32_path)
        quantize_conv_int8(fp32_path, int8_path, ori_sess, ori_input_name)

        print("[4/5] Running 31-page parity gate (FP32 vs. static Conv-INT8)...")
        results, fp32_pass, int8_pass, mean_iou, mean_iou_delta = evaluate_parity_corpus(
            fp32_path, int8_path, ori_sess, ori_input_name
        )

        for row in results:
            status = "OK" if (row.fp32_pass and row.int8_pass) else "FAIL"
            print(
                f"  {row.index:2d}. {row.case_id:<30s} [{row.group:<17s}] "
                f"exp={row.expected_tables} fp32={row.fp32_tables} int8={row.int8_tables} "
                f"iou={row.mean_iou:.4f} ({status})"
            )

        sample_rgb = load_spec_rgb(CALIBRATION_SPECS[3], ori_sess, ori_input_name)
        fp32_latency = measure_2vcpu_latency(fp32_path, sample_rgb, runs=args.latency_runs)
        int8_latency = measure_2vcpu_latency(int8_path, sample_rgb, runs=args.latency_runs)

        fp32_bytes = fp32_path.stat().st_size
        int8_bytes = int8_path.stat().st_size
        if fp32_pass != PARITY_REQUIRED_PAGES:
            raise RuntimeError(
                f"Baseline FP32 ONNX failed 31-page parity gate "
                f"({fp32_pass}/{PARITY_REQUIRED_PAGES})."
            )

        int8_gate_passed = (
            int8_pass == PARITY_REQUIRED_PAGES and mean_iou_delta < MAX_MEAN_IOU_DELTA
        )
        winning_variant = "INT8" if int8_gate_passed else "FP32"
        winning_path = int8_path if int8_gate_passed else fp32_path
        gate_label = "PASS" if int8_gate_passed else "FAIL"

        print("\n=== 31-Page Parity Gate Summary ===")
        print(
            f"FP32 table parity:  {fp32_pass}/31 | size={fp32_bytes / 1e6:.2f} MB | "
            f"2-vCPU median={fp32_latency['median_ms']:.2f} ms"
        )
        print(
            f"INT8 table parity:  {int8_pass}/31 | size={int8_bytes / 1e6:.2f} MB | "
            f"2-vCPU median={int8_latency['median_ms']:.2f} ms"
        )
        print(
            f"Mean IoU vs. FP32:  {mean_iou:.4f} "
            f"(delta={mean_iou_delta:.4f}, threshold<{MAX_MEAN_IOU_DELTA:.2f})"
        )
        print(
            f"INT8 PARITY GATE:   {gate_label} -> Selected {winning_variant} "
            "as docling_layout_egret_medium.onnx"
        )

        print(f"\n[5/5] Staging 6 release artifacts in {output_dir}...")
        checksums = write_release_bundle(
            output_dir=output_dir,
            winning_model_path=winning_path,
            fp32_model_path=fp32_path,
            winning_variant=winning_variant,
            doc_ori_src=doc_ori_cached,
            parity_score=int8_pass if int8_gate_passed else fp32_pass,
            mean_iou_delta=mean_iou_delta,
        )
        for name, digest in checksums.items():
            size_mb = (output_dir / name).stat().st_size / 1e6
            print(f"  {digest}  {name} ({size_mb:.2f} MB)")

        if args.json_report is not None:
            report_payload = {
                "egret_repo_id": EGRET_REPO_ID,
                "egret_revision": EGRET_REVISION,
                "doc_ori_repo_id": DOC_ORI_REPO_ID,
                "doc_ori_revision": DOC_ORI_REVISION,
                "pytorch_vs_fp32_max_logits_diff": max_logits_diff,
                "pytorch_vs_fp32_max_boxes_diff": max_boxes_diff,
                "fp32_bytes": fp32_bytes,
                "int8_bytes": int8_bytes,
                "fp32_2vcpu_latency": fp32_latency,
                "int8_2vcpu_latency": int8_latency,
                "fp32_parity": fp32_pass,
                "int8_parity": int8_pass,
                "mean_iou": round(mean_iou, 6),
                "mean_iou_delta": round(mean_iou_delta, 6),
                "int8_gate_passed": int8_gate_passed,
                "winning_variant": winning_variant,
                "checksums": checksums,
                "pages": [asdict(r) for r in results],
            }
            args.json_report.parent.mkdir(parents=True, exist_ok=True)
            args.json_report.write_text(
                json.dumps(report_payload, indent=2) + "\n", encoding="utf-8"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
