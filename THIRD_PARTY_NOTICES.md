# Third-Party Notices and Licenses

`pdf-to-csv-table-extractor` source code is licensed under the MIT License (see [`LICENSE`](./LICENSE)). The package uses and/or downloads pre-trained ONNX model artifacts and runtime components provided by third parties under the licenses and attribution notices below.

---

## 1. Visual Page Element Layout Model (`docling_layout_egret_medium.onnx` / `docling_layout_egret_medium_fp32.onnx`)

- **Upstream Project:** IBM [`docling-project/docling-layout-egret-medium`](https://huggingface.co/docling-project/docling-layout-egret-medium) (part of [Docling](https://github.com/docling-project/docling))
- **Pinned Upstream Commit:** `77ede7cc7bed96d853c58f319734803d6ea2ea5c`
- **License:** Apache License, Version 2.0 (`Apache-2.0`)
- **CPU Distribution Artifact (`layout-models-v2`):** `docling_layout_egret_medium.onnx` (Conv-INT8 `reduce_range=True`, 40,417,849 bytes)
- **CPU SHA-256:** `5aacfb776ae319125ef4c84ab65bff8b34be9cd9ec87b40e34c6f6f4bfe621c5`
- **GPU Distribution Artifact (`layout-models-v2`):** `docling_layout_egret_medium_fp32.onnx` (FP32 for CUDA/ROCm/MIGraphX GPU EPs, 78,509,702 bytes)
- **GPU SHA-256:** `7861634ce106bd1d80534e6f62bf15512f4077ed9639b71cbadc54292860b79b`
- **Academic Citations:**
  - Nikolaos Livathinos, Christoph Auer, Ahmed Nassar, Rafael Teixeira de Lima, Maksym Lysak, Brown Ebouky, Cesar Berrospi, Michele Dolfi, Panagiotis Vagenas, Matteo Omenetti, Kasper Dinkla, Yusik Kim, Valery Weber, Lucas Morin, Ingmar Meijer, Viktor Kuropiatnyk, Tim Strohmeyer, A. Said Gurbuz, and Peter W. J. Staar. *"Advanced Layout Analysis Models for Docling"*, [arXiv:2509.11720](https://arxiv.org/abs/2509.11720) (2025).
  - Deep Search Team. *"Docling Technical Report"*, [arXiv:2408.09869](https://arxiv.org/abs/2408.09869) (2024).
- **Modification Notice (Apache-2.0 Section 4(b)):**
  > `docling_layout_egret_medium_fp32.onnx` and `docling_layout_egret_medium.onnx` were converted and quantized by `pdf-to-csv-table-extractor` (`scripts/export_egret_onnx.py`) from the upstream IBM `docling-project/docling-layout-egret-medium` SafeTensors weights (`DFineForObjectDetection`, commit `77ede7cc7bed96d853c58f319734803d6ea2ea5c`). The model was exported to static opset-17 FP32 ONNX (`docling_layout_egret_medium_fp32.onnx`, selected automatically on GPU ONNX Runtime execution providers; `pixel_values: float32[1, 3, 640, 640]` -> `logits: float32[1, 300, 17]`, `pred_boxes: float32[1, 300, 4]`) and quantized to static QDQ Conv-INT8 (`docling_layout_egret_medium.onnx`, selected automatically on CPU; 7-bit `reduce_range=True` `QInt8` per-channel weights `[-64, 64]` for non-VNNI x86-64 AVX2/AVX-512 `VPMADDUBSW` safety, `QUInt8` activations, MinMax calibrated on 16 representative document pages, keeping all transformer encoder/decoder attention and head `MatMul` operations in FP32). Verified at 31/31 table-count parity and 0.0153 mean IoU delta against the self-exported FP32 ONNX baseline on the 31-page parity corpus.

---

## 2. Upstream Object-Detection Architecture (`Peterande/D-FINE`)

- **Upstream Repository:** [`Peterande/D-FINE`](https://github.com/Peterande/D-FINE)
- **License:** Apache License, Version 2.0 (`Apache-2.0`)
- **Attribution:** `docling-layout-egret-medium` is built on the `D-FINE` (`DFineForObjectDetection`) object-detection architecture.

---

## 3. Document Orientation Classifier (`pp_lcnet_doc_ori.onnx`)

- **Upstream Model Card:** Baidu [`PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx`](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx) (part of [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR))
- **Pinned Upstream Commit:** `7330ab7039123e46af2dc03154b9969aa412c61d`
- **License:** Apache License, Version 2.0 (`Apache-2.0`)
- **Distribution Artifact (`layout-models-v2`):** `pp_lcnet_doc_ori.onnx` (6,788,069 bytes)
- **SHA-256:** `af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92`
- **Modification Notice:** Unmodified mirror of upstream `inference.onnx` from commit `7330ab7039123e46af2dc03154b9969aa412c61d` hosted on the `layout-models-v2` release for single-origin reliability and SHA-256 verification.

---

## 4. OCR Models (`RapidOCR` / `PaddleOCR`)

- **Upstream Projects:**
  - [RapidOCR](https://github.com/RapidAI/RapidOCR) (Apache License, Version 2.0)
  - [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) by Baidu (Apache License, Version 2.0)
- **Scope:** Text detection (`PP-OCRv6_det_small.onnx` / `PP-OCRv5` / `PP-OCRv4`), text-line orientation classification (`ch_ppocr_mobile_v2.0_cls_mobile.onnx`), and multi-script text recognition models (`PP-OCRv6_rec_small.onnx` and built-in script recognition packs) resolved via `rapidocr` at runtime or pre-installed via `pdf2csv-tables languages install`.
- **Attribution:** OCR model weights are copyright Baidu and/or the applicable PaddleOCR rights holders and distributed under Apache-2.0 via RapidOCR.

---

## 5. Built-In Hebrew Recognition Model (`Rivok/paddleocr-hebrew`)

- **Upstream Model Card:** [`Rivok/paddleocr-hebrew`](https://huggingface.co/Rivok/paddleocr-hebrew)
- **License:** Apache License, Version 2.0 (`Apache-2.0`)
- **Downloaded Artifacts (when `--lang he` or `languages install he` is used):**
  - `server-svtrv2/ctc.int8.onnx` -> `he_svtrv2_ctc_int8.onnx` (SHA-256: `c1121cc6470eefe091cfaa72cd72ee5d257f9adde57badb1bbf54297622830d7`)
  - `charset_v2f.txt` -> `he_charset_v2f.txt` (SHA-256: `1bdb9e6baaf155ba0661c1a0687bd84ad2bb140a912e0a7c8e5c10eb496b4766`)

---

## 6. Repository-Only Test Fixtures (`tests/fixtures/real_world_scans/`)

Test fixtures under `tests/fixtures/real_world_scans/` are used solely for automated regression testing in the source repository and are **not** included in published PyPI wheels or source distributions. Full provenance, SHA-256 hashes, and source URLs are listed in [`tests/fixtures/real_world_scans/SOURCES.md`](./tests/fixtures/real_world_scans/SOURCES.md).

- **Public Domain / CC0 1.0 Documents (11 files):** Wikimedia Commons and Internet Archive public-domain / CC0 1.0 scans and photos.
- **CC BY-SA 3.0 Fixture (1 file):** `tests/fixtures/real_world_scans/inet_cam_swiss_receipt.jpg` is adapted (resized/compacted to 1200×1600 JPEG) from Wikimedia Commons [`File:ReceiptSwiss.jpg`](https://commons.wikimedia.org/wiki/File:ReceiptSwiss.jpg) by **Audrius Meskauskas (Audriusa)**, licensed under [Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0)](https://creativecommons.org/licenses/by-sa/3.0/). The adapted fixture file `inet_cam_swiss_receipt.jpg` remains licensed under CC BY-SA 3.0 (not MIT).

---

## Full Text of the Apache License, Version 2.0

```text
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
```
