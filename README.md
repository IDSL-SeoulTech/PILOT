# PILOT

**Preserving Inter-Step Layer-Output Transitions in Low-Bit Action-Head Quantization for Vision-Language-Action Models**  
Heechan Kim, Beom Jin Kang, Byung-Soo Kim, and Hyun Kim · AAAI 2027

PILOT quantizes the iterative action head of a vision-language-action model to 4-bit weights and activations. During calibration, it learns channel scales that preserve both the output of each layer and how that output changes between consecutive denoising steps. The same scales are reused across steps. A Hadamard transform at MLP down-projections redistributes activation outliers before quantization.

This release includes FlatQuant backbone calibration, PILOT action-head calibration, LIBERO evaluation, and packed INT4 action-head kernels for **GR00T N1.7** and **π0.5** on the **RTX 3090**.

## Paper results

| Model | LIBERO average success | Action-head speedup | End-to-end speedup |
| --- | ---: | ---: | ---: |
| GR00T N1.7 | 96.2% | 1.64× | 1.23× |
| π0.5 | 97.1% | 1.39× | 1.51× |

Values are from Table 1. Success is averaged across Spatial, Object, Goal, and Long. The two speedups are relative to the corresponding BF16 baseline on the RTX 3090. The evaluation examples below run policy rollouts and do not measure these latency ratios.

## Installation

Use a separate Linux environment for each upstream policy. Install its simulator dependencies and verify that the BF16 policy can run a LIBERO task before applying PILOT.

| Model | Upstream policy | Reference environment |
| --- | --- | --- |
| GR00T N1.7 | [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | Python 3.10, PyTorch 2.7.1 with CUDA 12.8 |
| π0.5 | [LeRobot](https://github.com/huggingface/lerobot) | Python 3.12, PyTorch 2.10.0 with CUDA 12.8 |

From the repository root, install PILOT in the selected environment. The native backend needs Ninja, a C++ compiler, and the CUDA 12.8 toolkit with `nvcc`. The vendored CUTLASS headers are included.

```bash
python -m pip install -e '.[native,test]'
python -m pytest -q tests/test_core.py
```

The [upstream revisions and directory layout](docs/PORTING.md#upstream-revisions) describe where to put the model sources. Use the [data preparation script](tools/prepare_libero90.py) and the [seed-142 frame list](configs/libero90_seed142.jsonl) to generate the 128 calibration observations from local LIBERO-90 HDF5 files. The [manifest guide](docs/CALIBRATION_DATA.md) documents the two input formats. Obtain the original model checkpoint and LIBERO data separately.

## Calibration and evaluation

1. Calibrate the language backbone with FlatQuant. This produces a W4A4 transform checkpoint.
2. Use the same base policy and observations to calibrate the action head. PILOT records teacher trajectories in BF16, installs the calibrated backbone, and learns a shared scale vector for each projection group.
3. Load both checkpoints for LIBERO evaluation. Pass `--real-kernels` on the RTX 3090 to run packed signed-INT4 action-head GEMMs. Omitting the flag runs the fake-quantized action head.

| Model | Commands |
| --- | --- |
| GR00T N1.7 | [Calibrate and run a LIBERO task](docs/RUNNING.md#gr00t-n17) |
| π0.5 | [Calibrate and run a LIBERO suite](docs/RUNNING.md#pi05) |

The [native kernel test](tests/test_sm86.py) compares the CUDA extension with a reference matrix product on synthetic inputs. Run `python -m pytest -q tests/test_sm86.py` on an RTX 3090 after installing the native build tools.

## Citation

```bibtex
@inproceedings{kim2027pilot,
  title = {{PILOT}: Preserving Inter-Step Layer-Output Transitions in Low-Bit Action-Head Quantization for Vision-Language-Action Models},
  author = {Kim, Heechan and Kang, Beom Jin and Kim, Byung-Soo and Kim, Hyun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2027}
}
```

## Acknowledgments and license

This research was supported by the MSIT(Ministry of Science and ICT), Korea, under the ITRC(Information Technology Research Center) support program (IITP-2022-RS-2022-00156295) supervised by the IITP(Institute for Information & Communications Technology Planning & Evaluation) and National Research Foundation of Korea(NRF) grant funded by the Korea government(MSIT) (RS-2026-25481790).

The language-backbone implementation builds on [FlatQuant](https://github.com/ruikangliu/FlatQuant). The native GEMMs use [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass). PILOT is released under the [MIT license](LICENSE). Third-party terms are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
