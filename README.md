<div align="center">

# DAIR: Spatially Resolved Priors for All-in-One Image Restoration

**AAAI 2027**

[**Project Page**](https://sharif-apu.github.io/DAIR/) · [**Paper**](https://arxiv.org/abs/2509.17792) · [**Weights**](https://github.com/sharif-apu/DAIR/releases/tag/v1.0) · [**Results**](#results) · [**Citation**](#citation)

[![Project Page](https://img.shields.io/badge/Project-Page-0b7285.svg)](https://sharif-apu.github.io/DAIR/)
[![arXiv](https://img.shields.io/badge/arXiv-2509.17792-b31b1b.svg)](https://arxiv.org/abs/2509.17792)
[![Code license](https://img.shields.io/badge/code-MIT-blue.svg)](#license)
[![Sponsor](https://img.shields.io/badge/%E2%9D%A4-Sponsor-ea4aaa.svg)](https://github.com/sponsors/sharif-apu)

<img src="docs/assets/teaser.jpg" width="100%" alt="Global, sparse and dense degradation priors on snow and rain images; dense priors keep spatial structure and restore better; DAIR uses a dense prior in place of global cues">

</div>

All-in-one image restoration (AIR) usually describes the degradation with one globally pooled code, which says *what* the corruption is but not *where* it is. **DAIR** keeps the degradation prior spatially resolved. A **Structured Degradation Prior (SDP)**, inferred from the degraded image alone, conditions every stage of the restoration network through three pathways: **which** features to route, **where** to restore, and **what** to reconstruct. No task label, text prompt or mask is needed at inference.

- **Finding.** With the same backbone, keeping the prior at full resolution raises the four-task average from 23.52 to 26.90 dB PSNR; spatially shuffling it drops the average to 22.10 dB. A dense inferred prior beats a ground-truth global task label by 1.37 dB.
- **Six degradations, one model.** 28.15 dB average PSNR on low-light, haze, noise, snow, blur and rain: +1.34 dB over the strongest tested baseline, with 16.39M parameters and 43.76 GFLOPs.
- **Mixtures and downstream use.** +1.47 dB on held-out degradation mixtures, and +4.0 AP50:95 for object detection over PromptIR.

## Method

<p align="center"><img src="docs/assets/framework.jpg" width="100%" alt="DAIR framework: (a) SDP encoder pre-trained by self-reconstruction and frozen; (b) restoration network; (c) which: luminance and chrominance encoding; (d) where: degradation maps; (e) what: fusion modulated by the SDP descriptor; (f) gated fusion decoder"></p>

| Pathway | Role |
|---|---|
| **Which** | Dense prior encoding: the SDP modulates attention in decoupled luminance and chrominance encoders. |
| **Where** | Degradation maps: per-scale maps, sharpened with frequency features, gate the decoder. |
| **What** | Fusion: the SDP descriptor `mu` modulates the fused features with a learned scale and shift. |

The SDP is pre-trained once (self-reconstruction of degraded images with a KL term and supervised contrastive separation), then frozen while the restoration network is trained.

## Installation

Tested with Python 3.10 and PyTorch 2.5 (CUDA 12) on Linux.

```bash
git clone https://github.com/sharif-apu/DAIR.git
cd DAIR
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Pretrained weights

Hosted on the [v1.0 release](https://github.com/sharif-apu/DAIR/releases/tag/v1.0). `test.py` downloads them into `weights/` the first time you pass `--weights 6d` or `--weights 5d`, and checks the SHA-256.

| Model | File | Paper | SHA-256 |
|---|---|---|---|
| Six degradations (6D) | [`dair_6d.pth`](https://github.com/sharif-apu/DAIR/releases/download/v1.0/dair_6d.pth) | Table 4 | `462aeb2bae32b04aeca8679afa6502cfc5f14a1f5f9c19f808836921f69890cb` |
| Compound degradations (5D) | [`dair_5d.pth`](https://github.com/sharif-apu/DAIR/releases/download/v1.0/dair_5d.pth) | Table 5 | `cb042f89d6aba5bf45f05a35358e0392932127f6a867bd221541b6a14989e440` |

## Inference

```bash
python test.py --weights 6d --input path/to/images --output results/
```

- `--weights` takes `6d`, `5d`, or a path to a `.pth` file (for example your own `experiments/<name>/dair_final.pth`).

- `--input` can hold images directly or one sub-folder per test set; the structure is mirrored under `--output`.
- Images of any size work: they are padded to a multiple of 8 and cropped back.
- `--resize W H` resizes inputs first, as in the paper (`512 512` for 6D, `640 480` for 5D).
- `--save-maps` also writes the four degradation maps (`*_map1.png` … `*_map4.png`, full to 1/8 resolution).

## Training

Put each task in its own folder with matching file names:

```
<root>/<task>/inputImages/   degraded images
<root>/<task>/gtImages/      clean references
```

Set `data.root` and the task folders in `configs/train_6d.yaml`, then train in two stages:

```bash
# Stage 1: SDP pre-training
python train.py --config configs/train_6d.yaml --stage sdp

# Stage 2: restoration network, SDP frozen
python train.py --config configs/train_6d.yaml --stage restorer \
    --sdp-weights experiments/dair_6d/sdp_final.pth

# Compound (5D): reuse the 6D SDP and train only the restoration network
python train.py --config configs/train_5d.yaml --stage restorer --sdp-weights weights/dair_6d.pth
```

The 5D command expects `weights/dair_6d.pth`; run `test.py --weights 6d` once, or download it from the release.

Resume either stage with `--resume experiments/<name>/{sdp,restorer}_last.pth`. The final model is saved as `experiments/<name>/dair_final.pth` and loads directly with `test.py`. Datasets, splits and the evaluation protocol are described in the paper and its supplementary material.

## Results

<p align="center"><img src="docs/assets/qualitative.jpg" width="100%" alt="Low-light, rain and low-light plus haze plus snow inputs restored by AdaIR, PromptIR, R2R and DAIR, with PSNR/SSIM"></p>

**Six degradations (6D), PSNR (dB).** Selected rows of Table 4 in the paper; best in bold.

| Method | Params (M) | Low-light | Dehazing | Denoising | Desnowing | Deblurring | Deraining | Average |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| AirNet | 8.93 | 8.87 | 25.92 | 28.87 | 19.08 | 22.81 | 24.92 | 21.75 |
| ADAIR | 28.78 | 12.76 | 30.15 | 28.65 | 25.86 | 25.14 | 29.56 | 25.35 |
| PromptIR | 35.59 | 14.73 | 30.41 | 23.96 | 27.08 | 26.04 | 30.01 | 25.37 |
| InstructIR | 16.00 | 15.21 | 30.25 | 28.80 | 25.76 | 24.17 | 30.05 | 25.70 |
| R2R | 19.72 | 14.46 | 29.09 | 28.90 | 30.86 | **27.37** | 30.15 | 26.81 |
| **DAIR** | 16.39 | **16.87** | **34.08** | **29.12** | **31.50** | 26.82 | **30.51** | **28.15** |

**Compound degradations (5D), PSNR (dB).** Selected rows of Table 5 in the paper; best in bold. L: low-light, H: haze, R: rain, S: snow.

| Method | H+R | L+H | L+S | L+H+R | L+H+S | Average |
|---|--:|--:|--:|--:|--:|--:|
| ADAIR | 23.51 | 22.78 | 21.35 | 21.06 | 20.46 | 21.83 |
| PromptIR | 21.78 | 20.63 | 20.74 | 19.83 | 18.42 | 20.28 |
| OneRestore | 14.27 | 17.23 | **24.10** | 19.60 | 19.54 | 18.95 |
| R2R | 17.23 | 22.56 | 20.46 | **22.20** | 20.27 | 20.54 |
| **DAIR** | **25.25** | **23.15** | 21.79 | 22.03 | **20.81** | **22.61** |

See the paper for SSIM, the full baseline list, unseen mixtures, real-world OOD images, object detection and ablations.

## Citation

```bibtex
@inproceedings{sharif2027dair,
  title     = {Spatially Resolved Priors for All-in-One Image Restoration},
  author    = {Sharif, SMA and Rehman, Abdur and Dharejo, Fayaz Ali and Timofte, Radu and Naqvi, Rizwan Ali},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

Code: MIT.

## About

**Authors:** S M A Sharif¹, Abdur Rehman¹, Fayaz Ali Dharejo², Radu Timofte², Rizwan Ali Naqvi³<br>
¹Opt-AI Inc. · ²University of Würzburg · ³Sejong University

**Contact:** apuism@gmail.com · abdurehman458@gmail.com

**Acknowledgment:** The luminance–chrominance encoders build on [LSD-TFFormer](https://github.com/sharif-apu/LSD-TFFormer) and [Retinexformer](https://github.com/caiyuanhao1998/Retinexformer).
