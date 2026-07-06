# AdverseMoE

Official project page for:

**AdverseMoE: A Degradation-Semantic Information Fusion Framework for Weather-Invariant Aerial Object Detection**

AdverseMoE is a degradation-semantic information fusion framework for robust aerial object detection under adverse weather, including fog, dust, and low-light conditions. The key idea is to use vision-language priors during training to improve degradation perception and semantic robustness, while keeping the deployed detector fully visual and free of text input.

> Code, trained models, and dataset preparation scripts will be released progressively.

<p align="center">
  <img src="figure/Fig.2.png" width="92%" alt="AdverseMoE framework">
</p>

## Highlights

- **Degradation-semantic information fusion.** AdverseMoE introduces degradation text and semantic text as complementary training priors for adverse-weather aerial object detection.
- **DSTD-AODD dataset.** We construct the Aerial Object Detection Dataset with Degraded-Semantic Text Descriptions (DSTD-AODD), which contains clear, foggy, dusty, low-light, and real-degradation aerial scenes with offline text descriptions.
- **DenseManifold Degradation Prompting.** DMDP converts degradation descriptions into soft routing labels, replacing coarse one-hot weather labels with continuous degradation distributions.
- **Deployment-friendly inference.** All text-related branches are removed after training. At inference, AdverseMoE requires no text input, no VLM inference, and no CLIP text encoding.

## Motivation

Aerial object detection under adverse weather is difficult because degradation changes both image appearance and detector-friendly feature distributions. Real scenes often contain mixed and gradual degradations, making a single weather label insufficient. Meanwhile, restoration-first pipelines may improve visual quality but can introduce over-restoration, insufficient restoration, or new feature shifts that harm detection.

AdverseMoE addresses these issues by injecting two types of text priors during training:

- **Degradation text** describes the composition of fog, dust, low light, and no obvious degradation.
- **Semantic text** describes stable scene cues, such as traffic layout, roads, vehicles, intersections, and object-context relations.

These priors guide the model to learn weather-invariant visual representations, but they are not used during testing.

<p align="center">
  <img src="figure/Fig.1.png" width="92%" alt="Motivation of adverse-weather aerial object detection">
</p>

## Method Overview

AdverseMoE contains three main parts.

### 1. DenseManifold Degradation Prompting

Conventional all-in-one restoration methods often use discrete one-hot degradation labels. However, adverse aerial scenes can contain mixed degradations. DMDP uses VLM-generated degradation text to produce a soft degradation distribution, for example:

```text
[fog: 0.70, dust: 0.15, low-light: 0.10, clear: 0.05]
```

This soft target supervises the mixture-of-experts routing and helps the restoration branch handle complex adverse conditions.

### 2. Shared-Weight Dual-Stream Detection

The detector processes both the original adverse image and the restored image. The original stream preserves authentic scene evidence, while the restored stream provides visibility-enhanced cues. The two streams share encoder weights to keep the model parameter-efficient.

### 3. Text-Guided Semantic Consistency

Semantic text is encoded during training and used to guide the fused visual representation toward stable scene cues. Dual-Stream Alignment Loss (DSAL) reduces the feature gap between original and restored streams, while Text-Guided Causal-Consistency Loss (TGCCL) encourages weather-invariant semantic learning.

During inference, the text encoder, VLM-generated labels, and text-guided losses are discarded.

## DSTD-AODD Dataset

DSTD-AODD is built from VisDrone and contains simulated and real adverse-weather aerial scenes.

Dataset download:

- Baidu Netdisk: [DSTD-AODD.zip](https://pan.baidu.com/s/14awdyXzvFC_xPoc1iG4IjQ?pwd=7654)
- Extraction code: `7654`

| Split | Train | Test | Description |
| --- | ---: | ---: | --- |
| Clear | 3000 | 700 | Original clear aerial images |
| Foggy | 3000 | 700 | Synthetic fog degradation |
| Dusty | 3000 | 700 | Synthetic dust degradation |
| Low-light | 3000 | 700 | Synthetic low-light degradation |
| Real degradation | -- | 2477 | Real adverse-weather aerial images |

Each training image is paired with:

- a degradation text prior parsed into a four-dimensional soft distribution;
- a semantic text prior constrained to the CLIP text encoder input length.

No text description is required for test-time images.

<p align="center">
  <img src="figure/Fig.5.png" width="92%" alt="DSTD-AODD dataset overview">
</p>

## Main Results

### DSTD-AODD

AP<sub>50</sub> is reported for each subset. The Total score is the sum of the five subset-wise AP<sub>50</sub> scores.

| Method | Year Venue | Clear | Foggy | Dusty | Low-light | Real | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DiffusionDet | 2023 ICCV | 66.083 | 62.681 | 65.076 | 64.284 | 30.875 | 288.999 |
| DSNet | 2021 TIP | 66.913 | 63.237 | 66.385 | 65.673 | 32.448 | 294.656 |
| BADNet | 2023 AAAI | 66.953 | 63.266 | 66.505 | 65.439 | 32.147 | 294.310 |
| MASFNet | 2025 TGRS | 66.551 | 63.491 | 66.162 | 65.307 | 31.848 | 293.359 |
| **AdverseMoE** | -- | **67.595** | **64.708** | **67.217** | **65.733** | **33.479** | **298.732** |

### Cross-Dataset Generalization

Models are evaluated without fine-tuning on the target datasets.

| Method | DroneVehicle-Night | DroneVehicle-Foggy | DAWN-S |
| --- | ---: | ---: | ---: |
| DiffusionDet | 26.957 | 32.084 | 7.070 |
| DSNet | 27.362 | 33.258 | 8.859 |
| BADNet | 27.438 | 33.722 | 7.679 |
| MASFNet | 27.282 | 33.647 | 8.011 |
| **AdverseMoE** | **28.128** | **34.846** | **9.344** |

### Efficiency

AdverseMoE removes all text-related modules during inference. Compared with the base detector, it adds only **+0.197M** parameters and **+11.2 ms** latency while achieving the best Total score on DSTD-AODD.

| Method | Extra latency | Extra params | Total |
| --- | ---: | ---: | ---: |
| PhyDAE | +18.0 ms | +2.010M | 264.443 |
| BaryIR | +20.0 ms | +5.319M | 267.221 |
| MASFNet | +9.1 ms | +0.320M | 293.359 |
| AdverseMoE | +11.2 ms | +0.197M | **298.732** |

<p align="center">
  <img src="figure/Fig.12.png" width="70%" alt="Efficiency comparison">
</p>

## Qualitative Results

### Simulated Adverse Weather

<p align="center">
  <img src="figure/Fig.6.png" width="92%" alt="Detection results on simulated adverse-weather scenes">
</p>

### Real Adverse Weather

<p align="center">
  <img src="figure/Fig.7.png" width="92%" alt="Detection results on real adverse-weather scenes">
</p>

### Cross-Dataset Generalization

<p align="center">
  <img src="figure/Fig.8.png" width="92%" alt="Cross-dataset qualitative results">
</p>

## Interpretability

DMDP produces smoother and more interpretable expert-routing distributions for mixed degradations.

<p align="center">
  <img src="figure/Fig.10.png" width="78%" alt="DMDP gating probability distributions">
</p>

TGCCL guides the detector to focus on stable scene structures rather than degradation-specific appearance changes.

<p align="center">
  <img src="figure/Fig.11.png" width="78%" alt="Text-guided semantic consistency visualization">
</p>

## Repository Plan

The following resources will be organized in this repository:

- model implementation of AdverseMoE;
- training and evaluation scripts;
- DSTD-AODD construction scripts;
- pretrained weights and detection results;
- instructions for reproducing the main tables.

## Citation

If this work is useful for your research, please cite the manuscript:

```bibtex
@article{wan2026adversemoe,
  title   = {AdverseMoE: A Degradation-Semantic Information Fusion Framework for Weather-Invariant Aerial Object Detection},
  author  = {Wan, Yu and Li, Jie and Lin, Liupeng and Zhang, Zaiyan and Li, Yiliang and Yuan, Qiangqiang and Shen, Huanfeng and Zhang, Liangpei},
  year    = {2026},
  note    = {Manuscript}
}
```

## Contact

For questions about the paper or dataset, please contact:

- Yu Wan: `2024282140091@whu.edu.cn`
- Jie Li: `jli89@sgg.whu.edu.cn`
