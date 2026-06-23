# DSTG-AdverseDet

## A Degradation and Semantic Text Guided Dual Stream Detector Under Adverse Weather Conditions

**DSTG-AdverseDet** is proposed for robust UAV and airborne remote sensing object detection under adverse weather, including **fog**, **dust**, and **low illumination**.

Adverse weather weakens aerial imagery by reducing contrast, distorting color statistics, and obscuring small densely distributed targets. Existing restoration-first pipelines can improve image visibility, but the restored images may introduce artifacts or new domain shifts that are harmful to object detection. DSTG-AdverseDet addresses this problem by using large-model text knowledge during training while keeping inference fully visual.

<p align="center">
  <img src="figure/Fig.2.png" width="92%" alt="DSTG-AdverseDet pipeline">
</p>

## Motivation

Object detection in adverse-weather aerial scenes faces two main challenges:

- **Coarse degradation representation.** Real aerial scenes often contain mixed degradations, such as fog with low illumination or local dust-like color shifts. One-hot weather labels cannot describe this continuous degradation composition.
- **Restoration-induced feature shift.** Image restoration may improve visual quality but can also introduce artifacts, over-smoothing, or subtle residual noise. These changes may shift the restored image away from the detector's preferred feature distribution.

DSTG-AdverseDet is designed to inject degradation-level and semantic-level text priors during training, while removing all text-guidance paths during inference.

## Method

DSTG-AdverseDet contains three main components.

### Training-only Dual Text Prior

Qwen3-VL generates two complementary descriptions for each training image:

- **Degradation text**, which estimates the composition of fog, dust, insufficient lighting, and no obvious degradation.
- **Semantic text**, which describes stable scene cues such as roads, vehicles, intersections, bridges, and traffic layouts.

These text priors are only used during training. At inference time, Qwen3-VL, the text encoder, and all text-related losses are removed.

### DenseManifold Degradation Prompting

DenseManifold Degradation Prompting (DMDP) replaces one-hot weather labels with VLM-derived soft degradation distributions. Instead of forcing an image into a single weather category, DMDP supervises the mixture-of-experts routing with continuous degradation probabilities.

This allows the restoration branch to better represent mixed conditions such as:

```text
[fog: 0.70, dust: 0.15, low-light: 0.10, clear: 0.05]
```

### Shared-weight Dual-stream Detection

The detector jointly processes the original adverse image and the restored image through two weight-shared streams. The original stream preserves authentic scene evidence, while the restored stream provides complementary visibility-enhanced cues.

Two losses are introduced:

- **DSAL**, which aligns original and restored feature distributions.
- **TGCCL**, which uses semantic text to encourage the fused representation to focus on weather-invariant scene evidence.

## DSTD-AODD Dataset

The paper constructs **DSTD-AODD**, an aerial object detection dataset with degraded-semantic text descriptions. It contains clear, foggy, dusty, and low-light partitions, as well as a real-degradation test set.

<p align="center">
  <img src="figure/Fig.5.png" width="92%" alt="DSTD-AODD dataset">
</p>

Each training image is paired with:

- a degradation text prior parsed into a four-dimensional probability distribution;
- a semantic text prior constrained to the CLIP text encoder input length.

No text input is required during testing or deployment.

## Results on DSTD-AODD

DSTG-AdverseDet achieves the best AP<sub>50</sub> across all weather partitions.

| Method | Clear | Foggy | Dusty | Lowlight | Real | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DiffusionDet | 66.083 | 62.681 | 65.076 | 64.284 | 30.875 | 288.999 |
| DSNet | 66.913 | 63.237 | 66.385 | 65.673 | 32.448 | 294.656 |
| BADNet | 66.953 | 63.266 | 66.505 | 65.439 | 32.147 | 294.310 |
| **DSTG-AdverseDet** | **67.595** | **64.708** | **67.217** | **65.733** | **33.479** | **298.732** |

## Cross-dataset Generalization

Without fine-tuning on target domains, DSTG-AdverseDet also improves detection on DroneVehicle and DAWN.

| Method | DroneVehicle-Night | DroneVehicle-Foggy | DAWN-S |
| --- | ---: | ---: | ---: |
| DiffusionDet | 26.957 | 32.084 | 7.070 |
| DSNet | 27.362 | 33.258 | 8.859 |
| BADNet | 27.438 | 33.722 | 7.679 |
| **DSTG-AdverseDet** | **28.128** | **34.846** | **9.344** |

## Visual Comparisons

### Simulated Adverse Weather

<p align="center">
  <img src="figure/Fig.6.png" width="92%" alt="Detection visualization on simulated adverse weather">
</p>

### Real Adverse Weather

<p align="center">
  <img src="figure/Fig.7.png" width="92%" alt="Detection visualization on real adverse weather">
</p>

## Interpretability

DMDP produces smoother and more interpretable routing distributions under mixed degradations.

<p align="center">
  <img src="figure/Fig.10.png" width="78%" alt="Gating probability distributions">
</p>

TGCCL encourages the detector to focus on stable scene structures rather than weather-specific appearance changes.

<p align="center">
  <img src="figure/Fig.11.png" width="78%" alt="Semantic text guidance visualization">
</p>

## Efficiency

DSTG-AdverseDet removes all text-related modules during inference. The deployed model remains a visual detector with zero text-processing cost.

<p align="center">
  <img src="figure/Fig.12.png" width="70%" alt="Efficiency comparison">
</p>

The method adds only **0.197M** parameters over the baseline while achieving the best overall detection performance.

