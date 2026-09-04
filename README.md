# T³S: Think in Thermal Time for Generalizable Crop Mapping from Satellite Image Time Series

Official repository for **T³S (Thermal Time-based Temporal Sampling)**, a simple, model-agnostic approach for improving the generalization of crop mapping models across years and regions.

🏆 **Accepted at the 11th Workshop on Computer Vision in Plant Phenotyping and Agriculture (CVPPA), ECCV 2026, Malmö, Sweden**

📄 **Paper:** [arXiv:2506.12885](https://arxiv.org/abs/2506.12885)  
🌱 **CVPPA 2026:** [Workshop Proceedings](https://cvppa2026.github.io/proceedings)

> **Code release:** implementation and reproducibility scripts will be added to this repository.

---

## TL;DR

Crop development does not strictly follow calendar time. Depending on temperature, the same crop can reach the same phenological stage substantially earlier or later across different years.

**T³S replaces calendar-time sampling with thermal-time sampling.** Satellite observations are re-indexed using cumulative growing degree days (**cGDD**), so that observations corresponding to similar crop development stages are more consistently aligned across years.

This simple input-level strategy:

- improves cross-year and cross-region generalization,
- substantially improves uncertainty calibration,
- remains effective in low-data and early-season settings,
- requires no architectural modification, and
- can be applied to different model families.

---

## Method

T³S uses accumulated temperature as a proxy for crop development.

<p align="center">
  <img src="assets/t3s_method_figure.png" width="900">
</p>

<p align="center">
  <em>
    Overview of T³S. Instead of sampling observations at uniform calendar-time
    intervals, T³S re-indexes the season by cumulative growing degree days (cGDD)
    and samples observations at equal thermal-time intervals.
  </em>
</p>

For day $i$, growing degree days are computed as

$$
\mathrm{GDD}_i =
\max\left(
0,\,
\frac{T_{\max,i} + T_{\min,i}}{2} - T_{\mathrm{base}}
\right).
$$

The cumulative growing degree days up to day $d$ are then

$$
\mathrm{cGDD}_d =
\sum_{i=1}^{d} \mathrm{GDD}_i.
$$

Instead of sampling satellite observations uniformly in calendar time, T³S samples them uniformly along the thermal-time axis.

The procedure consists of four steps:

1. **Compute daily thermal units** using growing degree days.
2. **Accumulate GDD into cGDD**, re-indexing the season from calendar time to thermal time.
3. **Divide the cGDD range into equal thermal-time intervals.**
4. **Select the least-cloudy Sentinel-2 observation from each interval.**

The resulting sequence can be passed directly to the downstream model.

**No architecture changes are required.**

The central idea is simple:

> **Calendar time tells us when an observation was acquired; thermal time better reflects where the crop is in its development.**

Because thermal time accumulates faster under warmer conditions and slower under colder conditions, T³S naturally adapts the temporal sampling density to crop development.

---

## Results

On the SwissCrop cross-year benchmark, T³S consistently improves both predictive performance and uncertainty calibration.

| Method | Accuracy ↑ | mIoU ↑ | IoU ↑ | ECE ↓ |
|---|---:|---:|---:|---:|
| U-TAE | 71.2 | 17.3 | 55.3 | 5.1 |
| MC-Dropout | 71.9 | 17.3 | 56.1 | 3.4 |
| Thermal Positional Encoding | 71.3 | 17.1 | 55.5 | 7.7 |
| Deformable Sampling | 75.4 | 20.5 | 60.5 | 6.3 |
| **T³S + U-TAE** | **77.0** | **21.5** | **62.6** | **1.1** |

Compared with the standard calendar-time U-TAE baseline, T³S provides a substantial gain in accuracy while reducing calibration error by nearly **5×**.

T³S also improves performance when applied to a pretrained Earth observation foundation model and improves cross-region transfer on the TimeMatch benchmark.

---

## Sampling vs. Encoding

Temperature information can be incorporated into crop mapping models in different ways.

A common approach is to **encode thermal time inside the model**, for example through thermal positional encoding.

T³S instead uses thermal information to determine **which observations are presented to the model**.

In our comparison, both approaches use the same cloud-aware observation selection mechanism, allowing us to isolate the effect of **sampling versus encoding**.

| Setting | Method | Accuracy ↑ | ECE ↓ |
|---|---|---:|---:|
| Leave-one-year-out | DS + TPE | 76.4 | 6.3 |
| Leave-one-year-out | **T³S** | **77.0** | **1.1** |
| Early-season prediction | DS + TPE | 64.2 | 12.1 |
| Early-season prediction | **T³S** | **68.2** | **3.4** |
| 10% labels | DS + TPE | 69.0 | 4.3 |
| 10% labels | **T³S** | **72.3** | **1.5** |

Sampling provides several practical advantages:

- works with CNN and RNN backbones that do not use positional encodings,
- works with embedding-based Earth observation pipelines,
- can be applied to pretrained models without modifying their architecture,
- can be used without introducing additional trainable components.

---

## Operational Robustness

T³S remains effective under realistic operational constraints.

### Early-season crop mapping

When only observations from the first part of the growing season are available, T³S maintains higher accuracy and substantially better uncertainty calibration.

### Limited labels

T³S is also robust when only a fraction of the training labels are available.

With only **10% of the labels**, T³S still reaches **72.3% accuracy**, surpassing the standard U-TAE model trained with the full dataset.

This makes thermal-time sampling particularly useful in settings where annotated crop data are scarce or predictions are required before the end of the growing season.

---

## Cross-Region Generalization

The benefits of thermal-time sampling are not limited to cross-year transfer within Switzerland.

On the **TimeMatch** benchmark, T³S also improves transfer between Denmark and southern France using a different model backbone.

| Transfer | Method | Accuracy ↑ | F1 ↑ | ECE ↓ |
|---|---|---:|---:|---:|
| South of France → Denmark | PSE+LTAE | 31.6 | 31.8 | 37.9 |
| South of France → Denmark | TPE | 27.3 | 26.4 | 44.0 |
| South of France → Denmark | **T³S + PSE+LTAE** | **38.6** | **36.4** | **31.0** |
| Denmark → South of France | PSE+LTAE | 36.5 | 36.3 | 37.3 |
| Denmark → South of France | TPE | 47.4 | 49.7 | 26.3 |
| Denmark → South of France | **T³S + PSE+LTAE** | **57.7** | **59.2** | **7.2** |

These results indicate that thermal-time alignment can help reduce temporal distribution shifts not only between years, but also across geographically distinct growing environments.

---

## SwissCrop Dataset

The paper introduces **SwissCrop**, a country-scale, multi-year Sentinel-2 crop mapping dataset for Switzerland paired with daily temperature data.

**SwissCrop is distributed as part of the extended [SwissCrop25 benchmark](https://huggingface.co/datasets/EOA-team/SwissCrop25).**

### Dataset

👉 **[SwissCrop25 on Hugging Face](https://huggingface.co/datasets/EOA-team/SwissCrop25)**

SwissCrop contains the data used for the cross-year experiments in the T³S paper and is included within the broader SwissCrop25 benchmark.

The dataset combines:

- multi-year Sentinel-2 satellite image time series,
- field-level crop labels,
- daily temperature information,
- country-scale coverage of Switzerland.

If you use the **SwissCrop subset introduced with T³S**, please cite **both the T³S paper and the SwissCrop25 dataset paper**.

---

## Paper

### T³S: Think in Thermal Time for Generalizable Crop Mapping from Satellite Image Time Series

**Accepted at the 11th Workshop on Computer Vision in Plant Phenotyping and Agriculture (CVPPA), ECCV 2026.**

**Mehmet Ozgur Turkoglu, Sélène Ledain, Thomas Lauber, Jeffrey Zweidler, and Helge Aasen**

Earth Observation of Agroecosystems Team, Agroscope, Switzerland  
ETH Zurich, Switzerland

📄 **[Read the paper on arXiv](https://arxiv.org/abs/2506.12885)**  
🌱 **[CVPPA 2026 Proceedings](https://cvppa2026.github.io/proceedings)**

---

## Citation

If you use T³S, please cite:

```bibtex
@article{turkoglu2025t3s,
  title         = {{$T^{3}S$: Think in Thermal Time for Generalizable Crop Mapping from Satellite Image Time Series}},
  author        = {Turkoglu, Mehmet Ozgur and Ledain, Selene and Zweidler, Jeffrey and Lauber, Thomas and Aasen, Helge},
  journal       = {arXiv preprint arXiv:2506.12885},
  year          = {2025},
  eprint        = {2506.12885},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2506.12885}
}
