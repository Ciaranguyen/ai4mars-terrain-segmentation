# Mars Terrain Segmentation on AI4Mars Navcam Images: Classical Image Processing vs. Machine Learning

Semantic segmentation of Mars terrain (soil, bedrock, sand, big rock) on grayscale Navcam images from the Curiosity rover, using the AI4Mars dataset. The project builds a classical image-processing pipeline, measures what each step contributes, and compares it against Random Forest and U-Net baselines, including robustness to synthetic image degradation and the effect of image restoration.

## Motivation
<!-- TODO (write in your own words, 3-5 sentences): why Mars terrain, why compare classical vs. learned methods, what question you wanted to answer. -->

## Data
- **AI4Mars v0.6** (merged release), Curiosity Navcam subset (`msl/ncam`): 16,064 labeled training images and 322 expert-labeled test images, 1024×1024, 8-bit grayscale. Source: Zenodo record 15995036. The dataset is **not** included in this repository.
- Classes: soil, bedrock, sand, big rock; unlabeled pixels (void) are ignored in scoring.
- Images were downsampled to 512×512 for processing (area interpolation for images, nearest neighbour for labels); scores are computed at the original 1024×1024 resolution.
- Main evaluation uses the **min3** expert labels (pixels where at least 3 experts agreed).
- Train/validation split is grouped by sol (Mars day) to avoid near-duplicate frames leaking across splits. A second split (Split-2) trains on early-mission images and tests on late-mission images.

## What the data looks like (measured)
- Dark and low-contrast images: median brightness 59/255, median standard deviation 22.
- Uneven illumination within an image: on average 68 gray levels between the brightest and darkest 64×64 blocks.
- Strong class imbalance: big rock is only 0.79% of labeled pixels; about 45% of pixels are void.
- Sensor noise (σ ≈ 3) and JPEG blocking (ratio 0.990) were measured and found negligible.

## Methods
| Level | Description |
|---|---|
| **A** | Classical pipeline (main contribution): CLAHE, median filter, block-wise Otsu thresholding, Canny edges, connected components, 7 hand-crafted region features, and a rule tree whose 9 thresholds are tuned by random search on 300 training images |
| A′ | Same rule tree applied on SLIC superpixels |
| B0 | Logistic Regression on 32 features per superpixel |
| B | Random Forest on 32 features per superpixel |
| B+ | B plus 28 neighbouring-superpixel features |
| B++ | B+ plus 17 wide-window (64–256 px) features |
| C⁻ | Shallow U-Net (3-level encoder) |
| C | U-Net with a full ResNet-18 encoder (ImageNet-pretrained), 3 seeds |

## Results (322 test images, min3 labels)
![Method comparison](figs/readme_method_comparison.png)

| Level | mIoU | 95% CI (bootstrap) | Pixel acc. | IoU soil | IoU bedrock | IoU sand | IoU big rock |
|---|---|---|---|---|---|---|---|
| A | 0.346 | 0.306–0.387 | 0.641 | 0.507 | 0.495 | 0.381 | 0.000 |
| A′ | 0.339 | 0.306–0.373 | 0.630 | 0.486 | 0.452 | 0.418 | 0.000 |
| B0 | 0.472 | 0.444–0.498 | 0.763 | 0.693 | 0.529 | 0.659 | 0.007 |
| B | 0.567 | 0.529–0.685 | 0.852 | 0.788 | 0.653 | 0.744 | 0.083 |
| B+ | 0.585 | 0.552–0.637 | 0.876 | 0.821 | 0.730 | 0.746 | 0.044 |
| B++ | 0.592 | 0.554–0.696 | 0.876 | 0.821 | 0.741 | 0.737 | 0.067 |
| C⁻ | 0.796 | 0.697–0.872 | 0.966 | 0.953 | 0.920 | 0.912 | 0.401 |
| C | **0.840 ± 0.027** | 0.716–0.885 | 0.981 | 0.977 | 0.943 | 0.955 | 0.484 |

U-Net is reported as mean ± std over 3 seeds (0.802, 0.860, 0.857). Paired Wilcoxon tests (Holm-corrected, 287 images) are in the notebook.

### Key findings
1. **Which classical steps matter:** removing the median filter or CLAHE lowers validation mIoU by 0.066 and 0.039, the largest effects in the ablation.
2. **Hand-crafted features separate classes poorly:** the best Fisher ratio is only 0.148 (roughness); shape features barely help. The rule tree misses big rock because it assumes rocks are small regions, while most big-rock area comes from very large rocks.
3. **Robustness** (figure below; degraded runs use one seed per method, the undegraded point is the main-table value): the classical pipeline is almost unaffected by blur (0% to −12% mIoU), while U-Net drops by up to 81% on blurred images.
4. **Restoration:** restoring with the correct degradation model (Wiener filter with the known PSF, inverse gamma) almost fully recovers segmentation, e.g. U-Net 3-class mIoU on blurred images goes from 0.130 to 0.912. Generic smoothing raises SSIM but does not help U-Net.
5. **Distribution shift (Split-2):** the classical pipeline barely changes between early and late mission (0.258 → 0.254), while Random Forest B+ drops from 0.524 to 0.432.

![Robustness to synthetic degradation](figs/readme_robustness.png)

More figures, with English captions: [figs/README.md](figs/README.md).

## Repository structure
```
mars_terrain_segmentation.ipynb   # main notebook, outputs exactly as run (markdown and plot labels in Vietnamese)
make_readme_figs.py               # draws the two English figures above from results/summary.json
code/        # bac_a.py (classical pipeline), feats_b.py, bac_b.py (A′ to B++),
             # train_unet.py, eval_unet.py (C⁻, C), degrade.py (robustness),
             # metrics.py, unet_io.py, analysis.py (metrics, tests, figures)
splits/      # image ID lists for each split
figs/        # figures, with English captions in figs/README.md
results/     # summary.json (all numbers in this README), logs and metrics
```
<!-- TODO: adjust to the folders you actually include -->

## How to reproduce
- Runs on Google Colab (U-Net training used a Tesla T4 GPU, about 1 hour per seed).
- Set the variable `P` in the notebook to your own Google Drive folder, and set `CHAY_LAI = True` to rerun experiments instead of reading saved results. The first run downloads AI4Mars from Zenodo and builds the 512×512 cache.
- Not included because of size: image cache, superpixel features, U-Net checkpoints, Random Forest models, the raw dataset.

### Note on the U-Net seed-42 result
Section 6 of the notebook prints U-Net mIoU 0.864 for seed 42. That table was generated before seed 42 was re-evaluated: the original checkpoint could not be reproduced, and re-evaluating the saved checkpoint gives 0.802. The last two cells of the notebook document this check. The reported result, **0.840 ± 0.027**, is the mean over 3 seeds and includes the re-evaluated seed 42.

## Limitations
- Restoration experiments use a known PSF; on real images the PSF must be estimated, so real gains will be smaller.
- With min3 labels, big rock appears in only 5 test images, so conclusions about this class are uncertain.
- Robustness and restoration experiments with U-Net use a single seed.
- The 9 rule-tree thresholds are found by random search; differences below 0.01 in the ablation are not conclusive.
- The area range of the big-rock rule is too narrow, which prevents the classical pipeline from detecting large rocks.

## What I learned
<!-- TODO (write in your own words, 3-5 sentences). -->

## References
- AI4Mars dataset, v0.6, Zenodo record 15995036.
<!-- TODO: add the AI4Mars paper and any other references you cite in the report -->

## Context
Developed as individual work for the Digital Image Processing course at Phenikaa University, Vietnam (2026).
