# Figures

`readme_*.png` are drawn in English by `make_readme_figs.py` from `results/summary.json`.
All other figures are exported from the notebook; their in-figure labels are in Vietnamese, so each has an English caption here.

| File | Caption |
|---|---|
| `readme_method_comparison.png` | mIoU of every method on the 322 test images (min3 labels), with 95% bootstrap confidence intervals. U-Net: mean ± std over 3 seeds. |
| `readme_robustness.png` | mIoU under 10 synthetic degradations (brightness, Gaussian noise, motion blur). Degraded runs use one seed per method; the undegraded point is the main-table value. |
| `11_raw_images_and_labels.png` | Four Navcam images (top) and their expert labels (bottom): soil, bedrock, sand, big rock, void. |
| `12_brightness_contrast.png` | Distribution of mean brightness and contrast over 600 images, with the darkest, lowest-contrast and brightest examples. |
| `12b_histograms_extreme_images.png` | Grey-level histograms of the three extreme images. |
| `13_uneven_illumination.png` | Mean brightness by 64×64 block position: images are brighter in some regions than others, so one global threshold does not fit. |
| `14_noise.png` | Estimated sensor-noise σ (Immerkær method) on raw test images, with a zoomed-in patch. |
| `15_jpeg_fourier.png` | Fourier magnitude spectrum and JPEG blocking ratio: blocking artifacts are negligible. |
| `16_class_location_maps.png` | Share of each class among labeled pixels, and the probability of each class at each image position. |
| `17_big_rock_sizes.png` | Size distribution of individual big rocks (log scale), counted by rock and by pixel. |
| `21_contrast_enhancement.png` | Six contrast-enhancement methods on the lowest-contrast image, with histograms. |
| `21b_histogram_matching.png` | Histogram matching on the darkest, median and brightest images. |
| `22a_denoising_real_image.png` | Four spatial filters on a real image: filtered result, removed component, and Sobel gradient magnitude. |
| `22b_denoising_synthetic_noise.png` | Denoising synthetic Gaussian noise (σ = 10) and 3% salt-and-pepper noise, with PSNR and SSIM. |
| `23_frequency_domain_filtering.png` | Ideal, Butterworth and Gaussian low-pass filters (D0 = 40) and a Gaussian high-pass filter: ringing comparison. |
| `24_texture_by_class.png` | Mean Fourier spectrum and GLCM texture statistics of single-class patches. |
| `25_edges_and_thresholding.png` | Sobel, Laplacian and Canny edges, and global vs. block-wise Otsu thresholding. |
| `26_morphology.png` | Opening and closing on the binary mask; top-hat and black-hat on the grey image. |
| `31_pipeline_A_typical_image.png` | Pipeline A step by step on an image with near-median mIoU. |
| `31b_pipeline_A_failure_big_rock.png` | Failure case: the image with the most big rock; the rule tree misses the large rock. |
| `41_features_by_class.png` | Distribution of 11 region features by class, ranked by Fisher ratio. |
| `51_psf_spectrum.png` | Magnitude of the transfer function of a 9-pixel horizontal motion-blur PSF; its near-zeros make inverse filtering unstable. |
| `53_before_after_restoration.png` | Four degradations and their restorations, with PSNR and SSIM; the starred method was chosen on validation images. |
| `54_restoration_vs_segmentation.png` | Segmentation mIoU on clean, degraded and restored test images for pipeline A and U-Net. |

The notebook's section-6 comparison figure is not included here: it was generated before seed 42 was re-evaluated and shows an outdated U-Net value (see the main README).
