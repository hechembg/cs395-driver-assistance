# Datasets and licenses

All three sources are public and need no account or API key. `data/download_data.py`
downloads them from the links below and checks the byte size of every archive.

| Source | Used for | Archive | License / terms (as verified Dec 2026) | Commercial use? |
|---|---|---|---|---|
| **GTSRB**, the German Traffic Sign Recognition Benchmark (Stallkamp et al., 2011/2012). Training set, "fixed" release | 6 sign classes: stop, yield, no entry, speed limit 30/50, children crossing | `GTSRB-Training_fixed.zip`, 187 MB, [sid.erda.dk mirror](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html) | **No formal license.** The authors' page ([GitHub, where benchmark.ini.rub.de now redirects](https://github.com/houbensebastian/GermanTrafficSignBenchmarks)) only asks users to cite the IJCNN 2011 paper. It says the datasets "remain available for download and reference". The archive has no license file. Third‑party mirrors label it GPL‑3.0 (Hugging Face) or CC0 (Kaggle). The authors did not set those labels, so they are not authoritative. | **Unclear: treat as academic/research use only, with citation.** |
| **GTSDB**, the German Traffic Sign Detection Benchmark (Houben et al., 2013). Same authors and hosting | Background patches from German road scenes. Also German sign crops for the "collection shift" test (never used for training) | `FullIJCNN2013.zip`, 1.66 GB, 900 full images at 1360×800 | Same situation as GTSRB: free to download, citation requested, no formal license | **Unclear: academic/research use only** |
| **Udacity Self‑Driving Car Dataset 2 ("Autti")** | car, truck, pedestrian, cyclist, red and green traffic lights, background patches. Also occluded crops for the occlusion shift test | `object-dataset.tar.gz`, 3.55 GB, 15,000 frames at 1920×1200, Mountain View CA, daylight, 2 Hz | **MIT.** Udacity's [LICENSE.md](https://github.com/udacity/self-driving-car/blob/master/LICENSE.md) says "Datasets are released under MIT". The [README](https://github.com/udacity/self-driving-car/tree/master/annotations) adds that the data is "intended for educational purposes only" and that labels are incomplete. | Yes (MIT) |
| **ResNet18 ImageNet weights** (torchvision `IMAGENET1K_V1`) | Frozen feature extractor | 45 MB | torchvision code is BSD‑3. The weights were trained on ImageNet, whose terms allow non‑commercial research and education only. | Weights: research/education |

**Citations to include in the report**

- J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. *The German Traffic Sign Recognition Benchmark: A multi-class classification competition.* IJCNN 2011.
- J. Stallkamp et al. *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition.* Neural Networks 32, 2012.
- S. Houben et al. *Detection of traffic signs in real-world images: The German Traffic Sign Detection Benchmark.* IJCNN 2013.
- Udacity, *self-driving-car* repository, annotated driving dataset 2 (Autti), 2016, MIT license.
- K. He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016.

**PII**

- Udacity frames show real pedestrians and cyclists, and sometimes licence plates, in public streets.
- We only use small square crops (64×64 px) without identity labels, and we never redistribute images. The repository ships code, not data.
- No face or plate is legible at this resolution in practice, but the raw frames on disk are full resolution. Treat `data/raw/` accordingly.

**Known data-quality issues** (documented and handled in `src/data.py`)

- Udacity has missing and duplicated boxes; Roboflow's audit found problems in about 33% of frames.
  - We drop duplicate boxes (same frame and class, IoU > 0.7).
  - Background patches avoid every labelled box, but an *unlabelled* object can still fall inside a "background" patch. This is a source of label noise.
- GTSRB comes in tracks of 30 frames of the *same physical sign*. Splitting by image would leak near‑duplicates, so we split by track.
- Udacity frames come at 2 Hz. We split by 30‑second drive chunks.
