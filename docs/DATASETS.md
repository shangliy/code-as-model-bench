# Dataset Layout & Provenance (`CODEASMODEL_DATA_DIR`)

`scripts/verify_all_results.py` and the per-benchmark evaluation gates resolve datasets from:
1. Explicit CLI path (`python3 scripts/verify_all_results.py /path/to/data` or `--data-dir /path/to/data`)
2. Environment variable `CODEASMODEL_DATA_DIR`
3. Default `./data` inside the repository root

You do **not** need all 13 datasets to try or verify individual tasks:
- **Zero downloads:** run `python3 scripts/demo.py` (pure NumPy only).
- **Single-benchmark verification:** run `python3 scripts/verify_all_results.py /path/to/data --only mnist,ag_news`.

---

## Expected Directory Tree

```text
data/
├── mnist.npz                                   # 1. MNIST (28x28)
├── fmnist/                                     # 2. Fashion-MNIST
│   ├── train-images-idx3-ubyte.gz
│   ├── train-labels-idx1-ubyte.gz
│   ├── t10k-images-idx3-ubyte.gz
│   └── t10k-labels-idx1-ubyte.gz
├── cifar10/cifar-10-batches-py/                # 3. CIFAR-10 (Python pickled batches)
│   ├── data_batch_1 ... data_batch_5
│   └── test_batch
├── coco_pose_mini.npz                          # 4. COCO-Pose Mini (48x48 RGB crops, 17 keypoints)
├── pennfudan/PennFudanPed/                     # 5. Penn-Fudan Pedestrian Segmentation
│   ├── PNGImages/*.png
│   └── PedMasks/*_mask.png
├── ml-100k/                                    # 6. MovieLens-100K
│   ├── u.data
│   └── u.item
├── ml-1m/                                      # 7. MovieLens-1M
│   ├── ratings.dat
│   └── movies.dat
├── amazon_music/                               # 8. Amazon Digital Music 5-Core
│   └── Digital_Music_5.json.gz
├── lastfm2k/                                   # 9. HetRec 2011 Last.fm-2K
│   ├── user_artists.dat
│   ├── user_friends.dat
│   └── user_taggedartists.dat
├── adult/                                      # 10. UCI Adult Census
│   ├── adult.data
│   └── adult.test
├── cal_housing/                                # 11. California Housing
│   └── housing.csv
├── ag_news/                                    # 12. AG News (127K)
│   ├── train.csv
│   └── test.csv
└── UCI HAR Dataset/                            # 13. UCI HAR Smartphone Sensors
    ├── train/{X_train.txt,y_train.txt}
    └── test/{X_test.txt,y_test.txt}
```

---

## Primary Sources & Split Protocols

| # | Benchmark ID | Official Source | Held-Out Split Protocol |
|---:|---|---|---|
| 1 | `mnist` | Keras/Google storage `mnist.npz` (`x_train`, `y_train`, `x_test`, `y_test`) | 50k Train / 10k Val / 10k Official Test (`seed=42`) |
| 2 | `fmnist` | [Zalando Research Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | 50k Train / 10k Val / 10k Official Test (`seed=42`) |
| 3 | `cifar10` | [University of Toronto CIFAR-10 Python](https://www.cs.toronto.edu/~kriz/cifar.html) | 45k Train / 5k Val / 10k Official Test (`seed=42`) |
| 4 | `coco_pose` | [HuggingFace `rom1x38/COCO_keypoints`](https://huggingface.co/datasets/rom1x38/COCO_keypoints) (preprocessed — see below) | Image-Disjoint 70/10/20 (773 Train / 105 Val / 253 Test crops, `seed=42`) |
| 5 | `pennfudan_seg` | [UPenn Penn-Fudan Pedestrian](https://www.cis.upenn.edu/~jshi/ped_html/) (`PennFudanPed.zip`) | Image-Disjoint 119 Train / 17 Val / 34 Test @ 64×64 (`seed=42`) |
| 6 | `ml-100k` | [GroupLens MovieLens-100K](https://grouplens.org/datasets/movielens/100k/) | Strict Chronological Per-User 70/10/20 · Full-Catalog 1,682 items |
| 7 | `ml-1m` | [GroupLens MovieLens-1M](https://grouplens.org/datasets/movielens/1m/) | Strict Chronological Per-User 70/10/20 · Full-Catalog 3,706 items |
| 8 | `amazon_seq` | [UCSD Amazon Reviews v2 (`Digital_Music_5.json.gz`)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) | Strict Chronological Leave-One-Out (`min_item>=12`, `min_user>=6`, 797 items) |
| 9 | `lastfm_social` | [GroupLens HetRec 2011 Last.fm-2K](https://grouplens.org/datasets/hetrec-2011/) | Per-User 70/10/20 (`min_artist>=3`, `min_user>=10`, train-only tags, 4,614 artists) |
| 10 | `adult` | [UCI ML Repository Adult Census](https://archive.ics.uci.edu/dataset/2/adult) | Official `adult.data` (27.6k Train / 5k Val) + `adult.test` (16,281 Test) |
| 11 | `cal_housing` | [Pace & Barry (1997) `housing.csv`](https://github.com/ageron/handson-ml2/blob/master/datasets/housing/housing.csv) | 70/10/20 Random Split (`seed=42`, 20,640 districts) |
| 12 | `ag_news` | [AG News Corpus (`train.csv`, `test.csv`)](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv) | Official 110k Train / 10k Val / 7,600 Test |
| 13 | `uci_har` | [UCI HAR Smartphone Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | Official Subject-Disjoint Split (17 Train / 4 Val / 9 Unseen Test subjects) |

---

## `coco_pose_mini.npz` Schema & Preprocessing Recipe

Because MS COCO 2017 full imagery is multi-gigabyte, benchmark #4 (`coco_pose`) evaluates **top-down 48×48 RGB person-crop 17-keypoint regression** built from public MS COCO 2017 person annotations ([`rom1x38/COCO_keypoints`](https://huggingface.co/datasets/rom1x38/COCO_keypoints)):

- **Filtering:** Person bounding boxes with `>= 8` visible COCO-17 keypoints (`v > 0`) and minimum bbox side `>= 32 px`.
- **Crop & Normalization:** Expand each ground-truth person bounding box by `15%` margin, crop and resize with bilinear interpolation to `48×48×3` (`uint8`), and normalize each joint's `(x, y)` coordinates into `[0, 1]` relative to the padded crop box.
- **Archive Keys (`coco_pose_mini.npz`):**
  - `images`: `uint8` array of shape `(1131, 48, 48, 3)` (RGB crop pixels)
  - `keypoints`: `float32` array of shape `(1131, 17, 2)` (normalized `(x, y)` in `[0, 1]`, `0.0` when invisible)
  - `vis`: `uint8` array of shape `(1131, 17)` (`1` if labeled/visible, `0` if unlabeled)
  - `image_ids`: `int64` array of shape `(1131,)` (original COCO `image_id` used to enforce zero-leakage image-disjoint splitting)

> **Important Note on `coco_pose` Baseline:** Because crops are top-down person-centered boxes, a `136 B` constant mean-pose baseline already achieves `73.70%` PCK@0.15 on the 253 held-out test crops. Models should be judged on lift above the mean-pose prior (`+3.15 pp` to `76.85%` for our `6.20 KB` pure-NumPy Track A model vs. `+2.23 pp` to `75.93%` for a `9.51 MB` Random Forest).
