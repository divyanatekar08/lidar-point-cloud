<div align="center">

# Transient Object Removal from Urban LiDAR Point Clouds

**Removing pedestrians and vehicles from a terrestrial laser scan of a Brooklyn intersection with corner-by-corner K-Nearest Neighbors classification, RANSAC ground fitting and scanner-visibility simulations.**

[![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Open3D](https://img.shields.io/badge/Open3D-point%20clouds-1E88E5)](https://www.open3d.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-KNN-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

NYU CUSP Guided Research · Summer 2025 · Advisor: Prof. Debra Laefer

Presented at the BATWorks Climate Event and the NYU CUSP Fall Showcase

</div>

![Top-down view of the Jay St – Willoughby St scan, original and voxelised at 0.12 m](docs/images/voxelisation.jpg)

<sub>Top-down view of the scan used in this project: 1,360,985 points (left) and the same scan voxelised at 0.12 m (right), coloured by height.</sub>

## Contents

- [Overview](#overview)
- [Method](#method)
- [Results](#results)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Data](#data)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Overview

A terrestrial laser scanner (TLS) on a busy street records everything in front of it, including people walking past and cars driving through. These transient objects appear as smeared, ghost-like points that hide the permanent scene (buildings, kerbs, street furniture) and make the scan harder to use for modelling.

This project removes those transient points from a scan of the **Jay St – Willoughby St intersection in Brooklyn, New York**. It classifies points as *permanent* or *transient* with a K-Nearest Neighbors model, repeated from each of the scan's four corners in turn so that each pass focuses on the part of the scene that corner faces. Separate notebooks simulate how a scanner's position and field of view decide which points it can see.

## Method

The main pipeline is in [`Machine_Learning_Model-Using-KNN.ipynb`](Machine_Learning_Model-Using-KNN.ipynb).

```mermaid
flowchart TB
    A["Raw scan<br/>1,360,985 points"] --> B["Voxel downsample, 0.10 m"]
    B --> C["Estimate normals (k = 16)<br/>RANSAC ground plane, fitted once"]
    R[("Hand-made references<br/>manual-filtering.ply: keep<br/>jw-noise-points.ply: remove")]

    subgraph PASS["One pass, repeated 16 times: loops 1–4 × corners 1–4"]
        direction TB
        F["Features for every remaining point:<br/>height above ground plane,<br/>local density, vertical normal component"]
        L["Labels: a point within 0.08 m<br/>of a reference point takes its label"]
        S["Training sample: up to 100,000 per class,<br/>3 : 1 from inside the current corner's<br/>95° field-of-view wedge"]
        K["Standardise features,<br/>fit KNN classifier (k = 7)"]
        P["Predict keep or remove<br/>for every remaining point"]
        F --> S
        L --> S
        S --> K
        K --> P
    end

    C --> F
    C --> L
    R --> L
    P -->|"kept points go to the next pass"| F
    P --> Z["After pass 16: keep only points<br/>within 0.10 m of the keep reference"]
    Z --> O["Output point cloud"]
```

1. **Pre-processing (once).** The scan is voxel-downsampled at 0.10 m, normals are estimated from 16 nearest neighbours, and the ground plane is fitted with RANSAC (distance threshold 0.05 m, 3 points per sample, 1,000 iterations).
2. **Features.** In every pass, each remaining point gets three features: its height above the ground plane, its local density (inverse of the mean distance to its 16 nearest neighbours), and the vertical component of its surface normal.
3. **Labels.** Training labels come from two reference clouds made by hand: a cleaned version of the scan (*keep*) and a sample of transient points (*remove*). A point within 0.08 m of a reference point takes that label; points near neither stay unlabelled.
4. **Corner focus.** Each pass belongs to one corner of the scan's bounding box. A 95° wedge facing into the scene from that corner (in the horizontal plane) decides where the training sample comes from: three-quarters from inside the wedge, where possible.
5. **Classification.** The features are standardised and a K-Nearest Neighbors classifier (k = 7, scikit-learn) is fitted on up to 100,000 labelled points per class. It then predicts *keep* or *remove* for every remaining point, not only those inside the wedge.
6. **Iteration.** The kept points become the input to the next pass: four loops over the four corners, 16 passes in all.
7. **Final alignment.** After the last pass, only points within 0.10 m of the hand-cleaned reference are kept.

Two related experiments:

- **Corner-order trials** ([`Machine_Learning_Model-KNN-24_Trials.ipynb`](Machine_Learning_Model-KNN-24_Trials.ipynb)): the same per-pass classification run for 24 corner orders taken from the trial schedule, in two phases of four passes each (192 passes in total), to see how the order affects what is removed. This version uses a distance-weighted KNN (k = 15) built on a KD-tree.
- **Octree density filter** ([`LiDAR_Using_Octree_based_KNN.ipynb`](LiDAR_Using_Octree_based_KNN.ipynb)): a different, non-learned approach. The scan is reduced to the centroids of occupied octree cells and indexed with a KD-tree. From each corner, every point's neighbourhood density is counted within a radius that grows with distance from that corner, and points below a density percentile are removed. The radius and percentile settings are chosen by grid search on F1 score against the hand-made references (the chosen setting removes the lowest 30% at each corner).

## Results

Removals per pass from the main notebook's run:

| Pass | Corner | Points removed |
|---|---|---:|
| Loop 1 | 1 | 348,443 |
| Loop 1 | 2 | 27,324 |
| Loop 1 | 3 | 8,306 |
| Loop 1 | 4 | 5,317 |
| Loop 2 | 1–4 | 2,627 · 2,284 · 1,200 · 1,006 |
| Loop 4 | 1–4 | 160 · 264 · 131 · 260 |

- Most transient points are removed at the first corner. Each later pass removes far fewer, and an exponential fit to the removals per pass gives R² ≈ 0.999, showing the filtering settles after a few loops.
- After 16 passes, 923,259 points remain, before the final alignment (step 7 under [Method](#method)).
- The 24 corner-order trials write their per-pass counts to `trial_outputs/trial_removal_summary.csv` and plot how the different orders compare.

`LiDAR_Presentation_Using_ML_KNN.pdf` summarises the method and results with figures. The work was presented at the **BATWorks Climate Event** and the **NYU CUSP Fall Showcase**.

## Repository structure

| Path | What it does |
|---|---|
| `Machine_Learning_Model-Using-KNN.ipynb` | Main pipeline: voxelisation, RANSAC ground plane, features, KNN classification over 4 loops × 4 corners, plots |
| `Machine_Learning_Model-KNN-24_Trials.ipynb` | The same filtering for 24 corner orders, in two phases of four passes |
| `LiDAR_Using_Octree_based_KNN.ipynb` | Octree density filter: KD-tree neighbourhood counts from each corner |
| `scanner-at-fixed-origin.ipynb` | Visibility filtering from a fixed scanner with a cone-shaped field of view |
| `sweep-scanner-program.ipynb` | 2-D sweep scanner with line-of-sight occlusion |
| `2D-horizontal-sweep-Task-B.ipynb` | The sweep scanner moving along the X axis |
| `2D-grid-points-excluded-and-remaining.ipynb` | Which grid points a scanner keeps or excludes under visibility rules |
| `new-3d-prob-sweep-scan.ipynb` | Angle-binned sweep that keeps the nearest point in each direction |
| `3D-triangle-problem.ipynb` | Points inside a ±22.5° pyramidal field of view in 3-D |
| `isosceles-triangle-problem.ipynb` | Symmetric 45° field of view from the scanner origin |
| `right-angled-triangle-problem.ipynb` | Detecting right angles between points, a cue for walls, kerbs and steps |
| `sketchfab-lidar-mesh.ipynb` | Loading and plotting a coloured PLY point cloud in 3-D |
| `LiDAR_Presentation_Using_ML_KNN.pdf` | Presentation of the method and results |
| `docs/images/` | Figures used in this README |

The geometry notebooks (scanners, sweeps, triangles) run on generated points and need no data files.

## Getting started

**Requirements:** Python 3.10–3.12 (the versions Open3D publishes packages for).

```bash
# 1. Clone the repository
git clone https://github.com/divyanatekar08/lidar-point-cloud.git
cd lidar-point-cloud

# 2. Create a virtual environment and install the dependencies
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Start Jupyter
jupyter lab
```

Then download the scan (see [Data](#data)), save it in the repository folder as `jay-willoughby.ply`, and open a notebook.

> **Note:** the KNN notebooks also read the two hand-made reference clouds, `manual-filtering.ply` and `jw-noise-points.ply`, and the trials notebook reads its corner-order schedule from `divya trials.xlsx`. These files are not in the repository, so the KNN notebooks show their saved outputs but cannot be re-run as they are.

## Data

The point cloud is **[Jay St / Willoughby St in Brooklyn](https://sketchfab.com/3d-models/jay-st-willoughby-st-in-brooklyn-b91817d516da42f08ef757b90940f6c6)**, a terrestrial laser scan by **Vũ Võ**, published on Sketchfab under the [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) license. Download it from that page in its original `.ply` format (about 27 MB; a free Sketchfab account is needed).

The scan is not included in this repository and is not covered by this repository's license.

## Limitations

- The classifier is trained on labels taken from hand-made reference clouds of the same scan, so results are reported as points removed per pass, not as accuracy on held-out data.
- The main notebook's last step snaps the final output to the hand-cleaned reference, so the final point count is not an independent measure of the method.
- The scanner corners are the corners of the scan's bounding box, and the field of view is a 2-D wedge; the KNN notebooks do not trace lines of sight or occlusion (the separate scanner notebooks explore that).
- Known issue: when a point lies near both references, the tie-break compares distances computed on the original, non-downsampled points rather than on the current points, so those few ambiguous labels can be wrong.
- Features are geometric only (height, density, normal direction); the scan's intensity and colour are not used.

## Acknowledgements

- **Prof. Debra Laefer**, NYU Center for Urban Science + Progress (CUSP), who guided this research.
- **NYU Tandon CUSP Experiential Learning Scholarship**, which supported the project.
- **Vũ Võ**, for publishing the scan under an open license.

The work as written during the guided study is preserved under the [`summer-2025`](https://github.com/divyanatekar08/lidar-point-cloud/tree/summer-2025) tag.

## License

The code and notebooks in this repository are released under the [MIT License](LICENSE). Copyright © 2025 Divya Natekar.

The point-cloud data belongs to its author and is licensed separately (CC BY 4.0, see [Data](#data)).

## Author

**Divya Natekar** · MS in Urban Data Science, NYU Tandon School of Engineering
[Portfolio](https://divya-natekar-portfolio.vercel.app) · [LinkedIn](https://www.linkedin.com/in/divya-yeshwant-natekar/) · [GitHub](https://github.com/divyanatekar08)
