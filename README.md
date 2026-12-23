<div align="center">

<img src="docs/images/banner.svg" width="100%" alt="Transient Object Removal from Urban LiDAR Point Clouds. Divya Natekar, Summer Guided Study 2025, NYU Tandon Center for Urban Science + Progress. Background: laser scan of a Brooklyn street corner.">

<br><br>

[![Python](https://img.shields.io/badge/Python-3.10--3.12-0a4b72?style=flat-square&logo=python&logoColor=white)](https://www.python.org/) [![Open3D](https://img.shields.io/badge/Open3D-point%20clouds-0a4b72?style=flat-square)](https://www.open3d.org/) [![scikit-learn](https://img.shields.io/badge/scikit--learn-KNN-0a4b72?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/) [![Code: MIT](https://img.shields.io/badge/Code-MIT-14867b?style=flat-square)](LICENSE) [![Scan: CC BY 4.0](https://img.shields.io/badge/Scan-CC%20BY%204.0-14867b?style=flat-square)](#data)

**[See the poster](#poster)** &nbsp;·&nbsp; **[How it works](#method)** &nbsp;·&nbsp; **[Results](#results)** &nbsp;·&nbsp; **[Run it](#getting-started)** &nbsp;·&nbsp; **[Credits](#credits)**

</div>

## Overview

A laser scanner on a busy street records everything in front of it, including people walking past and cars driving through. These passing objects end up as smeared, ghost-like points that hide the permanent scene (buildings, kerbs, street furniture) and make the scan harder to use for modelling.

This project removes them from a scan of the **Jay St – Willoughby St intersection in Brooklyn, New York**. A K-Nearest Neighbors model labels each point *permanent* or *transient*, working from each of the scan's four corners in turn. Separate notebooks simulate how a scanner's position and field of view decide which points it can see.

<table>
<tr>
<td width="33%"><img src="docs/images/scan-raw.svg" width="100%" alt="The original scan, with streaks and clusters of passing people and vehicles across the street"></td>
<td width="33%"><img src="docs/images/scan-removed.svg" width="100%" alt="Only the points removed in the first pass, in teal"></td>
<td width="33%"><img src="docs/images/scan-after.svg" width="100%" alt="The street after filtering, with the road mostly clear"></td>
</tr>
<tr>
<td align="center"><b>Before</b><br><sub>The original scan</sub></td>
<td align="center"><b>Removed</b><br><sub>Points taken out by the first pass</sub></td>
<td align="center"><b>After</b><br><sub>Four passes, corner-order trial 24</sub></td>
</tr>
</table>

<table>
<tr>
<td align="center" width="25%"><h3>1,360,985</h3><sub>points in the scan</sub></td>
<td align="center" width="25%"><h3>16</h3><sub>passes: 4 loops × 4 corners</sub></td>
<td align="center" width="25%"><h3>348,443</h3><sub>points removed in the first pass</sub></td>
<td align="center" width="25%"><h3>24</h3><sub>corner orders compared</sub></td>
</tr>
</table>

## Poster

Presented at the **BATWorks Climate Event** and the **NYU CUSP Fall Showcase**. Click the poster to open the PDF.

<a href="LiDAR_Presentation_Using_ML_KNN.pdf"><img src="docs/images/poster.svg" width="100%" alt="Project poster: Transient Object Removal from LiDAR Point Clouds using Machine Learning. Student: Divya Natekar. Faculty mentor: Prof. Debra Laefer, NYU CUSP."></a>

<sub>The poster's first-pass figure (267,029 points) comes from trial 1 of the corner-order experiment. The results below come from the main notebook, which uses different KNN settings.</sub>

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

<details>
<summary><b>Read each step in detail</b></summary>

<br>

1. **Pre-processing (once).** The scan is voxel-downsampled at 0.10 m, normals are estimated from 16 nearest neighbours, and the ground plane is fitted with RANSAC (distance threshold 0.05 m, 3 points per sample, 1,000 iterations).
2. **Features.** In every pass, each remaining point gets three features: its height above the ground plane, its local density (inverse of the mean distance to its 16 nearest neighbours), and the vertical component of its surface normal.
3. **Labels.** Training labels come from two reference clouds made by hand: a cleaned version of the scan (*keep*) and a sample of transient points (*remove*). A point within 0.08 m of a reference point takes that label; points near neither stay unlabelled.
4. **Corner focus.** Each pass belongs to one corner of the scan's bounding box. A 95° wedge facing into the scene from that corner (in the horizontal plane) decides where the training sample comes from: three-quarters from inside the wedge, where possible.
5. **Classification.** The features are standardised and a K-Nearest Neighbors classifier (k = 7, scikit-learn) is fitted on up to 100,000 labelled points per class. It then predicts *keep* or *remove* for every remaining point, not only those inside the wedge.
6. **Iteration.** The kept points become the input to the next pass: four loops over the four corners, 16 passes in all.
7. **Final alignment.** After the last pass, only points within 0.10 m of the hand-cleaned reference are kept.

</details>

### What the model looks at

<table>
<tr>
<td width="33%"><img src="docs/images/feature-height.svg" width="100%" alt="Top-down map of the scan coloured by height above the ground plane"></td>
<td width="33%"><img src="docs/images/feature-density.svg" width="100%" alt="Top-down map of the scan coloured by local point density"></td>
<td width="33%"><img src="docs/images/feature-normal.svg" width="100%" alt="Top-down map of the scan coloured by the vertical part of the surface normal"></td>
</tr>
<tr>
<td align="center"><b>Height</b><br><sub>How far a point is above the ground</sub></td>
<td align="center"><b>Density</b><br><sub>How crowded its surroundings are</sub></td>
<td align="center"><b>Normal</b><br><sub>Which way its surface faces</sub></td>
</tr>
</table>

<sub>These maps illustrate the three features on the scan voxelised at 0.12 m, with density counted within 0.35 m. The pipeline itself uses 0.10 m voxels and the 16 nearest neighbours.</sub>

### Related experiments

- **Corner-order trials** ([`Machine_Learning_Model-KNN-24_Trials.ipynb`](Machine_Learning_Model-KNN-24_Trials.ipynb)): the same per-pass classification run for 24 corner orders taken from the trial schedule, in two phases of four passes each (192 passes in total), to see how the order affects what is removed. This version uses a distance-weighted KNN (k = 15) built on a KD-tree.
- **Octree density filter** ([`LiDAR_Using_Octree_based_KNN.ipynb`](LiDAR_Using_Octree_based_KNN.ipynb)): a different, non-learned approach. The scan is reduced to the centroids of occupied octree cells and indexed with a KD-tree. From each corner, every point's neighbourhood density is counted within a radius that grows with distance from that corner, and points below a density percentile are removed. The radius and percentile settings are chosen by grid search on F1 score against the hand-made references (the chosen setting removes the lowest 30% at each corner).

## Results

<img src="docs/images/removals.svg" width="100%" alt="Line chart of points removed in each of 16 passes, falling from 348,443 in the first pass to 27,324, 8,306 and 5,317 in the rest of loop 1, and to 260 in the last pass">

- **The first corner does most of the work.** Each later loop removes far fewer points, and an exponential fit to the removals per pass gives R² ≈ 0.999.
- **923,259 points remain** after 16 passes, before the final alignment to the hand-cleaned reference (step 7 of the method).
- **Corner order.** The 24 trials write their per-pass counts to `trial_outputs/trial_removal_summary.csv` and plot how the orders compare.

<details>
<summary><b>See the numbers for all 16 passes</b></summary>

<br>

| Points removed | Corner 1 | Corner 2 | Corner 3 | Corner 4 |
|---|---:|---:|---:|---:|
| **Loop 1** | 348,443 | 27,324 | 8,306 | 5,317 |
| **Loop 2** | 2,627 | 2,284 | 1,200 | 1,006 |
| **Loop 3** | 713 | 619 | 382 | 251 |
| **Loop 4** | 160 | 264 | 131 | 260 |

The notebook's own table shows 4,703 for the last pass, because it also counts the points dropped by the final alignment.

</details>

## Limitations

- The classifier is trained on labels taken from hand-made reference clouds of the same scan, so results are reported as points removed per pass, not as accuracy on held-out data.
- The main notebook's last step snaps the final output to the hand-cleaned reference, so the final point count is not an independent measure of the method.
- The scanner corners are the corners of the scan's bounding box, and the field of view is a 2-D wedge; the KNN notebooks do not trace lines of sight or occlusion (the separate scanner notebooks explore that).
- Known issue: when a point lies near both references, the tie-break compares distances computed on the original, non-downsampled points rather than on the current points, so those few ambiguous labels can be wrong.
- Features are geometric only (height, density, normal direction); the scan's intensity and colour are not used.

## Repository structure

| Path | What it does |
|---|---|
| [`Machine_Learning_Model-Using-KNN.ipynb`](Machine_Learning_Model-Using-KNN.ipynb) | Main pipeline: voxelisation, RANSAC ground plane, features, KNN classification over 4 loops × 4 corners, plots |
| [`Machine_Learning_Model-KNN-24_Trials.ipynb`](Machine_Learning_Model-KNN-24_Trials.ipynb) | The same filtering for 24 corner orders, in two phases of four passes |
| [`LiDAR_Using_Octree_based_KNN.ipynb`](LiDAR_Using_Octree_based_KNN.ipynb) | Octree density filter: KD-tree neighbourhood counts from each corner |
| [`scanner-at-fixed-origin.ipynb`](scanner-at-fixed-origin.ipynb) | Visibility filtering from a fixed scanner with a cone-shaped field of view |
| [`sweep-scanner-program.ipynb`](sweep-scanner-program.ipynb) | 2-D sweep scanner with line-of-sight occlusion |
| [`2D-horizontal-sweep-Task-B.ipynb`](2D-horizontal-sweep-Task-B.ipynb) | The sweep scanner moving along the X axis |
| [`2D-grid-points-excluded-and-remaining.ipynb`](2D-grid-points-excluded-and-remaining.ipynb) | Which grid points a scanner keeps or excludes under visibility rules |
| [`new-3d-prob-sweep-scan.ipynb`](new-3d-prob-sweep-scan.ipynb) | Angle-binned sweep that keeps the nearest point in each direction |
| [`3D-triangle-problem.ipynb`](3D-triangle-problem.ipynb) | Points inside a ±22.5° pyramidal field of view in 3-D |
| [`isosceles-triangle-problem.ipynb`](isosceles-triangle-problem.ipynb) | Symmetric 45° field of view from the scanner origin |
| [`right-angled-triangle-problem.ipynb`](right-angled-triangle-problem.ipynb) | Detecting right angles between points, a cue for walls, kerbs and steps |
| [`sketchfab-lidar-mesh.ipynb`](sketchfab-lidar-mesh.ipynb) | Loading and plotting a coloured PLY point cloud in 3-D |
| [`LiDAR_Presentation_Using_ML_KNN.pdf`](LiDAR_Presentation_Using_ML_KNN.pdf) | The project poster |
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

The point cloud is **[Jay St / Willoughby St in Brooklyn](https://sketchfab.com/3d-models/jay-st-willoughby-st-in-brooklyn-b91817d516da42f08ef757b90940f6c6)**, a terrestrial laser scan by **Vũ Võ**, published on Sketchfab under the [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) license. Download it from that page in its original `.ply` format (about 27 MB; a free Sketchfab account is needed). The scan file is not included in this repository.

<img src="docs/images/voxelisation.svg" width="100%" alt="Top-down view of the scan, original on the left and voxelised at 0.12 m on the right">

<sub>The scan from above: 1,360,985 points (left) and voxelised at 0.12 m (right), coloured by height.</sub>

## Credits

| Role | Credit |
|---|---|
| **Author** | Divya Natekar: code, notebooks, analysis and poster |
| **Faculty mentor** | Prof. Debra Laefer, NYU Center for Urban Science + Progress (CUSP) |
| **Program** | Summer Guided Study 2025, NYU Tandon School of Engineering, Center for Urban Science + Progress |
| **Support** | NYU Tandon CUSP Experiential Learning Scholarship |
| **Laser scan** | [Jay St / Willoughby St in Brooklyn](https://sketchfab.com/3d-models/jay-st-willoughby-st-in-brooklyn-b91817d516da42f08ef757b90940f6c6) by [Vũ Võ](https://sketchfab.com/vuvo), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **Tools** | [Open3D](https://www.open3d.org/), [scikit-learn](https://scikit-learn.org/), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/), [CloudCompare](https://www.cloudcompare.org/) |
| **Banner font** | [Geist](https://github.com/vercel/geist-font), SIL Open Font License 1.1 |

**References cited in the poster**

1. Laefer, D. F., O'Keeffe, E., Chandna, K., Hertz, K., Zhu, J., Lejano, R., Vo, A. V., Bertolotto, M., & Ofterdinger, U. (2025). Low-Cost, LiDAR-Based, Dynamic, Flood Risk Communication Viewer. *Remote Sensing*, 17(4), 592. [doi.org/10.3390/rs17040592](https://doi.org/10.3390/rs17040592)
2. Nurunnabi, A., Teferle, F., Laefer, D. F., Chen, M., & Ali, M. M. (2024). Development of a Precise Tree Structure from LiDAR Point Clouds. *The International Archives of the Photogrammetry, Remote Sensing and Spatial Information Sciences*, XLVIII-2-2024, 301–308. [doi.org/10.5194/isprs-archives-xlviii-2-2024-301-2024](https://doi.org/10.5194/isprs-archives-xlviii-2-2024-301-2024)

The work as written during the guided study is preserved under the [`summer-2025`](https://github.com/divyanatekar08/lidar-point-cloud/tree/summer-2025) tag.

## License

The code and notebooks are released under the [MIT License](LICENSE), copyright © 2025 Divya Natekar.

The scan belongs to Vũ Võ and is licensed separately under CC BY 4.0. The scan pictures here are made from it, with changes: filtered, voxelised, recoloured and cropped.

<div align="center">
<br>

**Divya Natekar** · MS in Urban Data Science, NYU Tandon School of Engineering

[Portfolio](https://divya-natekar-portfolio.vercel.app) &nbsp;·&nbsp; [LinkedIn](https://www.linkedin.com/in/divya-yeshwant-natekar/) &nbsp;·&nbsp; [GitHub](https://github.com/divyanatekar08)

</div>
