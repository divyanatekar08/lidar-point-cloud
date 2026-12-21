# Transient Object Removal in Urban LiDAR Point Clouds

NYU CUSP guided research, Summer 2025, under the guidance of Professor Debra Laefer. Awarded the NYU Tandon CUSP Experiential Learning Scholarship.

Dense LiDAR scans of a city street pick up people and vehicles that are only passing through. This project removes those transient objects from scans of the Jay St – Willoughby St intersection in Brooklyn, keeping the permanent buildings and street structure, by simulating a terrestrial laser scanner (TLS) and filtering for visibility and occlusion.

## Approach

- **Scanner simulation:** a terrestrial laser scanner is placed at each of the intersection's four corners, and points are filtered corner by corner so occlusions are seen from several angles.
- **KNN classification:** a K-Nearest Neighbors model, trained on a hand-cleaned reference cloud (`manual-filtering.ply`) and a noise cloud (`jw-noise-points.ply`), labels each point as transient or permanent. Voxelisation, RANSAC and feature engineering prepare the data.
- **Octree-based KNN:** octree downsampling and a KD-Tree make the neighbor searches faster and lighter on memory.
- **24 trials:** every order of the four corners, run in two passes, for 192 outputs in all, to compare filtering results.

## Notebooks

| Notebook | What it does |
|---|---|
| `Machine_Learning_Model-Using-KNN.ipynb` | Main KNN filtering pipeline with RANSAC, voxelisation and feature engineering |
| `Machine_Learning_Model-KNN-24_Trials.ipynb` | The same filtering across all 24 corner orders, in two passes |
| `LiDAR_Using_Octree_based_KNN.ipynb` | Octree downsampling and KD-Tree KNN filtering |
| `sweep-scanner-program.ipynb`, `2D-horizontal-sweep-Task-B.ipynb`, `new-3d-prob-sweep-scan.ipynb` | Simulated sweep scanners with line-of-sight occlusion |
| `scanner-at-fixed-origin.ipynb`, `2D-grid-points-excluded-and-remaining.ipynb` | Visibility filtering from a fixed scanner position |
| `3D-triangle-problem.ipynb`, `right-angled-triangle-problem.ipynb`, `isosceles-triangle-problem.ipynb` | 3D triangle geometry checks on the point cloud |
| `sketchfab-lidar-mesh.ipynb` | Exporting LiDAR meshes to Sketchfab |

`LiDAR_Presentation_Using_ML_KNN.pdf` presents the method and results. A 3D view of the scan is on [Sketchfab](https://skfb.ly/6TPSy).

## Tools

Python, Open3D, scikit-learn, NumPy, pandas, SciPy, Matplotlib, trimesh

## Author

Divya Natekar, MS in Urban Data Science, NYU Tandon School of Engineering ([LinkedIn](https://www.linkedin.com/in/divya-yeshwant-natekar/) · [Portfolio](https://divya-natekar-portfolio.vercel.app))
