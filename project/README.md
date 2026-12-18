# Digital Image Processing Project — Image Processing Pipeline with GUI

A Jupyter Notebook project (SAD 409 – Image Processing) that implements **point operations** and **spatial filters** and wraps them in an **interactive GUI** (built with `ipywidgets`) for loading an image, applying operations, and comparing the results side by side.

## Features
| Group | Techniques |
|---|---|
| **Point operations** (6) | Negative, Brightness, Contrast stretching, Thresholding, Gamma correction, Log transform |
| **Smoothing filters** (3) | Mean (Average), Gaussian, Median |
| **Sharpening filters** (3) | Laplacian (two-step, composite 4-neighbour, composite 8-neighbour), Sobel edge detection, Sobel sharpening |
| **Combined pipeline** | Gaussian blur → Laplacian sharpening → Gamma |
| **Noise generators** | Salt & Pepper, Gaussian noise (to evaluate smoothing filters) |
| **Metrics** | Histograms, MSE, PSNR, sharpness score (variance of Laplacian) |

The counts satisfy the requirement for a team of 6 (≥ 3 point operations, ≥ 3 smoothing filters, ≥ 2 sharpening filters).

## GUI
* Load an image: sample image, file upload, or file path
* Optional grayscale conversion and noise injection
* Category → operation menus, with sliders that appear only when relevant
* **Before | After** side by side with histograms and statistics
* **Compare all** operations of a category in one grid
* **Save** the result (`output/`) and **Reset** the controls

## Project structure
```
project/
├── DIP_Project.ipynb                    # the notebook (code + markdown explanations + GUI)
├── requirements.txt                     # Python dependencies
├── 1_Code_Explanation_Line_by_Line.md   # explanation of every line of code (Arabic)
├── 2_How_To_Run.md                      # run guide and commands (Arabic)
└── README.md
```

## Quick start
```bash
pip install -r requirements.txt
jupyter notebook
```
Open `DIP_Project.ipynb`, choose **Kernel → Restart & Run All**, then scroll to **Part 5 — Interactive GUI**.
See `2_How_To_Run.md` for Anaconda, VS Code, Colab and troubleshooting.

## Notebook outline
| Part | Content |
|---|---|
| 0 | Environment setup, helper functions |
| 1 | Sample images; point vs local vs global operations |
| 2 | Point operations (formulas, before/after, histograms, comparison table) |
| 3 | Smoothing filters, noise models, MSE/PSNR comparison |
| 4 | Derivatives, Laplacian, Sobel, combined pipeline |
| 5 | Interactive GUI |
| 6 | Final analysis and conclusions |

## Requirements
Python 3.9+, NumPy, OpenCV, Matplotlib, scikit-image, ipywidgets, Jupyter.

## Team
Fill in the names and roles in the first cell of the notebook (4–6 students).

## Notes
* All techniques are implemented in small, commented functions and reused by the GUI.
* The notebook follows the style of the course labs: Parts → Tasks → Questions, with predictions/hand calculations verified in Python.
