# Structural Distribution Inference

This project explores how an underlying distribution of structures can be inferred from noisy observations. It is motivated by inverse problems in structural biology, where experimental measurements may provide only low-dimensional projections of heterogeneous three-dimensional structures.

The aim is to investigate how different statistical loss functions behave as the inference problem becomes more difficult, particularly when observations are noisy or the orientations of the underlying structures are unknown.

The experiments use synthetic data and are implemented in PyTorch.

## Project Structure

| Directory | Experiment |
| --- | --- |
| `01_2D_Template_Inference_No_Rotation` | Learn 2D templates from noisy images generated from two Gaussian blob templates. |
| `02_2D_Template_Inference_Known_Rotation` | Infer 2D templates (a rectangle and a triangle) from noisy 1D projections with known rotation angles. |
| `03_3D_Voxel_Inference_Controlled_Rotation` | Infer 3D voxel volumes from 2D projections with known rotations about a single axis. |
| `04_3D_Voxel_Inference_Random_Rotation` | Infer 3D voxel volumes from 2D projections without access to individual observation orientations. |
| `05_3D_Cylinder_H_Distribution_Inference` | Infer a distribution of cylinder heights from noisy 2D projections at random orientations, with the cylinder radius fixed. |

Each experiment contains a synthetic data generator, an optimisation routine, statistical loss functions and plotting scripts.

## Methodology

The general approach is to represent the unknown structural distribution using a finite set of learnable prototypes. A differentiable forward model generates simulated observations from these prototypes. The prototypes are then updated using gradient-based optimisation to reduce the discrepancy between the observed and simulated data.

In the first four experiments, the learnable parameters describe pixel or voxel intensities. In the final experiment, the parameters are cylinder heights. A differentiable geometric model converts each height into a 3D volume before rotation and projection.

The default cylinder height distribution has two values, 2.0 and 4.0, with probabilities of 0.7 and 0.3, respectively. The learned height prototypes provide an empirical approximation to this distribution.

### Statistical Loss Functions

- **Cross-entropy (CE):** A kernel-mixture negative log-likelihood surrogate based on Gaussian kernels centred at simulated observations.
- **Energy distance (ED):** A distributional discrepancy based on pairwise Euclidean distances within and between observed and simulated samples.
- **Maximum mean discrepancy (MMD):** A kernel-based distributional discrepancy using a radial basis function (RBF) kernel.
- **Mean squared error (MSE):** A reconstruction baseline available in experiments 02 and 03.

Optimisation uses Adam and PyTorch automatic differentiation. The number of prototypes, noise level, grid resolution and optimisation settings can be varied through command-line arguments.

## Installation

Python 3 and the following packages are required:

- PyTorch
- NumPy
- Matplotlib

Clone the repository and install the dependencies:

```bash
git clone https://github.com/Alainspitfire/structural-distribution-inference.git
cd structural-distribution-inference

python3 -m venv .venv
source .venv/bin/activate

python -m pip install torch numpy matplotlib
```

No external dataset is required. Synthetic data are generated when an experiment is run.

## Running the Experiments

Run each experiment from its corresponding directory.

For a small initial run of experiment 01:

```bash
cd 01_2D_Template_Inference_No_Rotation

python run_optimize.py --D 32 --num_samples 50 --K 4 --steps 100 --methods ce ed mmd --outdir results/demo

python run_plot.py --outdir results/demo
```

The first command generates synthetic observations and fits the prototypes separately for each selected loss function. The second generates a PDF report using the saved results.

### Entry Scripts

| Experiment | Optimisation Script | Plotting Script |
| --- | --- | --- |
| 01 | `run_optimize.py` | `run_plot.py` |
| 02 | `run_optimize_2d.py` | `run_plots_2d.py` |
| 03 | `run_optimize.py` | `run_plots.py` |
| 04 | `run_optimization.py` | `run_plots.py` |
| 05 | `run_optimization.py` | `run_plot.py` |

To view the available arguments for an experiment, run:

```bash
python run_optimize.py --help
```

For experiments 02 and 03, explicitly supply `--true_probs 0.7 0.3` to generate data from both reference structures.

For ED and MMD, use at least two samples in each of the observed and simulated distributions.

The 3D experiments are more computationally demanding. Starting with a smaller voxel grid and fewer optimisation steps is recommended when testing the implementation.

## Experimental Outputs

Each optimisation run saves its configuration, synthetic observations, available ground-truth information, fitted parameters and loss histories.

The plotting scripts generate PDF reports containing experiment-specific diagnostics, including:

- Loss convergence curves.
- Comparisons between true and learned structures.
- Comparisons between observed and simulated projections.
- Prototype assignment distributions.
- Learned and ground-truth cylinder height distributions.

These diagnostics are used to examine convergence, reconstruction quality and the extent to which the learned prototypes capture structural heterogeneity.

## Scope and Limitations

This project is a synthetic methodological study rather than a reconstruction pipeline validated on real molecular or cryo-EM data. The experiments are designed to investigate structural inference under controlled conditions, rather than establish that one statistical loss function is universally superior.

In experiments 02 and 03, CE and MSE use orientation-matched observations, whereas ED and MMD compare pooled projections. This difference should be taken into account when comparing methods.

The random 3D rotations in experiments 04 and 05 are generated using Euler angles and are not uniformly distributed over all possible rotations.

Further work could include:

- Repeated experiments with controlled random seeds.
- Uniform sampling of three-dimensional rotations.
- Comparisons under different noise levels and numbers of prototypes.
- Evaluation on independent observations.
- Extension to more realistic molecular structures and experimental measurements.

## Acknowledgement

This project was conducted as part of my undergraduate research in Professor Erik Thiede's research group
