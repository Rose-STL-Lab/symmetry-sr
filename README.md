# Discovering Symbolic Differential Equations with Symmetry Invariants

This repository contains the experiment code for our paper on discovering partial differential equations from data. We use differential invariants as building blocks for symbolic regression so that the search respects a system’s known symmetries.

*Transactions on Machine Learning Research* (TMLR) published the paper in March 2026 with **Featured Certification**. NeurIPS selected it for presentation in the **2026 Journal Track**. [Paper and reviews](https://openreview.net/forum?id=9t1dEyYfPc) · [NeurIPS Journal Track announcement](https://blog.neurips.cc/2026/10/15/announcing-the-neurips-2026-journal-track/)

## Experiments

Each guide lists its dependencies and commands. Start in the corresponding method directory and follow the guide’s setup instructions.

| Method and guide | Systems covered in this repository |
| --- | --- |
| [Sparse regression (SINDy)](sindy/README.md) | Boussinesq and 2D reaction–diffusion |
| [Genetic programming (PySR)](gp/README.md) | Boussinesq, 2D Darcy flow, and 2D reaction–diffusion |
| [Symbolic transformer](transformer/README.md) | Boussinesq, using a pretrained transformer |

## Data

- **2D Darcy flow.** The dataset is included. From the `gp/` directory, use `../data/ReacDiff/darcy.h5` as the dataset argument. [Darcy dataset](data/ReacDiff/darcy.h5)
- **Boussinesq.** Create `data/boussinesq/` at the repository root. Open the notebook in its own directory, set the HDF5 output path to `../../data/boussinesq/boussinesq_1_dt_1e-3.h5`, and run it to generate the solution and its derivatives. [Boussinesq notebook](data_gen/boussinesq/boussinesq.ipynb)
- **2D reaction–diffusion.** Create `data/ReacDiff2D/` at the repository root, then run the notebook from its own directory. Set `noise_level`, `symmetry_breaking`, and `eps_sb` for the experiment you want to run. [Reaction–diffusion notebook](data_gen/reac_diff/reac_diff.ipynb)

## Third-party code

The constrained SINDy estimator, extended PDE library, STLSQ2 optimizer, and parts of the reaction–diffusion notebook adapt code from PySINDy. Its copyright and MIT license notice are included here. [PySINDy](https://github.com/dynamicslab/pysindy/tree/v1.7.5) · [PySINDy license notice](LICENSES/PySINDy.txt)

## Citation

If you use this code, please cite the journal article.

```bibtex
@article{yang2026discovering,
  author  = {Jianke Yang and Manu Bhat and Bryan Hu and Yadi Cao and Nima Dehmamy and Robin Walters and Rose Yu},
  title   = {Discovering Symbolic Differential Equations with Symmetry Invariants},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  month   = mar,
  issn    = {2835-8856},
  url     = {https://openreview.net/forum?id=9t1dEyYfPc},
  note    = {Featured Certification, {J2C} Certification}
}
```
