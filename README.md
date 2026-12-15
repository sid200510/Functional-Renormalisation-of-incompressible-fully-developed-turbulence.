# Functional Renormalisation of Incompressible, Fully Developed Turbulence

Ongoing research on the scaling of structure functions in homogeneous and isotropic turbulence, using the nonperturbative (functional) renormalization group (NPRG/FRG).

**Author:** Sai Siddhartha Bajrang Kancharlapalli, Dual Degree (B.Tech + M.Tech), Aerospace Engineering, IIT Madras

📄 **Write-up:** [`docs/FRG_writeup.pdf`](docs/FRG_writeup.pdf) (LaTeX source in [`docs/latex/`](docs/latex/))
📝 **Derivation notes:** [`frg_ns_equations.pdf`](frg_ns_equations.pdf)
💻 **Code:** [`src/frg_solver.py`](src/frg_solver.py)

```
├── README.md
├── requirements.txt
├── frg_ns_equations.pdf     # detailed derivation notes
├── src/
│   └── frg_solver.py        # MPI solver for the flow equations
└── docs/
    ├── FRG_writeup.pdf      # write-up
    ├── figures/             # figures used in this README
    └── latex/               # LaTeX source of the write-up
```

---

## Problem

In fully developed turbulence the longitudinal structure functions scale as

$$
S_n(\ell) = \left\langle \left\{ \left[ \mathbf{u}(\mathbf{x}+\boldsymbol{\ell}) - \mathbf{u}(\mathbf{x}) \right] \cdot \frac{\boldsymbol{\ell}}{\ell} \right\}^{n} \right\rangle \sim \ell^{\zeta_n}.
$$

Kolmogorov (K41) predicts $\zeta_n = n/3$ and $E(p) \sim p^{-5/3}$. Experiments show that $\zeta_n$ deviates from $n/3$ at higher $n$.

The goal is to obtain $\zeta_n$, and the relations between them, from the symmetries of the Navier–Stokes field theory within a systematic NPRG treatment.

## Background

The work builds on the FRG approach of Canet, Delamotte, Wschebor and co-workers. The time-gauged Galilean symmetry and the time-gauged shift of the response fields give exact Ward identities. These fix the form of the effective average action $\Gamma_\kappa$. All the nontrivial physics is in a part $\tilde{\Gamma}_\kappa$ that must stay invariant under both symmetries.

## My contributions

1. **A novel ansatz.** The running viscosity-type and noise-type functions depend on the covariant material derivative $\tilde{D}_t = \partial_t + u_i \nabla_i$ as well as on $-\nabla^2$:

$$
f^{X}_{\kappa}\left(\tilde{D}_t, -\nabla^2\right) = \sum_{m,n} a^{X}_{\kappa,mn} \left(\tilde{D}_t\right)^{m} \left(-\nabla^2\right)^{n}, \qquad X \in \{\nu, D\}.
$$

   This keeps Galilean invariance and brings in frequency dependence beyond the leading-order truncation.

2. **Flow equations in the transverse and longitudinal sectors.** I derived the flow of $f^\nu_\kappa$ (the $(1,1)$ equation) and of $f^D_\kappa$ (the $(0,2)$ equation), separately for $s \in \{T, L\}$. This includes all the trace coefficients, building blocks and vertex factors. The full equations are in Section 5 of the write-up.

3. **Numerical code.** I wrote a solver that integrates these flow equations on a momentum–frequency grid.

## Code

The solver is [`src/frg_solver.py`](src/frg_solver.py). It integrates the flow equations of Section 5 of the write-up in dimensionless variables, from $k = 1$ down to $k = 0.05$.

**Structure**

| Class / function | What it does |
| --- | --- |
| `FRGGrid` | Stores $f^\nu_{T,L}$ and $f^D_{T,L}$ on the $(p, \omega)$ grid; interpolates inside the grid and extrapolates outside with fitted power-law tails |
| `FlowParameters` | Regulator $R_\kappa$, forcing $N_\kappa$ and their scale derivatives |
| `VerticesAndCoefficients` | Propagators, threshold functions $A$ and $D$, and all trace coefficients of the $(1,1)$ and $(0,2)$ equations in both sectors |
| `WetterichSolver` | Loop integral over $(\mathbf{q}, \Omega)$ for every external point, split into tiles across MPI ranks |
| `DimensionlessFRGSolver` | RG-time stepping of the dimensionless functions $h^\nu$, $h^D$, with the state in node-level shared memory |
| `compute_observables_at_k` | Energy spectrum $E^{(3)}(p)$ and structure function $S_2(\ell)$ from $G^{uu}$ |
| `generate_all_plots` | Spectra, structure functions, RG evolution of the fields and grid-convergence errors |

**Running**

```bash
pip install -r requirements.txt
mpirun -n <ranks> python src/frg_solver.py
```

The grid sizes are set by the constants near the end of the file:

| Constant | Meaning | Current value |
| --- | --- | --- |
| `NK` | Number of RG scales $k$ | 32 |
| `NQ_INT`, `NOMEGA_INT` | Internal (loop) momentum and frequency points | 32, 32 |
| `EXPERIMENTS` | External grids $(N_p, N_\omega)$ to run | `[(40, 40)]` |
| `P_HAT_MAX`, `OMEGA_HAT_MAX` | Extent of the external grid | 50, 50 |

Results go to `external_grid_convergence/exp_XX_NpXX_NwXX/` (fields, sources, observables as `.npz` and `.csv`, run time and plots). Cross-grid comparisons go to `external_grid_convergence/comparison/`.

## Current status

The ansatz and the flow equations are complete, and the solver runs. The first runs ($N_p = 32$ momentum points, $N_\omega = 32$ frequency points, $N_k = 32$ RG scales) do not yet show the expected scaling.

| Second-order structure function | Compensated energy spectrum |
| :---: | :---: |
| ![S2](docs/figures/structure_function_S2.png) | ![E](docs/figures/energy_spectrum.png) |

- $S_2(\hat\ell)$ saturates to a plateau with no $\hat\ell^{2/3}$ range. The plateau height still changes strongly with the RG scale $\kappa$, so the flow has not reached a fixed point.
- The energy spectrum oscillates near the grid cut-off and shows no $\hat p^{-5/3}$ range.

Both point to under-resolution of the grid. **I am now running grid-convergence tests.**

## Next steps

- [ ] Grid convergence ($N_p, N_\omega$ = 32, 64, 128)
- [ ] Check that the flow reaches a fixed point as $\kappa \to 0$
- [ ] Extract $\zeta_2$ and the spectral exponent; compare with K41 and Canet *et al.* (2016)
- [ ] Extend to $S_n$ for $n = 4, 6$
- [ ] Compare with DNS data

## Key references

1. L. Canet, B. Delamotte and N. Wschebor, *Fully developed isotropic turbulence: Nonperturbative renormalization group formalism and fixed-point solution*, Phys. Rev. E **93**, 063101 (2016). [arXiv:1411.7780](https://arxiv.org/abs/1411.7780)
2. L. Canet, *Functional renormalisation group for turbulence*, J. Fluid Mech. **950**, P1 (2022). [arXiv:2205.01427](https://arxiv.org/abs/2205.01427)
3. L. Canet, V. Rossetto, N. Wschebor and G. Balarac, *Spatiotemporal velocity-velocity correlation function in fully developed turbulence*, Phys. Rev. E **95**, 023107 (2017). [arXiv:1607.03098](https://arxiv.org/abs/1607.03098)
4. C. Pagani and L. Canet, *Spatio-temporal correlation functions in scalar turbulence from functional renormalization group*, Phys. Fluids **33**, 065109 (2021). [arXiv:2103.07326](https://arxiv.org/abs/2103.07326)
5. B. Delamotte, *An introduction to the nonperturbative renormalization group*, Lect. Notes Phys. **852**, 49 (2012). [arXiv:cond-mat/0702365](https://arxiv.org/abs/cond-mat/0702365)
6. M. Tarpin, L. Canet and N. Wschebor, *Breaking of scale invariance in the time dependence of correlation functions in isotropic and homogeneous turbulence*, Phys. Fluids **30**, 055102 (2018). [arXiv:1707.06809](https://arxiv.org/abs/1707.06809)

The full bibliography is in the write-up.

---

*This is ongoing work. Comments and questions are welcome — please open an issue.*
