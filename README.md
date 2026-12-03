# Conditional Ulam Stability of a Generalized Logistic Growth Model

Numerical computations and figures for the paper

> M. Khuddush, J. Z. Lobo, S. Tikare,
> *Conditional Ulam Stability of a Generalized Logistic Growth Model*.

**Authors**

- Mahammad Khuddush, Department of Mathematics, Vignan's Institute of Information Technology (Autonomous), Visakhapatnam, India; School of Sciences, Woxsen University, Hyderabad, India (khuddush89@gmail.com)
- Jervin Zen Lobo, Department of Mathematics, St. Xavier's College, Mapusa, Goa, India
- Sanket Tikare, Department of Mathematics, Ramniranjan Jhunjhunwala College, Mumbai, India

## Model

The paper studies the generalized logistic equation

```text
N'(τ) = α N^β (1 - (N/κ)^γ)^δ,    α, γ, κ > 0,  β ∈ (0,1],  δ ∈ {1,2,3,...}.
```

With `t = ακ^(β-1) τ` and `R = N/κ` it becomes

```text
R'(t) = f(R(t)),    f(x) = x^β (1 - x^γ)^δ.
```

The scripts evaluate the closed-form constants of the paper, compute the perturbed
equilibria and the solutions of the comparison equations

```text
L' = f(L) - ξ,    B' = f(B) + q(t) with |q| ≤ ξ,    H' = f(H) + ξ,
```

and produce the figures and tables of the numerical examples. The computations
complement the proofs in the paper; they are not used in them.

## Requirements

Python 3.10 or newer with NumPy, SciPy, Matplotlib, Pillow and SymPy:

```bash
python -m pip install -r requirements.txt
```

## Usage

```bash
python verify.py            # full run (about 1 to 2 minutes)
python verify.py --fast     # coarser grids and shorter time intervals
```

The full run prints a report of every check (the output of one run is in
`results/run_log.txt`), writes the computed quantities to
`results/verification_results.json`, writes the two LaTeX tables to `results/`,
and writes all figures to `figures/` as PDF and 600 dpi PNG files. The program
exits with status 0 when all checks pass.

The additional scripts are run in the same way, for example
`python ao_constants_check.py` or `cd checks && python lemma2.py`.

## Contents

| File | Content |
|---|---|
| `verify.py` | Main program; blocks V1 to V10 below |
| `ao_constants_check.py` | Remark 2: for δ = 1, comparison of the lower bound (1-ρ)/F_max with the HUS constant of Anderson and Onitsuka |
| `checks/lemma2.py` | Symbolic identities of Lemma 2 and a sign test on random parameters |
| `checks/remark4_check.py` | Remark 4: two-sided bound below capacity for odd δ |
| `checks/check_literature_constants.py` | Constants quoted for the von Bertalanffy, Gompertz and classical logistic cases, the tissue-type example and the Example 3 tail |
| `figures/*.png` | Figures 1 to 6 of the paper |
| `results/run_log.txt` | Output of a full run of `verify.py` |
| `results/verification_results.json` | Computed quantities of the full run |

## What `verify.py` computes

| Block | Paper | Output |
|---|---|---|
| V1 | Lemmas 1, 2: ρ, F_max, f', f'' and the inflection point x* | |
| V2 | Lemma 3: power inequalities | |
| V3 | Lemmas 4, 5: bounds for 1 - R_ξ and H_ξ - 1 | |
| V4 | Theorem 1: lower bound sup(R - L) = 1 - R_ξ | |
| V5 | Theorem 3 and Corollary 2: trapping band, fixed class D = {1} for odd δ | Example 2 |
| V5b | Theorem 2: blow-up for even δ and q = +ξ | Example 3 |
| V6 | Theorem 4: monotone gap R - L | Example 6 |
| V7 | Theorem 5: finite-horizon estimate | Example 5, Table 4 |
| V8 | Proposition 2: finite-time blow-up for even δ | |
| V9 | Exponent 1/δ from log-log slopes | Example 1, Table 3 |
| V10 | Figures | Figures 1 to 6 |

Figures produced by V10: `drift` (Figure 1), `equilibria` (Figure 2), `order`
(Figure 3), `trapping` (Figure 4), `trajectories` (Figure 5) and `envelope`
(Figure 6). Example 4 uses the fixed-class computations of V5, and Example 7
the constants checked in V3.

## Numerical methods

Initial value problems are solved by the explicit Runge–Kutta method of order 8
(`DOP853` in SciPy) with relative tolerance 1e-12 and absolute tolerance 1e-14.
Roots are computed by Brent's method and improper integrals by adaptive
Gauss–Kronrod quadrature. All settings are defined in `verify.py`.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{KhuddushLoboTikare,
  author  = {Khuddush, Mahammad and Lobo, Jervin Zen and Tikare, Sanket},
  title   = {Conditional {U}lam Stability of a Generalized Logistic Growth Model},
  journal = {},
  year    = {},
  note    = {to appear}
}
```
