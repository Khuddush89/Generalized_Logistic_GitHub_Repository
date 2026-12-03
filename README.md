# Conditional Ulam stability of the generalized logistic growth model

This is the **peer-review reproducibility repository** for the numerical checks and figures associated with the manuscript *Conditional Ulam stability of the generalized logistic growth model: a parity dichotomy for integer δ*.

The manuscript source and compiled manuscript PDF are intentionally **not included** in this repository. Author-identifying metadata is also omitted from this review copy.

## Model

The generalized logistic family is

```text
N'(τ) = α N^β (1 - (N/κ)^γ)^δ,
β ∈ (0,1], γ > 0, δ ∈ {1,2,3,...}.
```

Under the scaling `t = ακ^(β-1) τ` and `R = N/κ`, the reduced equation is

```text
R'(t) = f(R(t)),
f(x) = x^β (1 - x^γ)^δ.
```

The verification suite checks the closed-form quantities, power bounds, equilibrium-displacement estimates, order barrier, trapping/one-sided estimates, even-δ obstruction, finite-horizon estimate, blow-up bounds, measured stability exponents, and the numerical figures used to illustrate the results.

## Repository contents

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── verify.py
├── ao_constants_check.py
├── checks/
│   ├── audit_claims_check.py
│   ├── lemma2.py
│   └── remark4_check.py
├── figures/
│   ├── drift.png
│   ├── envelope.png
│   ├── equilibria.png
│   ├── order.png
│   ├── trajectories.png
│   └── trapping.png
├── MANIFEST.sha256
└── results/
    ├── figure_regeneration_check.txt
    ├── run_log.txt
    └── verification_results.json
```

`verify.py` is the complete numerical validation script. `ao_constants_check.py` compares, for δ = 1, the lower bound (1-ρ)/F_max on any HUS constant with the explicit Anderson–Onitsuka constant on a finite parameter grid (a sampled consistency check). The scripts in `checks/` are independent checks made for the revision: `lemma2.py` (symbolic identities and random-parameter sign test for the inflection-point lemma), `remark4_check.py` (the two-sided bound below capacity for odd δ) and `audit_claims_check.py` (numerical checks of constants and identities quoted in the manuscript). Run each with `python <script>` from its folder. The six tracked PNG files are the repository copies of all generated figures. `verification_results.json` contains the computed quantities in machine-readable form. `run_log.txt` records the completed full verification run. `figure_regeneration_check.txt` records a separate post-cleanup regeneration of all six figures with the corrected plotting code and no Matplotlib warning. `MANIFEST.sha256` provides checksums for the distributed repository files.

The full-run log was produced by the numerically identical script immediately before the repository cleanup. The cleanup removed only one redundant `set_ylim` call in V10 that created a zero-height axis and emitted a Matplotlib warning; it did not alter any model equation, parameter, numerical check, pass/fail result, or JSON quantity. V10 was rerun after that one-line cleanup, and `results/figure_regeneration_check.txt` confirms warning-free figure generation.

A full run also generates vector PDF copies of the figures and two LaTeX table snippets locally. Those generated `.pdf` and `.tex` files are deliberately excluded from this peer-review GitHub package and are covered by `.gitignore`.

## Revision note (December 2026)

This revision updates `verify.py` for the resubmitted manuscript:
the inflection-point routine now handles β+δγ ≤ 1 (including the linear case A = 0) with a numerically stable root formula and two added test cases;
the Example 3 tail is additionally evaluated at the fixed Y = 10^8 used in the manuscript, because the last accepted ODE state near blow-up varies slightly between SciPy builds;
the figure labels use t* for the finite-horizon time.
`results/run_log.txt` and `results/verification_results.json` come from a full run of the revised script (345 checks, all passed).
The tracked PNG files are the revised figures that replace the initial upload; a full run of `verify.py` regenerates them locally.

## Data and code availability

The verification script `verify.py`, the full-run execution log `results/run_log.txt`, the machine-readable verification results `results/verification_results.json`, the post-correction figure-regeneration check `results/figure_regeneration_check.txt`, and all figures used in the manuscript are provided in this repository. **No external datasets were used or analysed.** All numerical results and figures were generated directly from the mathematical model using `verify.py`.

## Requirements

- Python 3.10 or newer
- NumPy
- SciPy
- Matplotlib

Install the Python dependencies with

```bash
python -m pip install -r requirements.txt
```

## Reproduce the verification

### Linux/macOS

```bash
python verify.py 2>&1 | tee results/run_log.txt
```

### Windows PowerShell

```powershell
python verify.py 2>&1 | Tee-Object -FilePath results/run_log.txt
```

The full run regenerates `results/verification_results.json` and all numerical figures. It exits with status code 0 when all implemented checks pass.

For a quicker diagnostic run with coarser grids and shorter horizons:

```bash
python verify.py --fast
```

The `--fast` mode is intended only as a convenience check. The distributed `results/verification_results.json` and `results/run_log.txt` correspond to the **full** run.

## What `verify.py` checks

The suite contains the following verification blocks:

- **V1:** closed forms for `f'`, `f''`, `ρ`, `F_max`, and the inflection point.
- **V2:** power inequalities used in the analytical estimates.
- **V3:** two-sided equilibrium-displacement bounds near the carrying level.
- **V4:** the order-barrier computation.
- **V5:** trapping and one-sided estimates, including the odd-δ fixed-class case.
- **V5b:** regression test for the even-δ obstruction, including the Example 3 tail bracket evaluated at the fixed, solver-independent truncation point Y = 10^8 (stored as `example3_fixed_Y_tail` in the JSON).
- **V6:** monotone-gap and sign checks.
- **V7:** the finite-horizon estimate and associated numerical table.
- **V8:** finite-time blow-up and its bounds for even δ.
- **V9:** measured log-log stability exponents versus the theoretical `1/δ` law.
- **V10:** regeneration of the six figures.

## Numerical methods

Initial-value problems are integrated with SciPy's `DOP853` method using tight tolerances. Root calculations use Brent's method, and improper integrals use adaptive quadrature. The exact numerical settings are defined directly in `verify.py` so that the run is self-contained.

## Scope and limitation

This code is a **numerical validation and regression suite, not a substitute for the mathematical proofs**. It checks identities on finite grids and evaluates representative trajectories and parameter sets. Statements quantified over every admissible residual, every initial condition in a class, or every exact comparator remain analytical statements established in the manuscript.

The reported runtime is hardware dependent. The full verification can be substantially slower than `--fast` mode on some machines.

## Peer-review packaging note

This repository intentionally contains no manuscript `.tex` source, no compiled manuscript PDF, and no LaTeX build files. Generated PDF figure copies and generated LaTeX table snippets are also not tracked in this review package. The repository is therefore limited to the code, machine-readable verification output, execution log, and PNG figures needed to inspect and reproduce the numerical work.
