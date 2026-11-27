# AD-BOMA & SAT-MCMC

Code, synthetic benchmarks, anonymised modal estimates, and calibration materials accompanying:

**Jun Hu and Heung-fai Lam. Amplitude-Dependent Bayesian Operational Modal Analysis for tall buildings under typhoon excitation: Field evidence and identifiability limits. *Mechanical Systems and Signal Processing*, 263 (2027), 115163.**  
DOI: [10.1016/j.ymssp.2026.115163](https://doi.org/10.1016/j.ymssp.2026.115163)

> **Data confidentiality notice:** Raw accelerometer time series and building-identifying metadata from the Typhoon Mangkhut (2018) monitoring campaign are withheld under the field-data confidentiality agreement. Only anonymised processed modal estimates (`supplementary/comparison/results/`) and synthetic benchmark generators (`adboma/`) are released.

## Quickstart (Synthetic Benchmarks & Fisher Identifiability)

```bash
pip install -e .
python examples/quickstart_synthetic.py
python -m pytest -v
python scripts/audit_anonymity.py
```

The quickstart runs entirely on synthetic data in a few seconds and demonstrates:
1. Closed-form Fisher information geometry of the $\alpha\text{–}\gamma$ degeneracy ridge over a 2.18-decade amplitude span;
2. Trace-PSD multi-Lorentzian identification of closely-spaced modes with independent- vs. shared-$\gamma$ BIC selection;
3. Comparative damage detection (Methods A, B, B', and C), illustrating the baseline-only fitting principle.

## Repository Contents

| Path | Contents |
|---|---|
| `adboma/models.py` | Parametric amplitude laws (Eqs. 3–4) and Whittle spectral-matrix likelihood (`detach_nuisance=False` by default, fixing the Section 5.4 gradient defect) |
| `adboma/closely_spaced.py` | Synthetic 6-mode tall-building spectral generator (Table 4) and trace-PSD multi-Lorentzian fitting (Section 2.4 & 4.2) |
| `adboma/identifiability.py` | Closed-form Fisher information matrix for $(f_0, \alpha^f, \gamma^f)$, contraction criterion $\kappa_j \le 1/\sqrt{10}$, and empirical staleness linear bound (Theorem 2) |
| `adboma/damage.py` | Synthetic comparative damage-detection benchmark (Methods A / B / B' / C, Section 4.3) |
| `adboma/sat_mcmc.py` | RealNVP transport map and latent-space HMC kernel (Section 3.2) |
| `examples/quickstart_synthetic.py` | End-to-end synthetic demo covering identifiability, closely-spaced modes, and baseline-only damage detection |
| `tests/test_adboma.py` | Automated tests including finite-difference gradient verification, Fisher ridge check, and trace-PSD recovery |
| `scripts/audit_anonymity.py` | Automated confidentiality & hygiene check verifying zero raw data or site-identifying strings |
| `supplementary/` | Manuscript supplementary comparison package, anonymised processed field estimates (`v5`), damping/frequency calibration scripts, and Window 144 leave-one-out sensitivity JSONs |

## Scope of Scientific Results

- Operational field estimates in the article come from the two-step spectral-fitting and amplitude-law regression pipeline (`supplementary/comparison/`).
- In the synthetic comparison, baseline-only amplitude fitting (Methods B' and C) accounts for the damage-detection improvement over all-window post-hoc fitting (Method B).
- The plug-in SAT-MCMC chains did not converge on the field data and are used only as a computational/identifiability diagnostic; a separately converged 195-dimensional exact-joint field block assesses amplitude-only model adequacy.

## Citation

```bibtex
@article{hu2027adboma,
  author  = {Hu, Jun and Lam, Heung-fai},
  title   = {Amplitude-Dependent Bayesian Operational Modal Analysis for tall buildings under typhoon excitation: Field evidence and identifiability limits},
  journal = {Mechanical Systems and Signal Processing},
  volume  = {263},
  year    = {2027},
  pages   = {115163},
  doi     = {10.1016/j.ymssp.2026.115163}
}
```

Contact: Jun Hu, junhu22@whut.edu.cn. Code license: [MIT](LICENSE).
