# Meurice TRG roadmap and this SU(2) Wilson pilot

Yannick Meurice, “Roadmap for proving the Yang–Mills gap with the Tensor Renormalization Group,” arXiv:2612.06189, https://arxiv.org/abs/2612.06189 (3 Dec 2026).

The abstract states the roadmap as one unnumbered sequence; the rows quote it in that order. The body attaches OS0 and OS1 to analyticity and regularity, OS2 to the continuum limit, and OS3 and OS4 to positive eigenvalues with a unique largest one, and defines `m_gap = -ln(λ₁/λ₀)` (Eq. 7). The pilot measures the plaquette, flowed clover `q`, block `Var_ν`, dip/BIC/Binder, `C(r)`, and `τ_int(Q)` by Monte Carlo (`fingerprint/`, `results/README_pilot.md`).

| Step (abstract wording) | Pilot | Justification |
|---|---|---|
| convergence of sums over representations | not touched | `heatbath.Updater` samples links. `selftest.py` checks only `⟨w₀⟩ = I₂/I₁`. |
| regularity and analyticity in couplings and sources | not touched | Real β only (`cli.py`). `lattice.mean_plaquette` is one real expectation. |
| existence of a transfer matrix acting on a Hilbert space | not touched | `run.py` stores periodic link fields. No transfer matrix or eigenvalues. |
| limits where the gap is obvious | not touched | Reported run is β = 2.3 (`results/README_pilot.md`). The β = 0 Weyl check in `selftest.py` has no mass-gap content. |
| the gap is maintained at arbitrarily small coupling and infinite volume | partially | `diagnostics.analyse_twopoint` fits `A exp(-m r)` to flowed `C(r)`. `blocks.cross_volume_fit` uses 6⁴–12⁴ only. That `m` is not Eq. (7). |
| a continuum limit can be reached | not touched | `flow.gradient_flow` records `t²E(t)`. `README.md`: no σ, and no `a → 0`. |
| numerical experiments with truncated forms of the transfer matrix to guide more rigorous work regarding the low energy eigenstates | not touched | No `ℓ_max` or SVD. `analysis.py` reports plaquette, Q, blocks, Binder, dip, BIC, `τ_int(Q)`. |
| the zeros of the partition function do not pinch the real axis when the volume becomes infinite | not touched | β stays real. `Z` is not evaluated (no Fisher zeros). |
| numerical tests for the 2D O(3) model using the TRG to follow the gap from low β into the crossover region and possibly larger β; Fisher zeros with spacing `ln(2)/2π` in the real part when L is doubled, imaginary part toward a nonzero constant | not touched | 4D SU(2) Wilson Monte Carlo, not a 2D O(3) TRG. |

**Scope.** This is a reading only, a numerical-side orientation, and makes no claim of progress toward a proof or of a gap.
