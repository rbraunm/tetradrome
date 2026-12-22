# Validation

A result with no validation path is a bug.

## The questions every result must answer

1. What invariant was requested?
2. What code path produced it?
3. What version?
4. What conventions were assumed?
5. Was it checked against a known example?
6. Was it checked against an independent implementation or a published table?
7. If native, was `d^2 = 0` verified?
8. What does the result prove?
9. What does it not prove?

## Where the rules are

| Rule | Where |
|---|---|
| The three modes (`strict`, `soft`, `off`) and the errors they raise | `SPEC.md` section 6 |
| A computed oracle is required wherever one exists; KnotInfo alone validates only where none does | `SPEC.md` section 6 |
| Every validator's identity, version and verdict is recorded | `SPEC.md` section 5 |
| Which validators are wired, and which computed oracles exist but are not | `src/tetradrome/backends/registry.py` |
| What each oracle computes | `backend_matrix.md` |
| Provisioning the oracles | `scripts/install_oracles.sh` |
| Internal checks: `d^2 = 0`, `raw == reduced`, tier `==` reference, scheduled `==` serial | `engines.md`, Faithfulness |
| Claim strength: computation, obstruction, theorem reference | `conventions.md` |

## What is validated, and by what

| Claim | Evidence |
|---|---|
| Determinant, signature, Alexander, Conway, Arf | KnotInfo, including the knots with trivial Alexander polynomial; off-table torus knots; Regina, SageMath |
| Signature function | KnotInfo's breaks to ten places, values and nullities, repeated roots included; SageMath by sampling |
| Braiding a diagram | the closure has the diagram's Jones polynomial and writhe |
| Jones | KnotInfo through 11 crossings; Regina, SageMath |
| Khovanov over F2 | KnotInfo's ranks by universal coefficients on 8 knots; KnotJob, SageMath, Khoca |
| Khovanov over ℚ | KnotInfo's free ranks; the signed complex reduced mod 2 gives the F2 answer; KnotJob, SageMath, Khoca |
| Lee homology | dimension 2 for a knot (Lee's theorem), checked on every calculation |
| Rasmussen *s* | KnotInfo at s = 0, ±2, ±4, ±6; KnotJob, knotkit |
| HFK-hat and three-genus, bordered engine | KnotInfo on all 2,977 knots through 12 crossings; the grid engine |
| HFK-hat, three-genus and τ, grid engine | KnotInfo on the 185 roster knots of grid number at most 10; `knot_floer_homology` |
| The complex over F2[U, V]/(UV), and τ, ν, ε from it | `knot_floer_homology` on all 2,977 knots through 12 crossings; KnotInfo for τ and ε |
| Grids built from a diagram | HFK-hat and τ equal KnotInfo's; graded Euler characteristic (1 − t)^(n−1) Δ(t) |
| Chirality | s, τ, signature and Jones from different engines describe the same mirror image (`tests/test_chirality.py`) |
| d² = 0 | every native complex, at every grading |
| Exact reductions | the cancelled complex has the raw one's homology, over F2 and ℚ |
| Reduction tiers, scheduled calculations | equal to the pure-Python reference |

The roster is the KnotInfo knots with HFK, τ and three-genus all tabulated: 13 of grid number at
most 8, 41 at most 9, 185 at most 10. The default tests cover the first group and
`pytest --heavy` the rest.

## Limits of the evidence

- On every KnotInfo row s = 2 tau, so agreement on `rasmussen_s` over the tabulated
  knots does not tell s from 2 tau, or s over Q from s over F2. A check that does needs
  an off-table knot such as 14n19265 (s over Q is 0, s over F2 is -2; arXiv:2610.37595,
  Table 2).
- KnotInfo's values change between releases (374 `unknotting_number` entries between
  2026.6.1 and 2026.11.2), which is why each result records the KnotInfo version it was
  compared with.
