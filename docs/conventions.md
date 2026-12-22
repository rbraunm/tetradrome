# Conventions

The fixed vocabulary and rules a result follows, so that no tool-specific spelling or
assumption reaches a user-facing result.

## Knot identity

A knot's canonical id is KnotInfo's spelling of its name: `3_1`, `10_124`, `11n_34`.
`knots.from_name` also accepts the Hoste-Thistlethwaite forms `K11n34` and `11n34` and
normalizes them. A diagram given by PD code or braid word with no name has no identity.

## Canonical invariant names

Defined in `SPEC.md` section 7, beside each tool's spelling; `tests/test_canonical_names.py`
keeps the table and `invariants.compute()` in step.

## Diagram notation

KnotInfo's notations map name-for-name: PD code (list of 4-tuples) <-> `pd_notation`;
DT code <-> `dt_notation`; Gauss code <-> `gauss_notation`; braid word <->
`braid_notation`; grid diagram <-> `grid_notation`. Implemented inputs: name, PD code,
braid word. In a braid word `+j` means strand j crosses over strand j+1.

## Coefficient field, gradings, chirality

- F2 is the unmarked coefficient field; every other ring is named
  (`SPEC.md` section 7).
- A PD code lists the arcs at a crossing counterclockwise from the incoming understrand, as
  KnotInfo and KnotTheory do. Every engine computes the knot that code draws, so for KnotInfo's
  3_1, the right-handed trefoil, s = 2, τ = 1, the signature is −2 and V = t + t³ − t⁴.
  `tests/test_chirality.py` holds the engines to one another.
- The native gradings are under "Engine conventions" below.
- Each validator's convention against the native value (direct, mirrored, negated) is
  fixed in its adapter under `src/tetradrome/backends/` and verified by test, not
  assumed. Two conventions are never reconciled silently: a mismatch raises.

## Parsing oracle data

Oracle values are strings and may be blank or carry a sentinel (KnotInfo `""` or
`"does not exist"`). These are read as missing, never as a default. A blank read as
`0` is a wrong answer, not a missing one.

- `link_list()` mixes one descriptor row in with the knots (its `category` is the literal
  `"Category"`), and every column has an `_anon` twin with chirality removed. Neither is read.
- On every KnotInfo row s = 2τ, and its ν column is not used: it lists ν = τ on the 467
  alternating knots through 12 crossings with ε = −1, where ν = τ + 1
  ([bordered-matching-algebras.md](bordered-matching-algebras.md)).

## Oracle conventions

Each oracle is fed the knot's own PD (kht++: KnotInfo's braid word). A PD copied from another
source can be the mirror and inverts every sign. Checked on chiral knots; the adapters apply
these.

| Oracle | Against the native value |
|---|---|
| `knot_floer_homology` | equal |
| KnotInfo | equal |
| Regina | equal; its Jones exponents are doubled, and its HOMFLY α is v⁻¹ |
| SageMath 9.5 | the mirror's: signature negated, Jones in t⁻¹, HOMFLY in v⁻¹, Khovanov at (−i, −j). It reads a PD clockwise. From 10.1 it reads counterclockwise, so after an upgrade run `scripts/verify_sage_conventions.py` |
| KnotJob, knotkit, JavaKh, KhoHo | equal |
| Khoca | homological grading negated, (i, j) → (−i, j): it computes homology, not cohomology, so integral torsion also moves up one degree |
| kht++ | a positive braid generator is `y`, a negative one `x`; its reduced F2 theory tensored with (q + q⁻¹) equals the native unreduced one. A `C_n` summand printed at (h, q) also has a generator at (h + 1, q + 2n) |

"Reduced" has four senses here: the basepoint-reduced Khovanov theory; a Gaussian-cancelled
complex (`raw == reduced`); the simplified knot Floer complex; and a diagram with no kinks and
no nugatory crossings.

## Engine conventions

| Convention | Value | How it is pinned |
|---|---|---|
| Jones variable | `jones.py` uses KnotInfo's *t*; relative to the Khovanov *q*, t = q² | reproduces KnotInfo's Jones polynomial, chirality included |
| HOMFLY | v⁻¹P(L₊) − vP(L₋) = zP(L₀), P = 1 on the unknot | KnotInfo; v = 1 gives Conway's polynomial, and v = t, z = t^½ − t^−½ gives Jones |
| Kauffman polynomial | a^(−writhe) times the regular isotopy invariant with L₊ + L₋ = z(L₀ + L∞) and a for a positive curl; Q(x) is its value at a = 1, z = x | KnotInfo; a = −t^(−¾), z = t^¼ + t^(−¼) gives Jones |
| Khovanov gradings | i = \|s\| − n₋, j = (#₊ − #₋) + \|s\| + n₊ − 2n₋, where \|s\| counts 1-smoothings | graded Euler characteristic of the cube = (q + q⁻¹) · V(q²) |
| Crossing sign and smoothings | positive when the overstrand turns counterclockwise onto the understrand; the 0-smoothing of (a, b, c, d) joins a to b and c to d | a positive braid's closure has positive crossings and s = 2g; F2 and ℚ tables against KnotInfo |
| Khovanov over F2 from KnotInfo | derived from the stored integral vector by universal coefficients | |
| Lee complex | one complex graded by i and filtered by q; Lee homology has dimension 2^(components), so 2 for a knot | checked on every calculation |
| Rasmussen *s* | over ℚ. From the scan, the q-degree of the free generator of reduced Bar-Natan homology; from the cube, s_min + 1, with s_max = s_min + 2 checked | equals KnotInfo's; s = 2τ = −signature on alternating knots; s(mirror) = −s; over F2 it is another invariant, and 14n19265 tells them apart. It is not 2τ in general: the 2-twisted positive Whitehead double of the trefoil has s = 2 and τ = 0 (Hedden-Ording) |
| Odd Khovanov | the reduced theory; the unreduced one is two copies, at q ± 1. Mod 2 it is the reduced theory over F2 | KnotInfo's column, torsion included |
| Reduced Khovanov | the unknot's is one class in (0, 0) | KnotInfo; over F2 the unreduced theory is two copies of it, at q ± 1 |
| Grid markers | KnotInfo's `grid_notation` does not label O and X. They are recovered by tracing the knot through the markers and 2-colouring the cycle, then the rows are reversed to reach KnotInfo's chirality. The engine's tests and roster read these grids; `compute()` builds its own ([engines.md](engines.md)) | HFK-hat and τ equal KnotInfo's values with no mirror and no sign change |
| Built grids | rows are the open book's pages in their order around the binding axis: the segments behind it from lowest to highest, then those in front from highest to lowest; columns are the vertical segments left to right; in each row the marker the trace enters at is O | HFK-hat and τ equal KnotInfo's values, from PD codes and from braid words |
| Gauss code | +k where the knot passes over crossing k, −k where under. The code fits a knot and its mirror image alike, so `from_gauss` needs the crossing signs or the first crossing's | round trips on KnotInfo's diagrams |
| Dowker-Thistlethwaite code | an entry is negative where the odd label is on the under pass; `from_dt` needs the first crossing's sign | KnotInfo's codes give the knot or its mirror image, by the Jones polynomial |
| Bounds | `bounds.py` returns what each inequality gives, with its theorem, and KnotInfo's value beside them, never as one of them | tb bounds: 1 on the right-handed trefoil and −6 on the left-handed one |
| Unknotting number | u >= ceil(|sigma|/2) and u >= ceil(|s|/2), since a crossing change moves the signature and the Rasmussen s by at most 2 | <= KnotInfo; sharp on torus knots (T(3,4) gives 3, T(3,5) gives 4) |
| Cables and doubles | twists are counted from the 0-framing; a positive full twist links parallel strands positively | the cable's Alexander polynomial (Seifert); τ of the positive doubles of the trefoil (Hedden) |
| Braid closure | the braid runs upward; `+j` crosses the strand at position j over the one at j + 1 | the closure's Jones polynomial equals KnotInfo's for every knot through 9 crossings |
| phi_j (DHST) | arXiv:1902.03333: on an L-space knot phi_j = #{c_i = j} from the Alexander exponents b (c_i = b_{2i-2}-b_{2i-1}); on a thin knot phi_1 = tau, else 0; a signed count of length-j horizontal arrows of the standard complex in general | T(3,4) gives phi_1=phi_2=1, T(2,2n+1) gives phi_1=n; thin knots give tau |
| Upsilon | the t-modified grid complex (Foldvari, arXiv:1903.05893): gr_t(U^a x) = M(x) - t A(x) - a, the differential counts empty rectangles with weight U^(t|X in r|+(2-t)|O in r|), Upsilon(t) is the largest t-grading of a non-torsion class, computed from the free part of the graded F2[U] homology (U truncated, isolated by U^m). Grid cost is n!, so small grids only | matches the alternating formula (1-|t-1|)sigma/2 on the trefoil and figure eight, with Upsilon(0)=Upsilon(2)=0, Upsilon(t)=Upsilon(2-t), and slope -tau at 0 |
| Floer gradings | (Maslov, Alexander); A = (M_O − M_X − (n − 1)) / 2; back-end degree = −Maslov | graded Euler characteristic = (1 − t)^(n−1) · Δ_K(t) |
| HFK-hat from grid homology | grid homology = HFK-hat ⊗ V^(n−1), V = F2 in (0, 0) ⊕ F2 in (−1, −1) | the division is checked by rebuilding the product |
| Three-genus, fibredness | the top Alexander grading where HFK-hat is nonzero; fibred when its rank there is 1 | KnotInfo |
| L-space knot | some surgery on the knot **or its mirror** is an L-space: H(Â_s) has rank 1 at every Alexander level s. KnotInfo states it for positive surgeries and takes its values from Szabó's program, which ignores chirality | torus knots of both chiralities; KnotInfo |
| τ | the least Alexander level i at which H₀(F_i) → H₀(total) is nonzero, in the complex whose differential counts rectangles avoiding only O | dim H₀ = 1 is checked; the mirror negates τ |

The signature function is σ(ω) of (1 − ω)V + (1 − ω̄)Vᵀ, so σ(−1) is the signature.

| Nakanishi index | a lower bound: the invariant factors of t V - V^T over Q[t] that are not units of Q[t, 1/t]; at most the integral Nakanishi index, equal when the rational module already needs that many | <= KnotInfo on every tabulated knot through 8 crossings, equal on all of them; strictly below on some 9-crossing knots (9_35) |
| Multivariable Alexander | Wirtinger/Fox: positive crossing row in=t_o, out=-1, over=1-t_u (t_u the understrand's component); the minor with one generator column deleted is a unit times (t_k-1) Delta, divided out once (Torres); defined up to units, each component's orientation and the components' order | matches LinkInfo on all 4188 proper links up to variable permutation and inversion; a knot's equals its one-variable Alexander |
| Link Seifert form | from a braid closure (`seifert_matrix_from_braid`, Collins), not the knot nonsingular reduction: determinant, signature, nullity of V+V^T and the one-variable Alexander from the full form | match LinkInfo on all 4188 proper links, both Hopf orientations included |
| Link orientation | `OrientedDiagram.from_link` orients each component by `links`' walk and derives signs and the oriented smoothing with no knot-labelling assumption; the oriented smoothing joins each incoming strand to the adjacent outgoing one | reproduces the knot engine's signs, Seifert circles and faces on every knot |
| Link components and linking numbers | `diagrams/links.py`: components by strand continuity; linking numbers under the orientation each component is walked with, their magnitudes the unoriented invariant | component count and |lk| match LinkInfo on all 4188 proper links |
| Link labelling and reduction | `diagrams/link_reduction.py`: each component's arcs numbered consecutively, components in order, least over all starts, directions and orders; kinks and nugatory crossings removed. `reduced` dispatches here for more than one component | idempotent, and the reduced crossing number equals LinkInfo's minimal one on small links |
| Diagram certificates | `diagrams/predicates.py`: adequacy, positivity (one-sided certificates) and the Turaev genus bound. A diagram having the property settles the knot's; not having it leaves the knot open | match KnotInfo's `adequate`, `positive` and `turaev_genus` on its own minimal diagrams |
| Surgery d-invariants | large N-surgery: d(S^3_N(K), i) = d(L(N,1), i) - 2 V_{min(i, N-i)}; for an L-space knot V_i is the i-th torsion coefficient of the Alexander polynomial; d(L(N,1), i) = (2i-N)^2/(4N) - 1/4 | V_0 = 1 for T(2,3) and T(3,4), 2 for T(2,7) and T(3,5); the d-invariants are symmetric under i -> N-i |
| Kirby moves | a framed link's linking matrix is the 4-manifold's intersection form; a handle slide is the basis change E Q E^T, a blow-up an orthogonal +-1, a blow-down the Kirby correction Q - (1/framing) v v^T | handle slides preserve signature and determinant; blow-up then blow-down is the identity |
| Goeritz form | the reduced Laplacian of one checkerboard graph; positive definite for a reduced alternating diagram; minus it bounds the branched double cover | determinant and signature; the d-invariant at the spin structure is minus the signature over 4 |
| Branched-cover d-invariants | from the Goeritz form by the Ozsvath-Szabo plumbing formula; the mirror image negates them | the trefoil's lens space L(3,1): 1/2, -1/6, -1/6 |

## Claim strength

A reported claim states its strength: `computation` (a number was produced),
`obstruction` (a property is obstructed), or `theorem_reference` (it rests on a
cited theorem). None of these is `proof`.

**Obstruction is not classification.** A nonzero obstruction can prove a knot lacks a
property (e.g. not smoothly slice). A zero obstruction does not prove the property
holds. Reports never reduce this to a bare "the knot is slice."
