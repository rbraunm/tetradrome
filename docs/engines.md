# Engines

The engines behind the homological invariants: Khovanov, Lee, Rasmussen *s*, and knot Floer.

How calculations run is in [scheduler.md](scheduler.md). The project's rules are in
`SPEC.md` section 2, and the conventions every engine follows are in [conventions.md](conventions.md).

## Scope

| Invariant | Engine | Back end | State |
|---|---|---|---|
| determinant, signature, signature function, Alexander, Conway, Arf | Seifert form (`invariants/seifert.py`, `signature_function.py`) | exact integer matrices (`algebra/integer_matrices.py`) | done |
| Jones polynomial | Kauffman bracket over the resolution cube | none | done |
| Khovanov homology over ℤ, ℚ and F2, reduced and unreduced; homological width | scanning (`khovanov/scan.py`) | cancels as it builds; Smith form over ℤ | done |
| Rasmussen *s* | scanning, deformed to x² = hx | the same | done |
| Khovanov homology over F2 and ℚ, *s*, by name | the cube of resolutions; its Lee deformation | shared reducer: F2 lane, exact ℚ lane | done; the reference for the scan |
| HFK-hat, three-genus, fibredness, τ | grid homology | shared F2 reducer | done to grid number 10 |
| HFK-hat, three-genus, fibredness | bordered algebras (`engines/bordered/`) | shared F2 reducer | done; equals KnotInfo on every knot through 12 crossings |
| the complex over F2[U, V]/(UV), τ, ν, ε, the L-space test | curved bordered matching algebras (`engines/bordered/`) | its own F2 linear algebra | done; τ and ε equal KnotInfo, τ, ν and ε equal Szabó's program, on every knot through 12 crossings |

Every invariant marked done is in `compute()` and runs as scheduler jobs.

## Layering

```text
FRONT ENDS (one per theory)
  Seifert form        Khovanov / Lee             knot Floer
  (own algebra)       (cube of resolutions)      (grid rectangles)
                             |                         |
                             v                         v
                   graded chain complex over F2 or Q
                             |
                             v
                SHARED BACK END (knows no theory)
          graded sparse linear algebra -> homology ranks
```

- **Front ends** build a graded chain complex from a diagram. They are different mathematics
  and share only the cube skeleton. Khovanov has 2^c cube vertices for c crossings. Grid Floer
  has n! generators, the permutations on an n×n grid, and its differential counts empty
  rectangles (Manolescu–Ozsváth–Sarkar, arXiv:math/0607691;
  Manolescu–Ozsváth–Szabó–Thurston, arXiv:math/0610559).
- **The back end** (`algebra/`) takes a graded complex and returns homology dimensions from
  ranks. Every reduction tier lives here, so every front end gets it.
- **The scanning engine** (`engines/khovanov/scan.py`) is Bar-Natan's (arXiv:math/0606318). It reads
  a Morse presentation from the bottom up. The part below the sweep line is a complex whose objects
  are crossingless matchings of the strands the line cuts and whose maps are dotted cobordisms
  (`cobordisms.py`). After each piece every invertible map is cancelled. Each step is a chain
  homotopy equivalence, so the result is exact, and the complex stays small while the line is
  narrow. Khovanov's theory sets x² = 0. With x² = hx over a field the finished complex is free over
  F[h] plus torsion, and the one free generator of the reduced theory sits in q-degree *s*. Cutting
  the knot open at the last maximum and setting the dot there to zero gives the reduced theory.
- **The Seifert-form engine** is outside this. The Seifert circles cut the
  sphere into regions. The bands and discs of one region make a flat surface, with the loops around
  its faces as a basis; Seifert's surface is their Murasugi sum, so every entry of its matrix is read
  off crossings and chords. `engine="braid"` goes another way: Vogel's algorithm
  (`diagrams/braiding.py`) and Collins's formula for a braid. A singular matrix is cut down to a
  nonsingular S-equivalent one, which every invariant is read from. The signature function is exact: its breaks are roots of the Alexander polynomial,
  isolated by Sturm sequences, and its value at a repeated root comes from the signs of the
  form's characteristic polynomial there.
- **Morse presentations** (`diagrams/morse.py`). The scanning and bordered engines cost about
  growth^width summed over the levels of the presentation they read, so `diagrams/sweeping.py`
  searches the orders in which a line can sweep up the crossings, from every starting crossing, for
  a narrow one. The order changes the cost and never the answer.
- **The skein engine** (`engines/skein.py`) scans the same presentation for the HOMFLY and Kauffman
  polynomials and the bracket. What lies below a line is a combination of stacks of arcs, each arc
  wholly above the next. The order of the arcs' least endpoints fixes the stack, so a line of 2k
  points needs (2k − 1)!! of them for Kauffman's polynomial, k! for HOMFLY and the Catalan number
  for the bracket. A polynomial is one integer with a field for each pair of exponents, wide
  enough for a bound found by a first pass that adds absolute values.
- **The bordered engine** (`engines/bordered/`) is Ozsváth and Szabó's bordered-algebra
  algorithm for HFK-hat (arXiv:1603.06559), the family Szabó's calculator implements. It does
  not pay n!. It is a class (A) route ("Speedups" below): a separate fast path that must agree with the
  grid reference. It reads a Morse presentation (`diagrams/morse.py`) from the top down. The
  global maximum is a type D structure over the algebra B(m, k, S); each slab below it is a DA
  bimodule, box-tensored on and cancelled to a smaller homotopy-equivalent structure. The global
  minimum is the terminal module, whose pairing is the complex reduced for HFK-hat. How the
  paper's misprints and gaps were read: [bordered-algebras.md](bordered-algebras.md). Over the curved
  matching algebras of arXiv:1707.00597 (in the curved form of its section 13 and
  arXiv:1912.01657) the same walk gives the knot Floer complex over F2[U, V]/(UV), and from it τ,
  ν and ε (`knot_complex.py`); how that paper was read:
  [bordered-matching-algebras.md](bordered-matching-algebras.md). The UV = 0 complex is not the
  full complex: Υ cannot be read from it.

```text
src/tetradrome/
  fourmanifolds/
    forms.py              integral symmetric forms: signature, embeddings, isometry, discriminant form
    branched_double_covers.py  Goeritz forms and the double cover's d-invariants
    traces.py             the trace X_n(K), its intersection form, its trace invariants
    kirby.py              framed links, the linking matrix as intersection form, Kirby moves
    surgery.py            d-invariants of large surgeries on an L-space knot
  diagrams/
    reduction.py          kinks and nugatory crossings removed; canonical labelling
    sweeping.py, morse.py a narrow Morse presentation
    braid_closure.py      a braid's closure as a PD code
    braiding.py           a braid whose closure is a given knot (Vogel)
    oriented.py           crossing signs, faces, Seifert circles; from_pd (knots), from_link (links)
    codes.py              Gauss and Dowker-Thistlethwaite codes
    links.py              components, orientations and linking numbers of a link diagram
    link_reduction.py     canonical labelling and reduction of a many-component diagram
    predicates.py         adequacy, Turaev genus bound, positivity of a diagram
    constructions.py      mirrors, connected sums, cables, Whitehead doubles
  invariants/
    seifert.py            Seifert-form engine: determinant, signature, Alexander, Conway, Arf
    multivariable_alexander.py  the multivariable Alexander polynomial of a link (Wirtinger/Fox)
    phi.py                the DHST phi_j concordance homomorphisms (L-space and thin knots)
    link_form.py          classical invariants of a link from a braid closure's Seifert matrix
    signature_function.py the Levine-Tristram signature function
    branched_covers.py    homology of the cyclic branched covers
    jones.py              Kauffman bracket -> Jones
    skein_polynomials.py  HOMFLY, Kauffman, Q
    calculations.py       what computes each invariant, and its jobs
    compute.py            compute, compute_all, compute_many, list_supported; validation, provenance
    export.py             a result as JSON-serializable data for archiving
    reports.py            results tables, the obstruction and 4-genus reports, knot_report
  engines/
    cube.py               resolution cube: states, smoothings, circles
    skein.py              skein polynomials by scanning
    khovanov/             scan.py, cobordisms.py (the scanning engine); gradings, differential (F2
                          and signed Q), homology, lee.py, rasmussen.py (the cube); odd.py (the
                          odd theory, over the cube)
    floer/                grid.py, gradings.py, differential.py, generation.py, homology.py
                          tmodified.py (the t-modified grid complex and Upsilon)
                          (HFK-hat, genus), tau.py, scheduling.py (job graphs), roster.py,
                          the compiled block kernels (*_jit.py) and prewarm.py;
                          grid_construction.py, grid_moves.py, grid_store.py
    bordered/             algebra.py B(m, k, S); type_d.py; local_crossing.py, crossing.py,
                          maximum.py, minimum.py, rotation.py (the bimodules); tensor.py (box
                          product); cancellation.py; terminal.py; curved_minimum.py,
                          knot_complex.py (tau, nu, epsilon); knot.py (the walk)
  algebra/
    complex.py            F2 graded complex (CSC columns)
    reduce_reference.py   set-based F2 reducer: rank, kernel, homology -- the reference
    rational_complex.py   Q graded complex
    rational_reduce.py    exact Q reducer (Fraction)
    reduce_gaussian.py    Gaussian cancellation over F2 and Q
    reduce_f2_packed.py   bit-packed F2 reducers
    reduce_f2_jit.py      Numba packed reducer
    integer_matrices.py   Hermite and Smith forms, determinant, signature
    integral_complex.py   homology over the integers, with torsion
    laurent.py            multivariate Laurent polynomials, determinant, exact division
    polynomial_smith.py   invariant factors of a matrix over Q[t]
    real_roots.py         real roots of rational polynomials, isolated
    polynomial_smith.py   invariant factors of a matrix over Q[t]
    memory.py             size and cost prediction
    gpu.py                GPU detection and VRAM budget
    tiers.py              reducer registry
  scheduler/              job graph, placement, executor
```

Lee and *s* live under `engines/khovanov/` because they reuse the signed cube and its
generators and change only the Frobenius maps.

The scheduled Floer path grades states and builds differentials with block kernels
(`gradings_jit.py`, `differential_jit.py`). They need numpy, are compiled by Numba when it is
installed, and are tested against the pure-Python definitions in `gradings.py` and
`differential.py`. Without numpy the scheduled path raises; the serial references named
under "Faithfulness" need neither library.

## Reduction tiers

Every tier returns the identical answer as the reference. A tier that is asked for and is not
available raises.

| Tier (`algebra/tiers.py`) | What it is | Needs |
|---|---|---|
| `reference` | set-based column reduction | nothing |
| `bitint` | each column a Python int used as a bit-vector; the default | nothing |
| `jit` | packed uint64 reducer, compiled by Numba | numpy, numba |
| `packed-cpu` | uint64 word arrays | numpy |
| `packed-gpu` | dense vectorized kernel on a CUDA device | cupy, a GPU |

`reduce_f2_sparse.py` is the reference's reduction on sorted index arrays, compiled by Numba:
a rank and the filtered kernel search τ needs, for the two maps of τ's complex, which span every
generator of their Maslov degrees and are too sparse and too wide for the packed tiers. τ's jobs
use it where Numba is installed and the reference otherwise.

- **F2.** `GradedComplex` stores columns in CSC form; the reducers pack them to bits.
  `packed-cpu` and `packed-gpu` run the same code with a different array module.
- **ℚ.** `compute()` uses exact `Fraction` reduction (`rational_reduce.py`).
- **GPU.** `gpu.py` detects the device and derives the VRAM budget from the card. The
  threshold below which the CPU wins is an explicit knob, never a hidden default
  (`memory.route_backend`, used by `scripts/bench_reducers.py`). The dense kernel is correct
  and slower than `bitint` at every size measured.
- **Choosing a tier in a run.** A reduction job declares a CPU path for the named tier, and
  under `backend="auto"` a GPU path as well when a CUDA reducer is present. The scheduler
  chooses between them ([scheduler.md](scheduler.md)).
- **Parallelism.** A graded complex splits into independent pieces by grading, and a grading's
  homology needs only the rank of each boundary map, each computable alone. The scheduler runs
  each rank as its own job.

## Faithfulness

No lossy shortcut, heuristic or probabilistic rank in the core.

| Allowed: exact reductions | Banned: heuristics |
|---|---|
| Delooping and local Gaussian elimination. They are chain homotopy equivalences: same homology, gradings and derived invariants, with no assumption about the knot. | Truncating gradings; assuming thinness or alternation; probabilistic rank; "mod 2 and assume no torsion"; early-termination guesses. |

How it is enforced:

1. The raw, unreduced path is always runnable and is the reference.
2. An exact reduction is optional and verified `raw == reduced`.
3. Every reduction tier equals the reference.
4. Every scheduled form equals its serial pure-Python oracle: `grid_complexes`,
   `grading_histogram_reference`, `tau_reference`.
5. `d² = 0` is checked on every native complex.

## Memory gate

A calculation that will not fit is refused with the number before it starts.

- **Exact, from the diagram, with nothing built.** Khovanov: `unreduced_size(pd)` sums
  2^(circles) over the 2^c states. Floer: the grading histogram counts generators per
  (Alexander, Maslov) over the n! states in slices, with no differential; its dimensions are
  the reducer's matrix sizes.
- **Cost model** (`algebra/memory.py`). A boundary block of `cols` columns
  into `rows` rows costs `(cols + min(cols, rows)) * ceil(rows / 64) * 8` bytes: the packed
  matrix plus its pivots. A grading's peak is the largest block over its degrees.
- **The gate.** Every job declares the RAM and VRAM each of its paths needs. The scheduler
  admits a job only when that memory is free, and before the run starts it reports any job
  that no path on this machine can serve; `run_to_result` then raises. `mem_cap_bytes` and
  `vram_cap_bytes` lower the ceilings below the detected hardware.
- **No shrinking the mathematics to fit.** An exact reduction may be used to make a
  calculation fit only as the caller's explicit choice.

## Performance

Times are data, never a gate.

| Measured | Result |
|---|---|
| CPU reducers | `bitint` is the fastest in every regime tested; small dense blocks favour the CPU tiers |
| Dense GPU kernel | correct; about 14 times slower than `bitint` at 2048 × 2048, because it syncs with the host once per column |
| Grid Floer, grid number 10 (3.6 million states), 32-CPU two-socket container | HFK-hat 15 s, τ 24 s ([scheduler.md](scheduler.md)) |
| Grid Floer, grid number 11 (39.9 million states) | does not fit: over 200 GiB |
| Bordered engine, one core | 12a_40: HFK-hat 2.9 s, the UV = 0 complex 2.3 s |
| Scanning engine, one core | 12- and 13-crossing knots: 0.2 s median, under 10 MiB |

Szabó's calculator runs the bordered-algebra algorithm, so its times are not a
constant-factor target for the grid engine. `BENCHMARKS.md` records both.

**Speedups.** Making a reference faster by exact means is in scope: its speed sets how large
a case can be reached and how much cross-checking can be afforded. The gain is a constant
factor. A reference that builds its whole complex before reducing it still grows as n! (grid
Floer) or 2^c (Khovanov); an algorithm that never builds the whole complex can escape that
(arXiv:2601.02119, closed 3-braids in polynomial time). Every proposed speedup is classed
before it is built:

| Class | What it is | Rule |
|---|---|---|
| (B) | an answer-preserving transform of the same complex: delooping, local elimination, clearing, implicit reduction, incremental generation, iterative sparse rank, discrete-Morse cancellation | allowed in the core, in generation as well as reduction; optional, and verified equal to the reference |
| (A) | a different algorithm, such as bordered or tangle Floer | a separate fast path that must agree with the brute reference; never the reference itself |
| (C) | a smaller input: diagram simplification | allowed; the reference must still run on the input as given |

## Grids from crossing diagrams

`compute()` builds every Floer calculation's grid from the knot's PD code, or from its braid's
closure (`diagrams/braid_closure.py`). KnotInfo's `grid_notation` is not an input.

1. **Reduce** (`diagrams/reduction.py`). Kinks are removed by a first Reidemeister move.
   A nugatory crossing is removed by turning one side over: its plane picture is mirrored and
   its crossings swapped. The result is relabelled canonically, so two labellings of one
   diagram reduce to the same code. A reduced diagram, as a plane graph, has no loops and no cut
   vertices. A link is refused.
2. **Build** (`grid_construction.py`). Bae and Park's construction (arc index ≤ c + 2), in No,
   Oh and Yoo's form (arXiv:1806.09719). The crossings are ordered so that every cut leaves both
   sides connected (a bisected vertex leveling, `diagrams/leveling.py`). The
   sweep draws the diagram with horizontal and
   vertical segments, c + 2 horizontal ones, each crossing at most one vertical one. Vertical
   segments become points on a binding axis and horizontal ones become pages, in front when they
   pass over. That gives a grid of size c + 2, which is the smallest grid when the reduced
   diagram is alternating (Bae–Park with Morton–Beltrami).
3. **Shrink** (`grid_moves.py`). Commutations and destabilizations, read on the torus. A row
   whose two markers sit in neighbouring columns crosses nothing. Every vertical segment passes
   over every horizontal one, so that row and its two columns straighten into one column. Every
   move keeps the knot, so the search changes the grid's size, never an answer.
4. **Search** (`grid_store.py`). An alternating reduced diagram's grid is used as built.
   Otherwise a grid is built from every starting arc in both directions. Each is shrunk by
   destabilizations reached through up to 6 commutations at a time, and the smallest is kept.
5. **Keep.** One JSON file per reduced diagram, under the benchmark figures' cache directory, in
   `grids/`, stamped with a digest of the code in steps 1 to 4. A different stamp means the grid
   is built again. The result's `Provenance.presentation` records the grid, the reduced diagram, "built"
   or "stored", when, the stamp and the file.

| Measured on the 32-CPU container | Result |
|---|---|
| Build, every KnotInfo knot through 13 crossings (12,965) | no failure; size c + 2 every time; about 7 ms each; the 6,729 alternating knots at KnotInfo's grid size |
| Search, the 1,126 non-alternating knots through 12 crossings | 1,125 at KnotInfo's grid size, 12n_242 one row over; median 0.3 s, slowest 1.7 s |
| Search, 60 sampled non-alternating 13-crossing knots | all at KnotInfo's arc index; median 0.75 s, slowest 2.4 s |
| One start searched exhaustively instead, the same 60 | 58 at the arc index; median 0.06 s, slowest 104 s |

Grids are checked by invariants already validated: HFK-hat equal to KnotInfo's, chirality
included, from PD codes and braid words. The graded Euler characteristic must equal
(1 − t)^(n−1) Δ(t), and each horizontal segment must cross exactly the column it names.
