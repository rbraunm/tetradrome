# Tetradrome Specification

Tetradrome is a Python workbench that computes the invariants of smooth 4-dimensional
topology natively, validates every result against independent tools, and records how each
result was produced.

How the engines work is in `docs/engines.md` and `docs/scheduler.md`.

## 1. Scope

```text
knot / link / braid input
  -> normalized diagram
  -> native invariant engine, run as scheduler jobs
  -> validation against computed oracles and KnotInfo
  -> result with provenance
```

| | |
|---|---|
| Inputs | KnotInfo name, PD code, braid word, Gauss code, Dowker-Thistlethwaite code; mirror images, connected sums, cables and Whitehead doubles of these |
| Invariants | the names marked native in section 7 |
| Outputs | `InvariantResult` (section 5) |

## 2. Principles

1. **Native compute.** Every returned value is computed by Tetradrome's own code. No external
   topology tool computes a returned value or is needed to obtain one; they only check answers
   (section 6). There is no `backend=` argument: the invariant name selects the engine.
2. **Faithful.** The raw computation is the reference and is always runnable. Only exact,
   answer-preserving reductions may optimize it. No heuristics: no truncated gradings, no
   assumption of thinness or alternation, no probabilistic rank, no early-termination guess
   (`docs/engines.md`, Faithfulness).
3. **Agreement.** Every reduction tier and every scheduled form returns the identical answer
   as its reference (`docs/engines.md`, Faithfulness).
4. **One way to run.** Every calculation is a scheduler job (`docs/scheduler.md`).
5. **Validated by default.** `strict` requires a computed oracle wherever one exists, and any
   oracle that runs and disagrees raises (section 6).
6. **Provenance.** No bare values. Every result records its method, the versions that can
   move it, and each validator's identity, version and verdict (section 5). Provenance is
   never dropped for size. Dependencies are updated, not pinned: the run records the version
   it used.
7. **Fail loud.** No silent fallback, default or coercion. A calculation that will not fit is
   refused before it starts (`docs/engines.md`, Memory gate).
8. **General objects.** The scope is the toolset of smooth 4-dimensional topology, not a knot
   calculator. Knots are validated first, but no representation may assume a single
   component. Links and manifold inputs are built when an invariant needs them.
9. **Specialize the dataset, not the mathematics.** No engine contains anything specific to
   one knot.
10. **Claim strength.** A reported claim is a computation, an obstruction or a theorem
    reference, never a proof. A nonzero obstruction can show a knot lacks a property; a
    vanishing one shows nothing (`docs/conventions.md`).
11. **Speed is data, never a gate.** Correctness, auditability and portability outrank it.

## 3. Non-goals

- Proving theorems, or claiming new mathematics without expert review.
- Replacing the existing tools. They are the validation reference.
- Calling a knot slice because an obstruction vanishes.
- Requiring a GPU or an external tool to compute.
- A graphical interface or a diagram editor.

## 4. Architecture

```text
src/tetradrome/
  knots.py        public input surface
  bounds.py       braid index, arc index and Thurston-Bennequin number, between bounds
  errors.py       public error types
  fourmanifolds/  intersection forms; the branched double cover of an alternating knot; knot traces;
                  framed links and Kirby moves
  diagrams/       NormalizedDiagram; PD parsing; construction from name, PD, braid and code;
                  mirrors, sums and satellites; adequacy, positivity, Turaev genus;
                  link components and linking numbers; classical invariants of a link from a braid;
                  the multivariable Alexander polynomial;
                  Seifert structure of a PD
  invariants/     compute(), compute_all, compute_many, list_supported;
  reports.py      Markdown report of a knot, its invariants, obstructions and 4-genus bounds
                  the Seifert-form engine; Jones
  engines/        front ends, one per theory: cube.py, khovanov/, floer/, bordered/
  algebra/        shared graded-complex back end and its reduction tiers
  scheduler/      runs every calculation as jobs
  backends/       validators only: knotinfo_backend.py, registry.py, one adapter per oracle

scripts/          install_oracles.sh, provision_runner.py, comparison/ (generates BENCHMARKS.md),
                  benchmarks
tools/            ct_exec.py, generate_benchmarks.py
tests/            pytest; --heavy widens the validation rosters
docs/             engines, scheduler, conventions, validation, how the bordered papers were read,
                  backend_matrix, existing_tools, conway_notes
```

- Everything downstream of `diagrams/` consumes a `NormalizedDiagram`, never a tool's object.
- Engines are theories and differ in their mathematics. `algebra/` knows no theory.
  `backends/` never produces a returned value.
- What a calculation needs installed: the Seifert-form and cube engines use the standard
  library only. The scheduled Floer path needs numpy for its block kernels, uses Numba when
  it is installed, and raises `BackendUnavailable` without numpy; its serial pure-Python
  oracles need neither. `database_knotinfo` supplies the tabulated diagrams and answers.

## 5. Result schema

`src/tetradrome/invariants/schema.py`. All frozen dataclasses.

```python
class Provenance:
    backend: str                  # "tetradrome-native"
    backend_version: str
    method: str                   # "seifert_form" | "seifert_form_by_braid" | "bracket_scan" | "kauffman_bracket"
                                  # | "homfly_scan" | "kauffman_scan" | "kauffman_scan_q"
                                  # | "khovanov_scan_f2" | "khovanov_scan_q"
                                  # | "khovanov_scan_z" | "khovanov_scan_z_width"
                                  # | "reduced_khovanov_scan_f2" | "..._q" | "..._z"
                                  # | "bar_natan_scan_q" | "khovanov_cube_f2" | "khovanov_cube_q"
                                  # | "lee_quantum_filtration" | "odd_khovanov_cube_z" | "grid_hfk_hat"
                                  # | "grid_hfk_genus" | "grid_hfk_fibered"
                                  # | "grid_filtered_tau" | "bordered_hfk_hat"
                                  # | "bordered_hfk_genus" | "bordered_hfk_fibered"
                                  # | "bordered_complex_tau" | "bordered_complex_nu"
                                  # | "bordered_complex_epsilon" | "bordered_complex_l_space"
    inputs: str                   # "braid_word" | "pd_code"
    library_versions: tuple[tuple[str, str], ...]   # (name, version); the interpreter, then each
                                                    # computational library the caller declares
    presentation: GridSource | MorseSource | None   # what the engine ran on. The
                                  # grid, the reduced diagram it was built from, "built" or
                                  # "stored", when, by which code, and its file
                                  # (engines/floer/grid_store.py); or the reduced diagram and
                                  # its Morse presentation (diagrams/morse.py)
    engine_choice: str | None     # "automatic" or "named", where there is a choice
    computation: ComputationRecord  # every scheduler job the calculation ran: kind (for a
                                    # reduction, the reducer), placement, CPUs, NUMA node, GPU,
                                    # seconds; the machine; the package source digest
                                    # (scheduler/session.py)

class ValidatorRecord:
    oracle: str                   # "knotinfo", "regina", "knot_floer_homology", ...
    version: str
    verdict: str                  # "pass" | "fail" | "not_run"

class ValidationStatus:
    validators: tuple[ValidatorRecord, ...]         # KnotInfo is one of them
    d_squared_check: str          # "pass" | "fail" | "not_applicable"; the native complex's own check
    is_validated: bool            # property: some validator passed
    has_disagreement: bool        # property: some validator failed
    def verdict(self, oracle: str) -> str: ...

class InvariantResult:
    knot: str | None              # canonical id (docs/conventions.md), or a label such as "(braid word)"
    invariant: str                # canonical name (section 7)
    value: Any
    provenance: Provenance
    validation: ValidationStatus
    raw: Any = None
```

| Invariant | `value` |
|---|---|
| `determinant`, `signature`, `rasmussen_s`, `ozsvath_szabo_tau`, `nu`, `epsilon`, `three_genus` | `int` |
| `fibered`, `l_space_knot` | `bool` |
| `alexander_polynomial` | tuple of ascending coefficients, shifted so the constant term is nonzero and positive |
| `conway_polynomial` | coefficients of 1, z², z⁴, ... |
| `arf_invariant` | 0 or 1 |
| `signature_function` | tuple of `SignatureBreak`: every root e^(iθ) of the Alexander polynomial with 0 < θ < π, θ/π to ten places, the value before, at and after it, the form's nullity there, and the root exactly (a factor in 2 cos θ and an isolating interval) |
| `torsion_numbers` | `{sheets: orders}` for the cyclic branched covers of 2 to 9 sheets: the orders of H₁'s summands, each dividing the next, 0 for an infinite one |
| `jones_polynomial` | `(low_exponent, coefficients)` in *t*, ascending |
| `upsilon` | `Upsilon(t)` as a `Fraction`, for t in [0,2] (grid homology, small grids) |
| `homfly_polynomial` | `{(v exponent, z exponent): coefficient}` |
| `kauffman_polynomial` | `{(a exponent, z exponent): coefficient}` |
| `q_polynomial` | `(low_exponent, coefficients)` in *x*, ascending |
| `khovanov_homology`, `rational_khovanov_homology`, and their `reduced_` forms | `{(i, j): dimension}` |
| `integral_khovanov_homology`, `reduced_integral_khovanov_homology`, `reduced_integral_odd_khovanov_homology` | `{(i, j): (free rank, torsion orders)}`, the orders prime powers, ascending |
| `khovanov_width` | `int`: the diagonals j − 2i that carry integral homology, torsion included |
| `knot_floer_homology` | `{(Maslov, Alexander): rank}` |

## 6. Validators

`src/tetradrome/backends/registry.py`.

```python
class Validator(Protocol):
    name: str
    covered_invariants: set[str]

    def is_available(self) -> bool: ...
    def version_info(self) -> dict: ...
    def known_value(self, knot, invariant: str) -> Any | None: ...

    # optional: invariants it can test but not state
    tested_invariants: set[str]
    def contradiction(self, knot, invariant: str, value) -> Any | None: ...
```

- A validator confirms or contradicts a native value. It never produces the value a caller
  receives.
- `contradiction` returns `None` when the validator agrees, and otherwise what it found. SageMath
  checks the signature function this way, by sampling it once between breaks.
- `known_value` returns `None` when the validator cannot check this input; the record is
  `not_run`. A blank or sentinel cell in KnotInfo is "cannot check", never a default value.
- The registry holds the wired validators in consultation order and, in `_UNWIRED`, the
  computed oracles that exist but are not wired. Wiring standard: at least two independent
  computed validators per invariant wherever two exist.
- KnotInfo is recorded as one more validator. It validates alone only where no computed
  oracle exists for the invariant.

`compute(..., validate=...)` takes a mode. There is no boolean form.

| Mode | Behaviour |
|---|---|
| `strict` (default) | A computed oracle is required wherever one exists for the invariant, installed on this host or not. A missing one raises `UnvalidatedResult`, which says whether it is not installed (`scripts/install_oracles.sh`) or not wired. KnotInfo is consulted as well. |
| `soft` | Uses the computed oracle when it is installed. Otherwise falls back to KnotInfo and logs that `strict` would have raised. |
| `off` | No validation. The result still carries its provenance and an empty validation record. |

`compute(..., oracles=(...))` asks only the computed oracles it names. A large diagram is beyond
some of them, and the others are left out of the record. `strict` still needs one that agrees.

In `strict` and `soft` an oracle that runs and disagrees raises, and a result with no oracle
agreeing raises `UnvalidatedResult` instead of being returned.

| Topic | Where |
|---|---|
| What each oracle computes and how it is provisioned | `docs/backend_matrix.md`, `scripts/install_oracles.sh` |
| Tool licences | `docs/existing_tools.md` |
| The benchmark's oracle roster (measurement, not validation) | `scripts/comparison/adapters.py` |

## 7. Canonical names

This table is the list of canonical names, beside the KnotInfo column and the
`knot_floer_homology` key for each. `compute()` accepts the native ones; the others are reserved,
so that a name is settled once; `tests/test_canonical_names.py` pins the Native
column against `compute()`.

- Names are `lower_snake_case`, use the term the literature uses, and take the attributed form
  where the invariant is standardly attributed. `rasmussen_s` keeps the letter the literature
  writes.
- F2 is the unmarked coefficient field and every other ring is named: `khovanov_homology` is
  over F2, `rational_khovanov_homology` over ℚ, `integral_khovanov_homology` over ℤ.
- Every other validator's spelling lives in its adapter. Renaming a canonical name is a change
  across `src/`, `scripts/` and `tests/`.
- Knot identity and diagram notation are in `docs/conventions.md`.

| Tetradrome (canonical) | Native | KnotInfo column | `knot_floer_homology` key |
|---|---|---|---|
| `alexander_polynomial` | yes | `alexander_polynomial` | — |
| `jones_polynomial` | yes | `jones_polynomial` | — |
| `homfly_polynomial` | yes | `homfly_polynomial_vector` | — |
| `kauffman_polynomial` | yes | `kauffman_polynomial_vector` | — |
| `q_polynomial` | yes | `q_polynomial` | — |
| `signature` | yes | `signature` | — |
| `determinant` | yes | `determinant` | — |
| `conway_polynomial` | yes | `conway_polynomial_vector` | — |
| `signature_function` | yes | `signature_function` | — |
| `arf_invariant` | yes | `arf_invariant` | — |
| `torsion_numbers` | yes | `torsion_numbers` | — |
| `three_genus` | yes | `three_genus` | `seifert_genus` |
| `smooth_four_genus` | — | `smooth_four_genus` | — |
| `topological_four_genus` | — | `topological_four_genus` | — |
| `rasmussen_s` | yes | `rasmussen_invariant` | — |
| `ozsvath_szabo_tau` | yes | `ozsvath_szabo_tau_invariant` | `tau` |
| `epsilon` | yes | `epsilon` | `epsilon` |
| `nu` | yes | not used (`docs/conventions.md`) | `nu` |
| `fibered` | yes | `fibered` | `fibered` |
| `l_space_knot` | yes | `l_space` | `L_space_knot` |
| `khovanov_homology` (F2) | yes | `khovanov_unreduced_integral_vector` (mod 2 by universal coefficients) | — |
| `rational_khovanov_homology` | yes | `khovanov_unreduced_integral_vector` (free part) | — |
| `integral_khovanov_homology` | yes | `khovanov_unreduced_integral_vector` | — |
| `reduced_khovanov_homology` (F2) | yes | `khovanov_reduced_mod2_vector` | — |
| `reduced_rational_khovanov_homology` | yes | `khovanov_reduced_rational_vector` | — |
| `reduced_integral_khovanov_homology` | yes | `khovanov_reduced_integral_vector` | — |
| `reduced_integral_odd_khovanov_homology` | yes | `khovanov_odd_integral_vector` | — |
| `khovanov_width` | yes | none (`width` is another invariant) | — |
| `knot_floer_homology` | yes | `hfk_polynomial_vector` | `ranks` / `total_rank` |
| `smoothly_slice` | — | none; slice exactly when `smooth_four_genus` is 0 | — |
| `topologically_slice` | — | none; slice exactly when `topological_four_genus` is 0 | — |

## 8. Public API

```python
import tetradrome as td

td.knots.from_name(name)                      # "K11n34", "4_1"
td.knots.from_pd(pd_code, identity=None)
td.knots.from_braid(word, identity=None)      # off-table input
td.knots.braid_word(knot)                     # a braid whose closure is the knot
td.invariants.supported()                     # the names compute() accepts
td.invariants.compute(knot, invariant, validate="strict", engine="auto") -> InvariantResult
td.invariants.compute_all(knot, invariants=None, validate="strict") -> dict[str, InvariantResult]
```

`engine` names the engine where there is a choice; `"auto"` is the first listed. An engine named for
an invariant it does not compute raises.

| Invariants | Engines |
|---|---|
| HFK-hat, three-genus, fibredness, τ | `"bordered"`, `"grid"` |
| Khovanov over F2 and ℚ, *s* | `"scan"`, `"cube"` |
| determinant, signature, signature function, Alexander, Conway, Arf | `"diagram"`, `"braid"` |

`compute_all` runs its calculations as one graph, and invariants read from one calculation share it:
HFK-hat gives three-genus and fibredness, and the complex over F2[U, V]/(UV) gives τ, ν, ε and the
L-space test.

Errors, all subclasses of `TetradromeError`: `UnknownKnot`, `BackendUnavailable`,
`UnvalidatedResult`.

## 9. Licensing

Apache 2.0.

- All first-party code is original. No GPL or other third-party source is copied or adapted
  into the tree.
- No third-party data is in the tree. `database_knotinfo` (GPL) is the one declared runtime
  dependency; it is read as data and cited.
- GPL tools are optional validators: installed by the user, imported in the validation path
  or run as separate programs, never bundled.
- Because no GPL source or data is distributed inside Tetradrome, no copyleft obligation
  attaches.
- Tool licences are recorded in `docs/existing_tools.md`.

## References

Lisa Piccirillo, "The Conway knot is not slice," *Annals of Mathematics* 191(2), 2020;
arXiv:1808.02923. The motivating example: `docs/conway_notes.md`.
