# Backend Matrix

What each external tool can compute, how it gets onto a host, and where its details
are recorded. Tetradrome computes every invariant natively; these tools only ever
**validate** a native result or get **measured** against it in the benchmark -- never
produce a returned value (`SPEC.md` section 2). Canonical invariant names are in `SPEC.md`
section 7.

## Where the live state is -- not in this file

This page records capabilities, which change rarely. What is actually wired or
measured changes at every checkpoint and is owned by code, so it is not repeated here:

- **Wired validators, and computed oracles known but not yet wired:**
  `src/tetradrome/backends/registry.py` (`_WIRED`, `_UNWIRED`). The unwired map is
  pinned exactly by `tests/test_validate_modes.py`.
- **Benchmark measurement roster:** `ORACLES` in `scripts/comparison/adapters.py`;
  which rows each oracle fills is in its run function.
- **Provisioning, versions, and build recipes:** `scripts/install_oracles.sh`.

## Capabilities

Canonical invariants only. A capability marked *verified* has been observed against
native on the chiral sweep; *unprobed* means the tool is documented or believed to
compute it but no convention probe has run, so nothing may be wired on it yet.

| Oracle | Provisioned by | Input | Canonical invariants it computes | Notes |
|---|---|---|---|---|
| `knot_floer_homology` (kfh, Szabó HFKcalc) | pip (binary wheel) | PD | `knot_floer_homology`, `three_genus`, `fibered`, `ozsvath_szabo_tau`, `nu`, `epsilon`, `l_space_knot` -- verified | One call gives them all, and with `complex=True` the simplified complex over F[U,V]/(UV). No Upsilon. GPLv2+. |
| Regina | pip | PD only | `jones_polynomial`, `alexander_polynomial`, `determinant` (as \|Δ(-1)\|), `homfly_polynomial` -- verified | No signature. Cannot check a braid-word knot, which has no PD. |
| SageMath | `INSTALL_SAGE=1`, CT 250 only | PD, braid | `alexander_polynomial`, `determinant`, `signature`, `jones_polynomial`, `homfly_polynomial`, `khovanov_homology`, `rational_khovanov_homology` -- verified | The only computed signature oracle provisioned. Conventions are verified on SageMath 9.5, the version CT 250 installs. Sage 10.1 changed its PD convention to anticlockwise, so an upgrade past it mirrors every pinned chiral result: re-run `scripts/verify_sage_conventions.py` before trusting an upgraded Sage. Also measured: the Levine-Tristram signature function (`omega_signature`), and Arf. SageMath 9.5 has no Conway, two-variable Kauffman, algebraic concordance order or braid index (`scripts/probe_sage_targets.py`). Its `Link.genus()` is not wired: whether it is the 3-genus or a Seifert-algorithm bound is unverified. |
| KnotJob | install script (jar) | PD | `rasmussen_s`; Khovanov over ℤ, ℚ and F2, reduced and unreduced; `khovanov_width` -- verified | One run gives integral Khovanov, reduced and unreduced; the rest follows from it. |
| Khoca | pip | PD | Khovanov over ℤ, ℚ and F2, reduced and unreduced -- verified | Each ring computed on its own. **sl(N) for N > 2 needs a bipartite matched diagram: fed a PD it returns nonsense, not an error.** Khoca 1.5 gives wrong results on some multi-component PD codes (fixed upstream after 1.5), so it is not a link oracle at that version. |
| knotkit (`kk`) | install script (source) | PD, name, DT, braid | `rasmussen_s`, `khovanov_homology`, `rational_khovanov_homology` -- verified | `kk s` prints one line; `kk kh` prints LaTeX, which the benchmark adapter decodes. `-r` gives the reduced theory. At most 32 crossings: it packs a resolution into 32 bits. |
| JavaKh | install script (source) | PD | `integral_khovanov_homology`, `rational_khovanov_homology`, `khovanov_homology`, `khovanov_width` -- verified | `-Z` gives integral Khovanov with torsion; F2 is by universal coefficients. No reduced theory. |
| KhoHo | install script (source, PARI/gp) | PD (via `init_diagr`) | `rational_khovanov_homology` -- verified | A KhoHo diagram is a PD matrix with KnotTheory's sign rule. Measured only, not a validator. Also exposes `KhPol_T` / `Torsion` (integral) and an odd module, not yet probed. |
| kht++ (`khtpp`) | install script (source) | `.kht` Morse word; fed KnotInfo braid words | `khovanov_homology` (F2, via reduced tensored with (q + q^-1)) -- verified | Computes the reduced theory over F2, measured on the `khovanov_reduced` row. F2 only: its rational arithmetic is documented as untrustworthy, so no `rasmussen_s`. Reads its input only from a subdirectory, by relative path. Measured only, not a validator. |
| SnapPy / Spherogram | pip | PD, DT, braid, name | none without Sage | Classical invariants are Sage-gated under plain pip. Measured for hyperbolic volume and Chern-Simons, neither canonical, and only on a geometric solution: a torus knot gets n/a rather than a value read off flat tetrahedra. |
| yui-hfk (`yhf`, Taketo Sano) | install script (Rust/cargo, source) | grid (O/X sequences) | `upsilon`, `d` (surgery d-invariants), also HFK/tau/g0 -- verified on Upsilon | MIT. Built with cargo; reads a grid as the JSON `[O, X]`. Its `setup` downloads KnotInfo grids (URL currently 404s), so feed the native grid directly. The only oracle that computes Upsilon. |
| KnotInfo (`database_knotinfo`) | pip | name | tabulated values for most canonical invariants | Not a computed oracle: rides along as a cross-check, and is the sole validator only where nothing computes the invariant. |

## What a plain pip environment gives you

kfh, Regina, Khoca, SnapPy and KnotInfo all install from pip with no compiler. That
covers strict validation of the Floer invariants, Jones, Alexander, determinant, and
Khovanov over F2 and Q. It does not cover signature (Sage only) or Rasmussen `s`
(KnotJob and knotkit both come from `install_oracles.sh`), so strict raises for those
on a pip-only host, naming the missing oracle, while `soft` and `off` work
(`SPEC.md` section 6).
