# A first session with Tetradrome

This reproduces a known result end to end, with strict validation, using only pip-installable
tools. It assumes nothing beyond Python 3.11+.

## Install

```bash
git clone https://github.com/rbraunm/tetradrome
pip install "./tetradrome[floer,jit,knotinfo]"
```

- `floer` pulls `knot_floer_homology` (Szabo's calculator), a pip-installable **validator** for the
  knot Floer invariants.
- `jit` pulls `numpy` and `numba`, which the scheduled engines use; they change no answer.
- `knotinfo` pulls `database_knotinfo`, the KnotInfo tables, for resolving names and for a
  tabulated cross-check.

The version you install is the one to cite:

```python
import tetradrome as td
td.__version__          # "0.1.0"
```

## A known result, strictly validated

The trefoil's Ozsvath-Szabo tau invariant is 1. Tetradrome computes it with its own
bordered-algebra engine and, in the default strict mode, refuses to return the number unless an
independent computed oracle agrees.

```python
import tetradrome as td

trefoil = td.knots.from_name("3_1")
tau = td.invariants.compute(trefoil, "ozsvath_szabo_tau")   # strict is the default
print(tau.value)                                            # 1
print(tau.provenance.method)                                # bordered_complex_tau
for v in tau.validation.validators:
    print(v.oracle, v.verdict)                              # knot_floer_homology pass, knotinfo pass
```

`tau.value` is `1`, and the result carries its provenance: the method, the library versions, and
each validator's verdict. If `knot_floer_homology` disagreed, `compute` would raise rather than
return an unchecked number -- that is what strict mode buys.

The same knot's Seifert genus and fibredness come out of the same engine and the same validator:

```python
td.invariants.compute(trefoil, "three_genus").value        # 1
td.invariants.compute(trefoil, "fibered").value            # True
```

## Which invariants validate strictly with only pip

`knot_floer_homology` is a computed oracle for the knot Floer invariants, so strict mode works out
of the box for `ozsvath_szabo_tau`, `nu`, `epsilon`, `knot_floer_homology`, `three_genus` and
`fibered`. The classical invariants (`determinant`, `signature`, `alexander_polynomial`, ...) need
no oracle beyond KnotInfo. Khovanov homology and the Rasmussen *s* invariant have computed oracles
only outside pip (KnotJob, SageMath, Khoca, ...); for those, run `scripts/install_oracles.sh` to
provision the validators strict mode requires, or pass `validate="soft"` to fall back to KnotInfo.

## Bounds, never a bound as a value

Some quantities are not computed exactly but bracketed. The four-genus of the trefoil is reported
between its concordance obstructions and its Seifert genus:

```python
from tetradrome import bounds
g4 = bounds.smooth_four_genus(trefoil)
print(g4.least, g4.greatest, g4.settled)     # 1 1 True
```

Here the bracket closes: tau forces `g4 >= 1` and the Seifert genus gives `g4 <= 1`, so the
trefoil's smooth four-genus is 1. When it does not close, both bounds and KnotInfo's tabulated
value are reported side by side, and the tabulated value is never presented as the answer.

## The motivating result

The repository reproduces Piccirillo's theorem that the Conway knot is not smoothly slice:

```bash
python -m tetradrome.conway
```

This one needs the Khovanov/*s* validators (`scripts/install_oracles.sh`), since the argument
turns on *s* of a knot that shares the Conway knot's 0-trace. The notes are in
`docs/conway_notes.md`.
