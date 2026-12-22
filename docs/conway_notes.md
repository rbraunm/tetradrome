# Conway Notes

The mathematics of the motivating example, drafted from the literature and not yet reviewed by a
topologist. It makes no new claim.

## The knot

The Conway knot is the 11-crossing knot `K11n34`. It and the Kinoshita-Terasaka
knot (`K11n42`) form a mutant pair. The Conway knot has trivial Alexander
polynomial, so by Freedman's work it is **topologically slice**; and the cheap smooth
slice obstructions -- the tau and nu invariants from knot Floer homology, and
Rasmussen's s-invariant -- **vanish** for it.

## The question

A knot is **smoothly slice** if it bounds a smoothly embedded disk in the 4-ball.
The Conway knot's smooth sliceness was the last open case among knots with 12 or
fewer crossings until 2020.

## Piccirillo's strategy

The key ingredient is the **trace embedding lemma** (folklore): a knot `K` is
smoothly slice if and only if its 4-dimensional **trace** `X(K)` smoothly embeds in
the 4-sphere. A knot is not determined by its trace: there exist distinct knots `K`
and `K'` with diffeomorphic traces (Akbulut), and such siblings need not be
concordant (Miller-Piccirillo). So two knots can share a trace while one has a
vanishing s-invariant and the other does not.

Piccirillo's argument:

1. Construct a knot `K'` that shares the 0-trace with the Conway knot.
2. Since they share a trace, `K'` is smoothly slice if and only if the Conway knot
   is.
3. Compute Rasmussen's s-invariant of `K'` and find it nonzero. A nonzero
   s-invariant obstructs smooth sliceness, so `K'` is not smoothly slice.
4. By step 2, the Conway knot is not smoothly slice either.

Reference: Lisa Piccirillo, "The Conway knot is not slice," Annals of Mathematics
191(2), 2020 (arXiv:1808.02923).

## Later results

The Conway knot has infinite order in the smooth concordance group. Two proofs:

- Donatone-Kegel-Lewark-Truol, arXiv:2606.30422: unknotting number 1 together with
  s != 0 on the Piccirillo pattern knot gives infinite order. For the Conway knot
  that pattern knot is Piccirillo's `K'`, so the witness is the same `rasmussen_s(K')`.
- Golla-Pinzon-Caicedo, arXiv:2609.22378: an independent proof from the d-invariant of
  the 4-fold branched cover. Its one computation is tau(J_0) = -1, by Szabo's
  algorithm in SnapPy.

KnotInfo records `smooth_concordance_order` = `infty` for `11n_34`.

## What computation can and cannot establish

Tetradrome can compute the invariants of the Conway knot and, given a diagram, of `K'`, and check
them against independent tools. It does not show that `K'` shares a trace with the Conway knot:
that is Piccirillo's construction, cited as a theorem and not computed.
