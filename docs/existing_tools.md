# Existing Tools

Licences and roles of the external tools. None of them computes a returned value
(`SPEC.md` section 2). What each provisioned oracle computes is in `backend_matrix.md`. The
versions on a host are reported by `scripts/install_oracles.sh` and recorded in every
result, so no version is pinned here.

## Licences

| Tool | Licence | How it is used |
|---|---|---|
| KnotInfo (`database_knotinfo`) | GPL | data read at run time: name resolution, tabulated diagrams, tabulated answers. The one declared dependency. |
| `knot_floer_homology` | GPLv2+ | imported in the validation path only |
| Spherogram / SnapPy | GPLv2+ | measured in the benchmark; optional interop. |
| yui-hfk (`yhf`) | MIT | built from source (Rust); the Upsilon and surgery-d-invariant oracle, run as a separate program |
| Regina | GPLv2+ | validator, installed from the `regina` wheel (its declared licence) |
| Khoca | GPLv2+ | validator, installed from the `khoca` wheel (its declared licence) |
| SageMath | GPL | measured oracle, run as a separate program |
| kht++ | AGPLv3 | validator, built from source (`LICENSE.md` in the repository) |
| KnotJob | none stated | validator, run as a separate program; the jar and source are distributed freely from the author's page, which states no licence, and the distribution carries no licence file |
| knotkit | none stated | validator, built from source; the repository carries no licence file |
| JavaKh | none stated (upstream GPL) | validator, built from source; the `JavaKh-v2` repository states no licence, and its README says the code is taken as-is from the Knot Atlas (`katlas.org`), whose `KnotTheory` package is GPL |
| KhoHo | none stated | validator, built from source; the repository carries no licence file |

No third-party source or data is in the tree: the user installs the optional tools themselves
(`SPEC.md` section 9), so each tool's licence governs that user's install, not this repository. The
four tools with no stated licence (KnotJob, knotkit, JavaKh, KhoHo) are academic calculators their
authors distribute for use but without a formal licence; a user who needs clear terms should ask
the author.
