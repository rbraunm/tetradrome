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
| Regina, Khoca, KnotJob, knotkit, JavaKh, KhoHo, kht++, SageMath | not recorded here | validators or measured oracles, imported in the validation path or run as separate programs |

No third-party source or data is in the tree. The user installs the optional tools
(`SPEC.md` section 9).
