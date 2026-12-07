# Scientific validation and reproducibility

## Independent numerical review

The research framework was independently reviewed using AI assistance in a fresh Linux x86-64 environment (Python 3.13.18, clean PyPI installation of the pinned direct dependencies). Financial experiments and exposure diagnostics matched the archived numerical records; Branin BO trajectories varied with the numerical environment, although BO won all ten paired runs in both environments (archived median regret 0.000203; independent replay 0.000144). The exact-trajectory assumption for continuous BO did not hold across environments; the corrected notebook check was tested independently. The revised reconciliation now reports every table, flags differences with a nonzero exit status after reporting, and explicitly uses the copied source. A qualitative live BO smoke check is not proof of exact trajectory equality.

## Verified numerical and software properties (Linux, Python 3.13.5)

- 39/39 tests passed (22 existing plus 17 independent AI-review oracles), one GP boundary warning retained.
- Full replay of 7,200 main objective evaluations from empty experiment output directories: 23/23 numerical tables matched at absolute tolerance 1e-10, excluding timing. This covers 264,000 daily records plus 20,000 passive-half records. No main evidence numeric file was modified. The same-environment result does not imply cross-platform bitwise reproducibility.
- A fault-injection check on the reconciliation function included one numerical difference and one missing file; all eight fixture tables were reported, two failures identified. Missing inputs are not treated as matches.
- Both revised notebooks executed from new kernels with all 19 code cells and 10 inline figures; no execution errors. The revised cross-platform NB01 criterion was tested by the independent reviewer in its environment, and by the current local run. The complete revised repository has not been installed afresh from PyPI a second time.
- Seven independently generated long-path diagnostic CSVs match the independent review at absolute tolerance 1e-10. This includes 444 grid points, 120 frozen selections and 13 generator checks. The diagnostic is post-hoc and never changes frozen selections or the optimizer. It is separate from the 7,200 main calls.
- Paired IS and OOS comparisons rebuilt from archived run records and group metrics; all three robust arms displayed. The exposure figure is limited to the main study and avoids a causal title.

## Environment and remaining limitations

The original QA used a locally isolated offline environment; the independent review subsequently achieved a clean PyPI installation. The revised numerical validation was run on the available Linux Python 3.13.5 environment with NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0. No new installation from PyPI or Windows/macOS test was performed for the revised baseline. `requirements-verified.txt` is a historical version snapshot for provenance, not an installation file or an artifact-hash lockfile. The standard installation excludes the optional notebook exporter; see [dependency status](DEPENDENCIES.md). Runtime comparisons are machine-specific. Author approval of the report and attribution and the fresh dependency security check remain open; the copyright policy is documented in [rights](RIGHTS.md). No vendor data or private original source is required.
