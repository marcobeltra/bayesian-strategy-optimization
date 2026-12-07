# Scientific validation and reproducibility

## Independent numerical review

The research framework was independently reviewed using AI assistance in a fresh Linux x86-64 environment (Python 3.13.18, clean PyPI installation of the pinned direct dependencies). Financial experiments and exposure diagnostics matched the archived numerical records; Branin BO trajectories varied with the numerical environment, although BO won all ten paired runs in both environments (archived median regret 0.000203; independent replay 0.000144). The exact-trajectory assumption for continuous BO did not hold across environments; the corrected notebook check was tested independently. The revised reconciliation now reports every table, flags differences with a nonzero exit status after reporting, and explicitly uses the copied source. A qualitative live BO smoke check is not proof of exact trajectory equality.

## Verified numerical and software properties (Linux, Python 3.13.5)

- 39/39 tests passed (22 existing plus 17 independent AI-review oracles), one GP boundary warning retained.
- Full replay of 7,200 main objective evaluations from empty experiment output directories: 23/23 numerical tables matched at absolute tolerance 1e-10, excluding timing. This covers 264,000 daily records plus 20,000 passive-half records. No main evidence numeric file was modified. The same-environment result does not imply cross-platform bitwise reproducibility.
- A fault-injection check on the reconciliation function included one numerical difference and one missing file; all eight fixture tables were reported, two failures identified. Missing inputs are not treated as matches.
- Both revised notebooks executed from new kernels with all 19 code cells and 10 inline figures; no execution errors. The revised cross-platform NB01 criterion was tested by the independent reviewer in its environment, and by the current local run. This describes the earlier baseline; see the subsequent independent report review below.
- Seven independently generated long-path diagnostic CSVs match the independent review at absolute tolerance 1e-10. This includes 444 grid points, 120 frozen selections and 13 generator checks. The diagnostic is post-hoc and never changes frozen selections or the optimizer. It is separate from the 7,200 main calls.
- Paired IS and OOS comparisons rebuilt from archived run records and group metrics; all three robust arms displayed. The exposure figure is limited to the main study and avoids a causal title.

## Environment and remaining limitations

The original QA used a locally isolated offline environment; the independent review subsequently achieved a clean PyPI installation. The revised numerical validation was run on the available Linux Python 3.13.5 environment with NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0. No new installation from PyPI or Windows/macOS test was performed for the revised baseline. `requirements-verified.txt` is a historical version snapshot for provenance, not an installation file or an artifact-hash lockfile. The standard installation excludes the optional notebook exporter; see [dependency status](DEPENDENCIES.md). Runtime comparisons are machine-specific. The December 2026 Windows attempt did not complete the fresh dependency security check; see the audit summary below. The copyright policy is documented in [rights](RIGHTS.md). No vendor data or private original source is required.

## Publication integrity audit (7 December 2026)

The pre-release audit was run against Git commit `657f334a170525e11adce92569d2e580e6d179fb`. Git integrity and local/remote alignment passed. All 360 full-manifest and 54 source-manifest hashes matched; two reachable commits and 371 distinct blob/path pairs matched the two authorized snapshots. A bounded privacy-pattern scan passed. The repository remained unchanged. This check covers the observed reachable history, not hidden host-side refs, semantic ownership or OCR.

The isolated Python 3.13.18 runtime started, but Windows Smart App Control blocked creation of its research virtual environment. The final Windows clean install, advisory scan, notebook rerun and numerical replay therefore did not execute. Earlier Linux numerical and notebook evidence remains valid for the unchanged scientific implementation. No updated security clearance or Windows compatibility claim is made. The P1 changes retain the numerical implementation and frozen experiment artifacts.

## Final independent report review (7 December 2026)

An independent AI-assisted review using Linux Python 3.13.18 reconciled 23 numerical tables, passed all 39 tests, and regenerated 14 archived scientific figures. Its review identified two substantive issues: inconsistent series/legend colors introduced during report styling, and a missing direct Jinja2 dependency for pandas DataFrame.style. Both notebooks executed successfully after Jinja2 3.1.6 was installed.

Remediation uses the original vector scientific figures and modifies only their header and outer paper background. In the Branin search-geometry figure, three regret annotation boxes are removed and their text moved above the plots; underlying data paths remain unchanged. The warning statement now distinguishes 300 GP convergence warnings and 76 acquisition-refinement warnings (376 total). No optimization experiment or numerical artifact is changed.

Follow-up in the available Linux Python 3.13.5 environment with Jinja2 3.1.6 passed all 39 tests, executed both notebooks from fresh kernels, and reconciled 137 accessible claims with no mismatch (one earlier cross-platform replay claim was not rerun; three prior-review external cross-checks were not repeated). Notebook sources and image outputs match the archive; the saved version banners reflect the executed package version 1.0.0. The independent vector comparison found no color mismatch; a path-by-path source comparison confirmed all 1,432 scientific paths unchanged, excluding three removed annotation boxes. A fresh installation from the exact amended requirements file and current dependency advisory scan remain unverified; this is not a security clearance.
