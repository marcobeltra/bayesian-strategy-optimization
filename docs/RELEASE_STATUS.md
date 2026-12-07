# Version 1.0.0 — validation status

Standalone research portfolio repository. No vendor datasets, original private source archive, private Git history or internal review packages are required.

## Verified environments and evidence

The numerical baseline was replayed on Linux Python 3.13.5. An independent clean PyPI installation of a previous validated snapshot succeeded on Linux Python 3.13.18. Branin's continuous optimization trajectories can differ across numerical platforms; the financial experiment reconciled in both recorded environments. See [validation](VALIDATION.md) for precise coverage, including the 7 December 2026 publication-integrity audit of the preceding commit. The final release preserves the scientific code except for package-version metadata, all numerical records, and archived scientific figures. Notebook sources are unchanged; saved version banners reflect a verified reexecution. `requirements-verified.txt` is a historical environment record, not installation guidance or a hash-pinned dependency lock.

## Remaining limitations

The final Windows attempt stopped at virtual-environment creation under Smart App Control. An independent AI-assisted Linux review installed the release dependencies and executed both notebooks after adding Jinja2 3.1.6; the dependency is now explicit. A fresh installation of the exact amended requirements file, a current advisory scan, and the Windows notebook and numerical reruns were not completed; no macOS verification is claimed. See [dependencies](DEPENDENCIES.md). The [copyright notice](../COPYRIGHT.md) records the reserved-rights policy. The report records that policy and validation status. The final review corrected the classification of GP and acquisition warnings, clarified paired benchmark comparisons, restored the original series and legend colors, and moved three Branin regret labels without changing plotted data. The report was rebuilt in a new PDF catalog with title, author, subject and page labels; stale Content Credentials from a different PDF were not carried over. The explicit contribution statement remains intact. This is a research release, not a security certification or live-trading system.
