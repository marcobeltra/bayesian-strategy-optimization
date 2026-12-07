# Version 1.0 — release status

**Private release candidate.** This is an independent, standalone research portfolio repository. No vendor datasets, original private source archive, private Git history or internal review packages are required.

## Verified environments

The numerical baseline was replayed on Linux Python 3.13.5. An independent clean PyPI installation of the earlier candidate succeeded on Linux Python 3.13.18. Branin's continuous optimization trajectories can differ across numerical platforms; the financial experiment reconciled in both recorded environments. See [validation](VALIDATION.md) for precise coverage. `requirements-verified.txt` records observed distribution versions; it is not a hash-pinned cross-platform dependency lock.

## Release gates

- Author approval of report and contribution/rights wording.
- Dependency license and advisory review before public distribution.
- Fresh installation of the revised release, including a Windows check if required; no macOS verification is claimed.
- Confirm repository visibility is private for initial deployment; verify actual GitHub rendering and links after upload.
- Explicit authorization before changing visibility or creating a public release or tag.

The report is unchanged from the approved editorial candidate. Its scientific content and references are preserved. The portfolio version does not require renaming the Python package or relocating validated runtime paths.
