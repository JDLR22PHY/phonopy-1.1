# Changelog

## [4.12.0-pam] - 2026-12-01

### Changed
- Upgraded repository base from Phonopy `v2.28.0` to Phonopy `v4.12.0` (pure-Python packaging with Rust `phonors` backend and `symfc>=1.8`)
- Replaced hardcoded frequency labels (`cm⁻¹` / `THz`) across PAM bands, PAMDOS, species bands, and integration outputs with automatic frequency unit detection and conversion matching Phonopy's `--factor` / `unit_conversion_factor` (supporting THz, cm⁻¹, meV, eV, and custom factors, plus explicit `xlabel`/`ylabel` overrides)
- Converted frequencies automatically to eV for the Bose–Einstein distribution in `phonon_angular_momentum` regardless of the active frequency unit, with numerically stable handling for $\omega \le 0$
- Ported `PAMDos` tetrahedron integration to Phonopy v4's `TetrahedronDOSAccumulator` (single-pass Rust/Python support)

### Added
- Added atomic-species-resolved chiral partial DOS (`--pamdos --pam-species` and `--pam-select-species`): weights each species' contribution by its normalized eigenvector weight $w_s$ (computed in the rotated $M_\alpha$ eigenbasis inside degenerate subspaces) and classifies by intrinsic species chirality $|l_\alpha^{(s)}| > \text{threshold}$ in a single `TetrahedronDOSAccumulator` pass (plus smearing support), generating `pam_dos_<Species>.dat`, comparative VESTA-colored `pam_dos_species.pdf`, individual `pam_dos_<Species>.pdf`, and per-species integration in `int_pamdos_results.dat`
- Rendered overlapping opposite-sign degenerate modes in PAM band plots (`scatter` and `colormap`) as a positive inner core + negative outer halo on the same colormap scale (`degeneracy_tolerance=1e-3` THz by default), preserving degeneracy, both signs, and both magnitudes without overwriting or cancelling to zero
- Enhanced `PAMDos` plotting (`plot_pam_dos` and the DOS panel of `plot_band_structure_and_pam_dos`) with mirrored translucent fills (`PolyCollection`), per-frequency line width (`LineCollection`), and a diverging colormap/colorbar all coupled to the mean angular momentum $\langle J_\alpha \rangle(\omega) / \hbar$ per state, while counting states cleanly by intrinsic chirality $|l_\alpha| > \text{threshold}$
- Added atomic-species-resolved PAM decomposition along bands (`--pam-bands --pam-species` and `--pam-select-species`), generating per-species data (`pam_data_<species>.txt`) and separate plots (`pam_<species>.png`) with exact sum rule $\sum_s J_\alpha^{(s)} = J_\alpha^{\mathrm{total}}$ including in degenerate subspaces
- Integrated atomic-species-projected band structure directly into Phonopy (`phonopy/phonon/species_bands.py`, `Phonopy` API, and CLI flags `--species-bands`, `--species-method {mixed,scatter}`, `--species-colors`) with built-in VESTA colors, `species_bands_data.txt` export, and automatic frequency unit/label handling
- Recorded `frequency_unit_conversion_factor` in `band.yaml` metadata so downstream PAM and species-band commands automatically detect and convert frequency units

### Removed
- Removed the obsolete standalone `Postprocessing_scripts/` directory (`plot_phonon_dispersion_color.py`, `README_phonon_coloring.md`, `elements-VESTA.ini.txt`, and sample `band.yaml`), now fully superseded by native `phonopy --species-bands`

### Fixed
- Excluded near-zero translational/imaginary modes (`freqs_thz <= cutoff_frequency`, default `1e-3` THz) from the Bose–Einstein thermal divergence at $T > 0$ in `phonon_angular_momentum`, `phonon_angular_momentum_by_species`, and `PAMDos.integrate_states_in_frequency_range`
- Removed duplicate factor of 2 in `phonon_angular_momentum` so $l_\alpha = \epsilon^\dagger M_\alpha \epsilon \in [-1, 1]$ and $J_\alpha = l_\alpha (n_{\mathrm{Bose}} + 1/2)$ in units of $\hbar$ (Zhang & Niu, PRL 112, 085503, 2014)
- Added gauge-invariant diagonalization of $M_\alpha$ within degenerate frequency subspaces in `phonon_angular_momentum` (`degeneracy_tolerance=1e-4` THz by default)
- Fixed `Mesh.eigenvectors` transposition before passing to `phonon_angular_momentum` in `PAMDos`
- Fixed NumPy 2.x compatibility by using `np.trapezoid` (with fallback to `np.trapz`)
- Fixed PAM CLI defaults (`default=None`) so mesh symmetry is only disabled when `--pamdos` is explicitly enabled, and fixed `UnboundLocalError` when running `--pamdos` without `-p`
- Restored `Dos.set_draw_area` default `npts=200` for upstream compatibility while keeping `npts=600` in `PAMDos`

## [Unreleased] - 2025-04-09

### Added
- New script `plot_phonon_dispersion_color.py` in Postprocessing_scripts for colored phonon dispersion plotting
- Command line argument `--pam-cmap` to specify custom colormap for PAM bands plotting
- Command line argument `--with-pam-bands` to plot PAMDOS alongside PAM projected phonon dispersion
- Fixed colorbar range for PAM bands plot to [-1, 1]

## [2.28.1] - 2024-03-25

### Added
- New `--pam-bands` command option to calculate PAM along band structure paths
- New `--int-pamdos` command option to integrate PAM-resolved DOS and calculate difference between positive and negative states
- Temperature control for PAM calculations via `--pam-temperature` (default: 0)
- Frequency range control for DOS integration using `--fmin` and `--fmax`

### Changed
- Renamed `-ldos` flag to `--pamdos` for better clarity and consistency
- Updated plotting functionality to show PAM along band structure and PAM-resolved DOS side by side
- Improved graph proportions when saving with `-s` flag

### Fixed
- Integration functionality for PAM-resolved DOS
- Temperature-dependent PAM calculations
- Frequency range filtering for DOS integration

## [2.28.0] - Initial Release
- Initial implementation of PAM and PAM-resolved DOS features
