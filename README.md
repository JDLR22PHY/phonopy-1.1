[![Version Badge](https://anaconda.org/conda-forge/phonopy/badges/version.svg)](https://anaconda.org/conda-forge/phonopy)
[![Downloads Badge](https://anaconda.org/conda-forge/phonopy/badges/downloads.svg)](https://anaconda.org/conda-forge/phonopy)
[![PyPI](https://img.shields.io/pypi/dm/phonopy.svg?maxAge=2592000)](https://pypi.python.org/pypi/phonopy)
[![codecov](https://codecov.io/gh/phonopy/phonopy/branch/main/graph/badge.svg)](https://codecov.io/gh/phonopy/phonopy)

# Phonopy with PAM (based on Phonopy v4.12.0)

Phonon code mainly written in Python, with the compute-intensive parts handled
by the Rust backend (`phonors`). Upstream Phonopy user documentation is found at
http://phonopy.github.io/phonopy/

This fork extends Phonopy v4.12.0 with capabilities to compute the **phonon
angular momentum (PAM)** along band paths and the **PAM-resolved density of
states (PAMDOS)** split into positive and negative angular momentum
contributions, along with PAMDOS integration and element-projected dispersion
coloring.

> **Important notes:**
> - Temperature-dependent PAM calculations are supported via `--pam-temperature` (default: `0`).
> - Frequency units and axis labels are handled automatically via Phonopy's `--factor` option (e.g., default THz, or `--factor 521.47083` for cm⁻¹ with VASP, `--factor 33.35641` in post-processing, etc.). The Bose–Einstein distribution converts frequencies automatically to eV regardless of the active frequency unit.
> - Mesh symmetry is turned off **only** when `--pamdos` is active; standard Phonopy calculations retain full symmetry.

## PAM & PAMDOS Features

- **Phonon Angular Momentum (PAM) along Band Paths (`--pam-bands`):**
  Computes $J_x, J_y, J_z$ along high-symmetry band paths from `band.yaml`, automatically adapting to the frequency unit stored in `band.yaml` or requested via `--factor`. Supports per-species PAM decomposition via `--pam-species` (and `--pam-select-species`) satisfying $\sum_s J_\alpha^{(s)} = J_\alpha^{\mathrm{total}}$.
- **PAM-Resolved DOS (`--pamdos`):**
  Counts phonon states separated by positive ($l_\alpha > \text{threshold}$) and negative ($l_\alpha < -\text{threshold}$) intrinsic phonon angular momentum ($J_x^\pm, J_y^\pm, J_z^\pm$) using either the linear tetrahedron method (including the v4 Rust `phonors` backend) or smearing, and renders plots with translucent mirrored fills where both line thickness and a diverging colormap/colorbar encode the mean angular momentum $\langle J_\alpha \rangle(\omega)$ per state.
- **PAMDOS Integration (`--int-pamdos`):**
  Integrates the positive and negative PAMDOS channels over `[--fmin, --fmax]` and writes the net difference (`int_pamdos_results.dat`).
- **Combined Band + PAMDOS Plot (`--with-pam-bands`):**
  Plots PAM-colored phonon band structure alongside the PAM-resolved DOS with shared dynamic frequency units and custom colormaps (`--pam-cmap`).
- **Atomic-Species-Projected Bands (`--species-bands`):**
  Computes normalized atomic-species contributions along band paths from `band.yaml` (`species_bands_data.txt`) and plots element-colored dispersions (`species_bands.png`) with built-in VESTA colors, supporting `--species-method {mixed,scatter}`, `--species-colors`, `--factor`, `--fmin`, and `--fmax`.
- **Standalone Post-Processing Script (`Postprocessing_scripts/plot_phonon_dispersion_color.py`):**
  Standalone script for element-weighted phonon dispersion coloring with automatic frequency unit detection and conversion. See `Postprocessing_scripts/README_phonon_coloring.md`.

## Installation

Phonopy v4 is pure Python with prebuilt Rust wheels (`phonors>=0.9.0`) and
`symfc>=1.8` — no C compiler is required for normal installation:

```bash
pip install -e .
```

Or to install runtime dependencies explicitly first:

```bash
pip install "phonors>=0.9.0" "symfc>=1.8"
pip install -e . --no-build-isolation
```

See also the upstream installation guide: https://phonopy.github.io/phonopy/install.html.

## PAM Usage Examples

In Phonopy v4, `phonopy` directly runs calculations from `phonopy_params.yaml` /
`phonopy_disp.yaml` (and `phonopy-load` remains available as an alias):

1. **PAM-resolved DOS (THz, default):**
   ```bash
   phonopy --mesh 31 31 31 -p --pamdos --fmin 0 -s
   ```

2. **PAM-resolved DOS in $\text{cm}^{-1}$ (VASP factor):**
   ```bash
   phonopy --mesh 31 31 31 -p --pamdos --factor 521.47083 --fmin 0 -s
   ```

3. **PAMDOS with PAM-colored bands and custom colormap:**
   ```bash
   phonopy --mesh 31 31 31 -p --pamdos --pam-cmap viridis --with-pam-bands -s
   ```

4. **PAM along band structure paths (from `band.yaml`):**
   ```bash
   phonopy --band auto --eigenvectors
   phonopy --pam-bands -p -s
   # Or convert frequencies automatically to cm^-1:
   phonopy --pam-bands --factor 521.47083 -p -s
   ```

5. **PAMDOS integration over a frequency window:**
   ```bash
   phonopy --mesh 61 61 61 --pamdos --int-pamdos --fmin 0 --fmax 10
   ```

### PAM Command Options

- `--pamdos`: Calculate PAM-resolved DOS (`pam_dos.dat`).
- `--pam-bands`: Calculate PAM along band structure paths from `band.yaml` (`pam_data.txt`).
- `--pam-species`: Decompose `--pam-bands` into per-species PAM data and separate plots (`pam_data_<species>.txt`, `pam_<species>.png`).
- `--pam-select-species SPEC`: Select specific species (e.g. `V` or `V,Si`) for per-species PAM output/plots with `--pam-bands`.
- `--species-bands`: Calculate and plot atomic-species-projected bands from `band.yaml` (`species_bands_data.txt`, `species_bands.png`).
- `--species-method {mixed,scatter}`: Coloring method for `--species-bands` (default: `mixed`).
- `--species-colors FILE`: Custom VESTA colors file for `--species-bands` (uses built-in VESTA table by default).
- `--pam-temperature FLOAT`: Temperature in K for Bose–Einstein factor (default: `0`).
- `--pam-threshold FLOAT`: Minimum $|J|$ threshold for plotting PAM points (default: `1e-5`).
- `--pam-cmap STR`: Matplotlib colormap name for PAM band plots (default: `seismic`).
- `--with-pam-bands`: Plot PAM-projected bands alongside PAMDOS.
- `--int-pamdos`: Integrate positive and negative PAMDOS over `[--fmin, --fmax]`.
- `--factor FLOAT`: Standard Phonopy frequency unit conversion factor; dynamically sets units and axis labels for all PAM/PAMDOS plots and outputs.

## Upstream Phonopy Development & Tests

Tests are written using `pytest`:

```bash
pytest
```

Upstream architecture principles and the migration plan toward v5/v6 are
documented at https://phonopy.github.io/phonopy/development.html.
