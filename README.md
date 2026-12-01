[![Version Badge](https://anaconda.org/conda-forge/phonopy/badges/version.svg)](https://anaconda.org/conda-forge/phonopy)
[![Downloads Badge](https://anaconda.org/conda-forge/phonopy/badges/downloads.svg)](https://anaconda.org/conda-forge/phonopy)
[![PyPI](https://img.shields.io/pypi/dm/phonopy.svg?maxAge=2592000)](https://pypi.python.org/pypi/phonopy)
[![codecov](https://codecov.io/gh/phonopy/phonopy/branch/main/graph/badge.svg)](https://codecov.io/gh/phonopy/phonopy)

# Phonopy with PAM, PAMDOS & Atomic-Species Bands (based on Phonopy v4.12.0)

Phonon code mainly written in Python, with the compute-intensive parts handled
by the Rust backend (`phonors`). Upstream Phonopy documentation is available at
http://phonopy.github.io/phonopy/.

This fork extends **Phonopy v4.12.0** with native CLI and Python API support for:
- **Phonon Angular Momentum (PAM)** along high-symmetry band paths (`--pam-bands`), including **per-species PAM decomposition** (`--pam-species`, `--pam-select-species`) and **degenerate chiral doublet visualization** (positive inner core + negative outer halo).
- **PAM-Resolved Density of States (PAMDOS)** (`--pamdos`) and **frequency-window integration** (`--int-pamdos`), plus side-by-side **Bands + PAMDOS** plots (`--with-pam-bands`).
- **Atomic-Species-Projected Phonon Band Structures** (`--species-bands`) with built-in VESTA element colors.
- **Automatic frequency unit detection and conversion** across all outputs and plots via Phonopy's `--factor` / `unit_conversion_factor` (THz, cm⁻¹, meV, eV, or custom factors).

---

## Physical Definitions & Key Behavior

- **PAM Normalization (Zhang & Niu, PRL 112, 085503, 2014):**
  For each phonon mode $(\mathbf{q}, \nu)$ and Cartesian axis $\alpha \in \{x, y, z\}$,
  $$l_\alpha(\mathbf{q}, \nu) = \boldsymbol{\epsilon}^\dagger M_\alpha \boldsymbol{\epsilon} \in [-1, 1], \qquad J_\alpha(\mathbf{q}, \nu) = l_\alpha(\mathbf{q}, \nu)\left(n_{\mathrm{Bose}}(\omega, T) + \tfrac{1}{2}\right)\hbar.$$
  At $T = 0\text{ K}$, $J_\alpha \in [-0.5, +0.5]\,\hbar$. Frequencies are converted automatically to eV internally for $n_{\mathrm{Bose}}(\omega, T)$, and near-zero translational/imaginary modes ($\omega \le 10^{-3}\text{ THz}$) are excluded from thermal Bose–Einstein divergence at $T > 0$.
- **Degenerate Subspaces (Gauge Invariance & Core–Halo Rendering):**
  - Within degenerate frequency subspaces (`degeneracy_tolerance = 1e-4` THz), $M_\alpha$ is projected and diagonalized independently for each axis $\alpha$ so PAM eigenvalues are gauge-invariant.
  - When plotting PAM bands (`scatter` and `colormap`), overlapping opposite-sign degenerate modes (e.g. a $\pm J$ chiral doublet at $\Gamma, A, K, H$ or along degenerate branches) are rendered with a **positive inner core** and a **negative outer halo** on the same colormap scale—preserving degeneracy, both signs, and both magnitudes instead of overwriting or cancelling them to zero.
- **Species-Resolved PAM Sum Rule:**
  Decomposing PAM by chemical species computes $J_\alpha^{(s)} = \langle \psi | P_s M_\alpha P_s | \psi \rangle (n_{\mathrm{Bose}} + 1/2)\hbar$ in the diagonalized eigenbasis, satisfying $\sum_s J_\alpha^{(s)} = J_\alpha^{\mathrm{total}}$ identically even in degenerate subspaces.
- **PAM-Resolved DOS (`--pamdos`) & Species-Resolved PAMDOS (`--pam-species`):**
  - `PAMDos` counts phonon states strictly by intrinsic chirality $|l_\alpha(\mathbf{q}, \nu)| > \text{threshold}$ (temperature-independent state counts in `states/unit_freq`, integrated in `states/cell`) using either the linear tetrahedron method (`phonors` / Python) or Gaussian/Lorentzian smearing.
  - With `--pam-species` (or `--pam-select-species`), computes the intrinsic chiral partial DOS for each atomic species $s$ weighted by its normalized eigenvector weight $w_s$ and classified by its own chirality $|l_\alpha^{(s)}| > \text{threshold}$ (bounded by the species PDOS and resolving opposing sublattice rotations).
  - Simultaneously, the mean angular momentum per state $\langle |J_\alpha| \rangle(\omega)$ (and $\langle |J_\alpha^{(s)}| \rangle(\omega)$ per species) is accumulated and encoded directly in the plots through **line width**, **diverging colormap/colorbar** (or VESTA colors in comparative species plots), and **coupled translucent fill opacity/color**—keeping true state-count peak heights while making strongly chiral frequency regions stand out immediately.
- **Mesh Symmetry:**
  Mesh symmetry is disabled **only** when `--pamdos` is active; standard Phonopy calculations retain full symmetry.

---

## Installation

Phonopy v4 is pure Python with prebuilt Rust wheels (`phonors>=0.9.0`) and
`symfc>=1.8`—no C compiler is required for normal installation:

```bash
pip install -e .
```

Or install runtime dependencies explicitly first:

```bash
pip install "phonors>=0.9.0" "symfc>=1.8"
pip install -e . --no-build-isolation
```

See also the upstream installation guide: https://phonopy.github.io/phonopy/install.html.

---

## CLI Usage Guide

In Phonopy v4, `phonopy` directly runs calculations from `phonopy_params.yaml`,
`phonopy_disp.yaml`, or `POSCAR` + `FORCE_CONSTANTS` (and `phonopy-load` remains available as an alias).

### Step 1: Generate `band.yaml` with Eigenvectors (required for band-based commands)

```bash
# Auto high-symmetry path (THz, default)
phonopy --band auto --eigenvectors

# Or using a band.conf file in cm⁻¹ (VASP conversion factor = 521.471)
phonopy -c POSCAR band.conf --factor 521.471
```

> `band.yaml` automatically records `frequency_unit_conversion_factor`, so all downstream PAM and species-band commands detect the unit automatically or convert it on the fly if a different `--factor` is passed.

### 2. PAM along Phonon Bands (`--pam-bands`)

```bash
# Compute PAM (T = 0 K) and save pam_data.txt + pam.png
phonopy --pam-bands -p -s

# Custom colormap, finite temperature (300 K), cm⁻¹ units, and frequency window
phonopy --pam-bands --pam-temperature 300 --pam-cmap coolwarm --factor 521.471 --fmin 0 --fmax 450 -p -s
```

Outputs:
- `pam_data.txt` (columns: `Distance`, `Frequency (<unit>)`, `Jx`, `Jy`, `Jz`)
- `pam.png` (when `-p -s` are passed)

### 3. Species-Resolved PAM along Bands (`--pam-species` / `--pam-select-species`)

```bash
# Export and plot total PAM + every atomic species in the structure
phonopy --pam-bands --pam-species --pam-cmap coolwarm --factor 521.471 -p -s

# Export and plot only selected species (comma- or space-separated)
phonopy --pam-bands --pam-select-species "Ta,Si" --pam-cmap coolwarm -p -s
phonopy --pam-bands --pam-select-species Ta -p -s
```

Outputs:
- `pam_data.txt`, `pam.png` (total PAM)
- `pam_data_<Species>.txt`, `pam_<Species>.png` (per-species contributions summing exactly to total PAM)

### 4. Atomic-Species-Projected Phonon Bands (`--species-bands`)

```bash
# Continuous RGB color-mixing using built-in VESTA colors (default method: mixed)
phonopy --species-bands -p -s

# Scatter mode with custom frequency units and range
phonopy --species-bands --species-method scatter --factor 521.471 --fmin 0 --fmax 450 -p -s

# Override element colors with a custom VESTA .ini or "Symbol R G B" file
phonopy --species-bands --species-colors my_colors.ini -p -s
```

Outputs:
- `species_bands_data.txt` (columns: `Distance`, `Frequency (<unit>)`, `<Species1>`, `<Species2>`, …; weights sum to 1 per mode)
- `species_bands.png` (when `-p -s` are passed)

### 5. PAM-Resolved DOS (`--pamdos`) & Integration (`--int-pamdos`)

```bash
# PAM-resolved DOS in THz (default threshold |l_alpha| > 1e-5)
phonopy --mesh 31 31 31 --pamdos --fmin 0 -p -s

# Recommended chirality cutoff (e.g. |l_alpha| > 0.01) in cm⁻¹ with coolwarm colormap
phonopy --mesh 21 21 21 --pamdos --pam-threshold 0.01 --pam-cmap coolwarm --factor 521.471 --fmin 0 -p -s

# Integrate positive/negative PAMDOS over a frequency window (without plotting)
phonopy --mesh 31 31 31 --pamdos --int-pamdos --pam-threshold 0.01 --fmin 0 --fmax 10

# Finite-temperature PAMDOS (state counts stay T-independent; colormap/linewidth/fill reflect J(T))
phonopy --mesh 21 21 21 --pamdos --int-pamdos --pam-threshold 0.01 --pam-temperature 300 --pam-cmap coolwarm -p -s

# Species-resolved chiral partial DOS (comparative VESTA plot + individual species plots/data)
phonopy --mesh 21 21 21 --pamdos --pam-species --int-pamdos --pam-threshold 0.01 --pam-cmap coolwarm --factor 521.471 --fmin 0 -p -s

# Restrict species-resolved PAMDOS to selected species
phonopy --mesh 21 21 21 --pamdos --pam-select-species "Ta,Si" --pam-threshold 0.01 -p -s
```

Outputs:
- `pam_dos.dat` (`Frequency (<unit>)`, `Jx+`, `Jx-`, `Jy+`, `Jy-`, `Jz+`, `Jz-`)
- `pam_dos.pdf` (when `-p -s` are passed)
- `pam_dos_<Species>.dat`, `pam_dos_species.pdf` (comparative VESTA overlay), and `pam_dos_<Species>.pdf` (when `--pam-species` / `--pam-select-species` is set)
- `int_pamdos_results.dat` (when `--int-pamdos` is set; includes per-species integration when `--pam-species` is active)

### 6. Combined Band Structure + PAMDOS (`--with-pam-bands`)

Requires `band.yaml` (with eigenvectors) in the working directory:

```bash
phonopy --mesh 21 21 21 --pamdos --pam-threshold 0.01 --pam-cmap coolwarm --with-pam-bands --factor 521.471 --fmin 0 -p -s
```

Outputs:
- `pam_dos.dat`
- `pam_dos_with_bands.pdf` (when `-s` is passed)

---

## CLI Options & Configuration Tags Reference

| CLI Option | Config Tag | Default | Description |
| :--- | :--- | :--- | :--- |
| `--pam-bands` | `PAM_BANDS = .TRUE.` | `.FALSE.` | Compute PAM ($J_x, J_y, J_z$) along bands from `band.yaml` (`pam_data.txt`, `pam.png`). |
| `--pam-species` | `PAM_SPECIES = .TRUE.` | `.FALSE.` | Decompose `--pam-bands` or `--pamdos` by atomic species (`pam_<S>.png`, `pam_dos_<S>.dat/pdf`, `pam_dos_species.pdf`). |
| `--pam-select-species SPEC` | `PAM_SELECT_SPECIES = Ta Si` | all | Restrict per-species PAM / PAMDOS export and plots to selected species (implies `--pam-species`). |
| `--species-bands` | `SPECIES_BANDS = .TRUE.` | `.FALSE.` | Compute and plot atomic-species-projected bands from `band.yaml` (`species_bands_data.txt`, `species_bands.png`). |
| `--species-method {mixed,scatter}` | `SPECIES_METHOD = mixed` | `mixed` | Coloring method for `--species-bands`. |
| `--species-colors FILE` | `SPECIES_COLORS = path` | built-in VESTA | Custom color file (VESTA `elements.ini` format or `Symbol R G B`). |
| `--pamdos` | `PAMDOS = .TRUE.` | `.FALSE.` | Compute PAM-resolved DOS on the q-mesh (`pam_dos.dat`, `pam_dos.pdf`). |
| `--int-pamdos` | `INT_PAMDOS = .TRUE.` | `.FALSE.` | Integrate positive/negative PAMDOS over `[--fmin, --fmax]` (`int_pamdos_results.dat`). |
| `--with-pam-bands` | `WITH_PAM_BANDS = .TRUE.` | `.FALSE.` | Plot PAM-projected bands alongside PAMDOS (`pam_dos_with_bands.pdf`). |
| `--pam-threshold FLOAT` | `PAM_THRESHOLD = 0.01` | `1e-5` | Minimum intrinsic chirality $|l_\alpha|$ included in PAMDOS state counts. |
| `--pam-temperature FLOAT` | `PAM_TEMPERATURE = 300` | `0.0` | Temperature in K for the Bose–Einstein factor in PAM and PAMDOS. |
| `--pam-cmap STR` | `PAM_CMAP = coolwarm` | `seismic` | Matplotlib diverging colormap for PAM band and PAMDOS plots. |
| `--factor FLOAT` | `FREQUENCY_CONVERSION_FACTOR` | calculator default | Standard Phonopy frequency unit conversion factor; dynamically updates units, labels, and $n_{\mathrm{Bose}}$. |
| `--fmin` / `--fmax` | `DOS_RANGE` | auto | Frequency range for PAMDOS, integration, and band plot y-limits. |

---

## Python API Quick Reference

```python
import phonopy

ph = phonopy.load("phonopy_params.yaml")
# Optional: switch frequency units to cm⁻¹ (VASP)
# ph.unit_conversion_factor = 521.471

# 1. PAMDOS on full mesh (is_mesh_symmetry=False is required for PAM)
ph.run_mesh([21, 21, 21], with_eigenvectors=True, is_mesh_symmetry=False)
ph.run_pam_dos(
    freq_min=0.0, use_tetrahedron_method=True, temperature=0.0,
    threshold=0.01, int_pamdos=True, by_species=True,
)
ph.write_pam_dos("pam_dos.dat")
ph.write_pam_dos_by_species("pam_dos")  # writes pam_dos_<Species>.dat
ph.plot_pam_dos(pam_cmap="coolwarm").savefig("pam_dos.png", dpi=200, bbox_inches="tight")
ph.plot_pam_dos_species().savefig("pam_dos_species.png", dpi=200, bbox_inches="tight")
ph.plot_pam_dos(pam_cmap="coolwarm", species="Ta").savefig("pam_dos_Ta.png", dpi=200, bbox_inches="tight")

# 2. PAM along bands (total and by species) from band.yaml
J_tot, J_sp, species, dists, freqs, segs, labels = ph.write_pam_by_species_from_yaml(
    yaml_file="band.yaml",
    temperature=0.0,
)
fig = ph.plot_pam_bands(dists, freqs, J_tot, segs, labels=labels, pam_cmap="coolwarm")
fig.savefig("pam.png", dpi=200, bbox_inches="tight")

# 3. Combined Band Structure + PAMDOS
plt_comb = ph.plot_band_structure_and_pam_dos(yaml_file="band.yaml", temperature=0.0, pam_cmap="coolwarm")
plt_comb.savefig("pam_dos_with_bands.png", dpi=200, bbox_inches="tight")

# 4. Atomic-species-projected bands from band.yaml
fig_sp = ph.plot_species_bands_from_yaml(yaml_file="band.yaml", method="mixed")
fig_sp.savefig("species_bands.png", dpi=300, bbox_inches="tight")
```

---

## Tests

Tests are written using `pytest`:

```bash
# Run PAM, PAMDOS, and atomic-species band tests
pytest -v test/phonon/test_pam.py test/phonon/test_species_bands.py

# Run the full test suite
pytest
```

Upstream architecture principles and the migration plan toward v5/v6 are
documented at https://phonopy.github.io/phonopy/development.html.
