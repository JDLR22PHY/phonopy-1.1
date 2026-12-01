# TaSi₂ Example — PAM, PAMDOS & Species-Projected Bands

This directory contains force constants and inputs for chiral hexagonal $\text{TaSi}_2$ (space group $P6_222$, No. 180) demonstrating the Phonopy v4 PAM, PAMDOS, and atomic-species band extensions.

## Example Workflows

### 1. PAM-Resolved DOS (`--pamdos`)

Compute and plot the PAM-resolved DOS in $\text{cm}^{-1}$ (`--factor 521.471` for VASP) with an intrinsic chirality cutoff $|l_\alpha| > 0.01$:

```bash
phonopy --mesh 21 21 21 --pamdos --pam-threshold 0.01 --pam-cmap coolwarm --factor 521.471 --fmin 0 -p -s
```

This generates:
- `pam_dos.dat` — frequency-resolved positive and negative state-count DOS (`Jx+`, `Jx-`, `Jy+`, `Jy-`, `Jz+`, `Jz-`).
- `pam_dos.pdf` — mirrored positive/negative PAMDOS with line width, diverging colormap/colorbar, and translucent fill coupled to the local mean angular momentum $\langle J_\alpha \rangle(\omega) / \hbar$.

To also integrate the positive and negative channels over `[--fmin, --fmax]` and save `int_pamdos_results.dat`:

```bash
phonopy --mesh 21 21 21 --pamdos --int-pamdos --pam-threshold 0.01 --factor 521.471 --fmin 0 --fmax 460
```

To also compute the atomic-species-resolved chiral partial DOS (`Ta` and `Si`):

```bash
phonopy --mesh 21 21 21 --pamdos --pam-species --int-pamdos --pam-threshold 0.01 --pam-cmap coolwarm --factor 521.471 --fmin 0 -p -s
```

This additionally writes `pam_dos_Ta.dat`, `pam_dos_Si.dat`, `pam_dos_species.pdf` (comparative VESTA-colored overlay), `pam_dos_Ta.pdf`, `pam_dos_Si.pdf`, and appends per-species integrated states to `int_pamdos_results.dat`.

To evaluate finite-temperature PAM magnitudes (e.g. $T = 300\text{ K}$):

```bash
phonopy --mesh 21 21 21 --pamdos --int-pamdos --pam-threshold 0.01 --pam-temperature 300 --pam-cmap coolwarm --factor 521.471 --fmin 0 -p -s
```

### 2. PAM & Species-Resolved PAM along Bands (`--pam-bands`, `--pam-species`)

First generate `band.yaml` with eigenvectors along the high-symmetry path:

```bash
phonopy --band auto --eigenvectors --factor 521.471
```

Then compute total PAM and Ta/Si species-resolved PAM along the bands (degenerate opposite-sign doublets automatically render as positive inner core + negative outer halo):

```bash
phonopy --pam-bands --pam-species --pam-cmap coolwarm --factor 521.471 -p -s
```

This generates `pam_data.txt`, `pam.png`, `pam_data_Ta.txt`, `pam_Ta.png`, `pam_data_Si.txt`, and `pam_Si.png`.

### 3. Atomic-Species-Projected Bands (`--species-bands`)

Plot the Ta vs. Si eigenvector contribution along the phonon dispersion using built-in VESTA colors:

```bash
phonopy --species-bands --species-method mixed --factor 521.471 -p -s
```

This generates `species_bands_data.txt` and `species_bands.png`.

### 4. Combined Band Structure + PAMDOS (`--with-pam-bands`)

With `band.yaml` present in the working directory:

```bash
phonopy --mesh 21 21 21 --pamdos --pam-threshold 0.01 --pam-cmap coolwarm --with-pam-bands --factor 521.471 --fmin 0 -p -s
```

This saves `pam_dos.dat` and `pam_dos_with_bands.pdf`.
