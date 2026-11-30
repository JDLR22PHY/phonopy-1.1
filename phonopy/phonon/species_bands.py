# SPDX-License-Identifier: BSD-3-Clause
"""Calculation and plotting of atomic-species-projected phonon band structures."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from phonopy.phonon.pam import resolve_frequency_unit
from phonopy.physical_units import get_calculator_physical_units

# Default VESTA element RGB colors (0-1 range), matching elements-VESTA.ini.txt
DEFAULT_VESTA_COLORS: dict[str, tuple[float, float, float]] = {
    "H": (1.00000, 0.80000, 0.80000),
    "D": (0.80000, 0.80000, 1.00000),
    "He": (0.98907, 0.91312, 0.81091),
    "Li": (0.52731, 0.87953, 0.45670),
    "Be": (0.37147, 0.84590, 0.48292),
    "B": (0.12490, 0.63612, 0.05948),
    "C": (0.50430, 0.28659, 0.16236),
    "N": (0.69139, 0.72934, 0.90280),
    "O": (0.99997, 0.01328, 0.00000),
    "F": (0.69139, 0.72934, 0.90280),
    "Ne": (0.99954, 0.21788, 0.71035),
    "Na": (0.97955, 0.86618, 0.23787),
    "Mg": (0.98773, 0.48452, 0.08470),
    "Al": (0.50718, 0.70056, 0.84062),
    "Si": (0.10596, 0.23226, 0.98096),
    "P": (0.75557, 0.61256, 0.76425),
    "S": (1.00000, 0.98071, 0.00000),
    "Cl": (0.19583, 0.98828, 0.01167),
    "Ar": (0.81349, 0.99731, 0.77075),
    "K": (0.63255, 0.13281, 0.96858),
    "Ca": (0.35642, 0.58863, 0.74498),
    "Sc": (0.71209, 0.38930, 0.67279),
    "Ti": (0.47237, 0.79393, 1.00000),
    "V": (0.90000, 0.10000, 0.00000),
    "Cr": (0.00000, 0.00000, 0.62000),
    "Mn": (0.66148, 0.03412, 0.62036),
    "Fe": (0.71051, 0.44662, 0.00136),
    "Co": (0.00000, 0.00000, 0.68666),
    "Ni": (0.72032, 0.73631, 0.74339),
    "Cu": (0.13390, 0.28022, 0.86606),
    "Zn": (0.56123, 0.56445, 0.50799),
    "Ga": (0.62292, 0.89293, 0.45486),
    "Ge": (0.49557, 0.43499, 0.65193),
    "As": (0.45814, 0.81694, 0.34249),
    "Se": (0.60420, 0.93874, 0.06122),
    "Br": (0.49645, 0.19333, 0.01076),
    "Kr": (0.98102, 0.75805, 0.95413),
    "Rb": (1.00000, 0.00000, 0.60000),
    "Sr": (0.00000, 1.00000, 0.15259),
    "Y": (0.40259, 0.59739, 0.55813),
    "Zr": (0.00000, 1.00000, 0.00000),
    "Nb": (0.29992, 0.70007, 0.46459),
    "Mo": (0.70584, 0.52602, 0.68925),
    "Tc": (0.80574, 0.68699, 0.79478),
    "Ru": (0.81184, 0.72113, 0.68089),
    "Rh": (0.80748, 0.82205, 0.67068),
    "Pd": (0.75978, 0.76818, 0.72454),
    "Ag": (0.72032, 0.73631, 0.74339),
    "Cd": (0.95145, 0.12102, 0.86354),
    "In": (0.84378, 0.50401, 0.73483),
    "Sn": (0.60764, 0.56052, 0.72926),
    "Sb": (0.84627, 0.51498, 0.31315),
    "Te": (0.67958, 0.63586, 0.32038),
    "I": (0.55914, 0.12200, 0.54453),
    "Xe": (0.60662, 0.63218, 0.97305),
    "Cs": (0.05872, 0.99922, 0.72578),
    "Ba": (0.11835, 0.93959, 0.17565),
    "La": (0.35340, 0.77057, 0.28737),
    "Ce": (0.82055, 0.99071, 0.02374),
    "Pr": (0.99130, 0.88559, 0.02315),
    "Nd": (0.98701, 0.55560, 0.02744),
    "Pm": (0.00000, 0.00000, 0.96000),
    "Sm": (0.99042, 0.02403, 0.49195),
    "Eu": (0.98367, 0.03078, 0.83615),
    "Gd": (0.75325, 0.01445, 1.00000),
    "Tb": (0.44315, 0.01663, 0.99782),
    "Dy": (0.19390, 0.02374, 0.99071),
    "Ho": (0.02837, 0.25876, 0.98608),
    "Er": (0.28688, 0.45071, 0.23043),
    "Tm": (0.00000, 0.00000, 0.88000),
    "Yb": (0.15323, 0.99165, 0.95836),
    "Lu": (0.15097, 0.99391, 0.71032),
    "Hf": (0.70704, 0.70552, 0.35090),
    "Ta": (0.71952, 0.60694, 0.33841),
    "W": (0.55616, 0.54257, 0.50178),
    "Re": (0.70294, 0.69401, 0.55789),
    "Os": (0.78703, 0.69512, 0.47379),
    "Ir": (0.78975, 0.81033, 0.45049),
    "Pt": (0.79997, 0.77511, 0.75068),
    "Au": (0.99628, 0.70149, 0.22106),
    "Hg": (0.82940, 0.72125, 0.79823),
    "Tl": (0.58798, 0.53854, 0.42649),
    "Pb": (0.32386, 0.32592, 0.35729),
    "Bi": (0.82428, 0.18732, 0.97211),
    "Po": (0.00000, 0.00000, 1.00000),
    "At": (0.00000, 0.00000, 1.00000),
    "Rn": (1.00000, 1.00000, 0.00000),
    "Fr": (0.00000, 0.00000, 0.00000),
    "Ra": (0.42959, 0.66659, 0.34786),
    "Ac": (0.39344, 0.62101, 0.45034),
    "Th": (0.14893, 0.99596, 0.47106),
    "Pa": (0.16101, 0.98387, 0.20855),
    "U": (0.47774, 0.63362, 0.66714),
    "Np": (0.30000, 0.30000, 0.30000),
    "Pu": (0.30000, 0.30000, 0.30000),
    "Am": (0.30000, 0.30000, 0.30000),
    "XX": (0.30000, 0.30000, 0.30000),
}


def read_vesta_colors(
    filename: str | os.PathLike | None = None,
) -> dict[str, tuple[float, float, float]]:
    """Load element RGB colors from a VESTA ``elements.ini`` file.

    When ``filename`` is ``None``, returns a copy of ``DEFAULT_VESTA_COLORS``.
    """
    colors = dict(DEFAULT_VESTA_COLORS)
    if filename is None:
        return colors

    with open(filename) as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) >= 8:  # Format: Z Element r1 r2 r3 R G B
                element = parts[1]
                r, g, b = float(parts[5]), float(parts[6]), float(parts[7])
                colors[element] = (
                    max(0.0, min(1.0, r)),
                    max(0.0, min(1.0, g)),
                    max(0.0, min(1.0, b)),
                )
    return colors


def calculate_species_weights(
    eigenvectors: np.ndarray,
    symbols: Sequence[str],
) -> tuple[list[str], NDArray[np.float64]]:
    """Calculate normalized atomic-species weights for every q-point and band.

    Parameters
    ----------
    eigenvectors : np.ndarray
        Phonon eigenvectors with shape:
        - ``(nqpts, nbnds, natoms, 3, 2)`` (real/imag pairs from ``band.yaml``)
        - ``(nqpts, nbnds, natoms, 3)`` (complex)
        - ``(nqpts, nbnds, 3*natoms)`` (complex)
    symbols : Sequence[str]
        Atomic symbols for the primitive cell (length ``natoms``).

    Returns
    -------
    tuple[list[str], NDArray[np.float64]]
        ``(species_list, weights)`` where ``species_list`` preserves the order
        of first appearance in ``symbols``, and ``weights`` has shape
        ``(nqpts, nbnds, len(species_list))`` with entries summing to 1.

    """
    eig = np.asarray(eigenvectors)
    natoms = len(symbols)
    if eig.ndim == 5 and eig.shape[-1] == 2:
        # (nqpts, nbnds, natoms, 3, 2) -> squared magnitude per atom
        sq_mag = np.sum(eig[..., 0] ** 2 + eig[..., 1] ** 2, axis=-1)
    elif eig.ndim == 4:
        # (nqpts, nbnds, natoms, 3)
        sq_mag = np.sum(np.abs(eig) ** 2, axis=-1)
    elif eig.ndim == 3:
        # (nqpts, nbnds, 3*natoms)
        if eig.shape[2] != 3 * natoms:
            raise ValueError(
                f"Eigenvectors third dimension {eig.shape[2]} does not match "
                f"3 * natoms ({3 * natoms})."
            )
        reshaped = eig.reshape(eig.shape[0], eig.shape[1], natoms, 3)
        sq_mag = np.sum(np.abs(reshaped) ** 2, axis=-1)
    else:
        raise ValueError(f"Unsupported eigenvectors shape: {eig.shape}")

    if sq_mag.shape[2] != natoms:
        raise ValueError(
            f"Number of atoms in eigenvectors ({sq_mag.shape[2]}) does not match "
            f"symbols ({natoms})."
        )

    totals = np.sum(sq_mag, axis=-1, keepdims=True)
    atom_weights = np.where(totals > 0.0, sq_mag / np.where(totals > 0.0, totals, 1.0), 0.0)

    species_list: list[str] = []
    species_indices: dict[str, list[int]] = {}
    for idx, sym in enumerate(symbols):
        if sym not in species_indices:
            species_list.append(sym)
            species_indices[sym] = []
        species_indices[sym].append(idx)

    weights = np.zeros(
        (sq_mag.shape[0], sq_mag.shape[1], len(species_list)), dtype=np.float64
    )
    for sp_idx, sym in enumerate(species_list):
        weights[:, :, sp_idx] = np.sum(atom_weights[:, :, species_indices[sym]], axis=-1)

    return species_list, weights


def read_band_yaml_for_species(
    filename: str | os.PathLike,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    list[int],
    list[str],
    list[str],
    NDArray[np.float64],
    dict,
]:
    """Read band.yaml data required for species-projected band structure."""
    try:
        from yaml import CSafeLoader as Loader
    except ImportError:
        from yaml import SafeLoader as Loader
    import yaml

    _, ext = os.path.splitext(str(filename))
    if ext in (".xz", ".lzma"):
        import lzma

        opener = lzma.open
    elif ext == ".gz":
        import gzip

        opener = gzip.open
    else:
        opener = open

    with opener(filename) as f:
        data = yaml.load(f, Loader=Loader)

    if "points" not in data or not data["points"]:
        raise ValueError("band.yaml does not contain atomic 'points' metadata.")
    symbols = [pt["symbol"] for pt in data["points"]]

    freqs: list[list[float]] = []
    dists: list[float] = []
    eigvec: list[list[np.ndarray]] = []
    labels: list[str | None] = []

    for v in data["phonon"]:
        labels.append(v.get("label", None))
        freqs.append([b["frequency"] for b in v["band"]])
        if "eigenvector" in v["band"][0]:
            eigvec.append([np.array(b["eigenvector"]) for b in v["band"]])
        dists.append(v["distance"])

    if not eigvec:
        raise ValueError(
            "band.yaml does not contain phonon eigenvectors. "
            "Run band structure calculation with --eigenvectors."
        )

    if all(x is None for x in labels):
        if "labels" in data:
            ss = np.array(data["labels"])
            resolved_labels: list[str] = list(ss[0])
            for ii, is_cont in enumerate(ss[:-1, 1] == ss[1:, 0]):
                if not is_cont:
                    resolved_labels[-1] += r"|" + ss[ii + 1, 0]
                resolved_labels.append(ss[ii + 1, 1])
        else:
            resolved_labels = []
    else:
        resolved_labels = [lbl for lbl in labels if lbl is not None]

    segment_nqpoint = list(data.get("segment_nqpoint", [len(dists)]))
    metadata = {
        "calculator": data.get("calculator"),
        "length_unit": data.get("length_unit"),
        "frequency_unit_conversion_factor": data.get(
            "frequency_unit_conversion_factor"
        ),
    }

    return (
        np.asarray(dists, dtype=np.float64),
        np.asarray(freqs, dtype=np.float64),
        segment_nqpoint,
        resolved_labels,
        symbols,
        np.asarray(eigvec, dtype=np.float64),
        metadata,
    )


def calculate_species_bands(
    yaml_file: str | os.PathLike,
    unit_conversion_factor: float | None = None,
    calculator: str | None = None,
    frequency_scale_factor: float | None = None,
) -> tuple[
    list[str],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    list[int],
    list[str],
    float,
    str | None,
]:
    """Calculate species-projected phonon band structure from ``band.yaml``.

    Automatically converts frequencies when ``unit_conversion_factor`` differs
    from ``frequency_unit_conversion_factor`` recorded in ``band.yaml``.
    """
    (
        distances,
        frequencies,
        segment_nqpoint,
        labels,
        symbols,
        eigvec,
        metadata,
    ) = read_band_yaml_for_species(yaml_file)

    calc = calculator if calculator is not None else metadata.get("calculator")
    default_factor = get_calculator_physical_units(calc).factor
    yaml_factor = metadata.get("frequency_unit_conversion_factor")

    effective_factor = float(yaml_factor) if yaml_factor is not None else float(default_factor)
    if frequency_scale_factor is not None:
        frequencies = frequencies * float(frequency_scale_factor)
        effective_factor = effective_factor * float(frequency_scale_factor)
    elif unit_conversion_factor is not None:
        scale = float(unit_conversion_factor) / effective_factor
        if not np.isclose(scale, 1.0, rtol=1e-6):
            frequencies = frequencies * scale
        effective_factor = float(unit_conversion_factor)

    species_list, weights = calculate_species_weights(eigvec, symbols)
    return (
        species_list,
        weights,
        distances,
        frequencies,
        segment_nqpoint,
        labels,
        effective_factor,
        calc,
    )


def write_species_bands_data(
    output_file: str | os.PathLike,
    distances: np.ndarray,
    frequencies: np.ndarray,
    species_list: Sequence[str],
    weights: np.ndarray,
    frequency_unit: str | None = None,
    unit_conversion_factor: float | None = None,
    calculator: str | None = None,
) -> None:
    """Write species-projected band structure weights to a text file."""
    if frequency_unit is None:
        frequency_unit, _, _ = resolve_frequency_unit(
            unit_conversion_factor=unit_conversion_factor,
            calculator=calculator,
        )
    freq_col = f"Frequency ({frequency_unit})" if frequency_unit else "Frequency"
    species_cols = "\t".join(species_list)

    with open(output_file, "w") as f:
        f.write("# Data organized by band\n")
        f.write("# Each band is separated by a blank line\n")
        f.write(f"# Columns: Distance\t{freq_col}\t{species_cols}\n\n")

        n_qpts, n_bands = frequencies.shape
        for band in range(n_bands):
            f.write(f"# Band {band + 1}\n")
            for q in range(n_qpts):
                w_str = "\t".join(f"{weights[q, band, s]:.8f}" for s in range(len(species_list)))
                f.write(f"{distances[q]:.8f}\t{frequencies[q, band]:.8f}\t{w_str}\n")
            f.write("\n")


def plot_species_bands(
    distances: np.ndarray,
    frequencies: np.ndarray,
    species_list: Sequence[str],
    weights: np.ndarray,
    segment_nqpoint: Sequence[int],
    labels: Sequence[str] | None = None,
    method: str = "mixed",
    element_colors: dict[str, tuple[float, float, float]] | None = None,
    colors_file: str | os.PathLike | None = None,
    figsize: tuple[float, float] = (10.0, 7.0),
    ax=None,
    ylabel: str | None = None,
    unit_conversion_factor: float | None = None,
    calculator: str | None = None,
    fmin: float | None = None,
    fmax: float | None = None,
):
    """Plot phonon dispersion curves colored by atomic species contributions.

    Parameters
    ----------
    distances : np.ndarray
        Cumulative q-path distances, shape ``(nqpts,)``.
    frequencies : np.ndarray
        Phonon frequencies, shape ``(nqpts, nbnds)``.
    species_list : Sequence[str]
        Unique atomic species symbols in order.
    weights : np.ndarray
        Normalized species weights, shape ``(nqpts, nbnds, n_species)``.
    segment_nqpoint : Sequence[int]
        Number of q-points in each continuous band path segment.
    labels : Sequence[str], optional
        High-symmetry q-point labels matching segment boundaries.
    method : str, optional
        ``"mixed"`` (default, RGB-blended LineCollection) or ``"scatter"``.
    element_colors : dict, optional
        Mapping ``symbol -> (r, g, b)``. Overrides default VESTA colors.
    colors_file : str or PathLike, optional
        Path to a custom VESTA colors file.
    figsize : tuple[float, float], optional
        Figure size in inches when ``ax`` is None.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw onto.
    ylabel : str, optional
        Custom y-axis label. Inferred dynamically from
        ``unit_conversion_factor`` when None.
    unit_conversion_factor : float, optional
        Phonopy frequency unit conversion factor for dynamic axis labels.
    calculator : str, optional
        Calculator interface name for resolving ``unit_conversion_factor``.
    fmin, fmax : float, optional
        Optional y-axis frequency limits.

    Returns
    -------
    matplotlib.figure.Figure
        The generated matplotlib Figure.

    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Patch

    if method not in ("mixed", "scatter"):
        raise ValueError(f"Unsupported species bands method '{method}'. Use 'mixed' or 'scatter'.")

    colors_map = read_vesta_colors(colors_file)
    if element_colors is not None:
        colors_map.update(element_colors)

    fallback_palette = plt.rcParams["axes.prop_cycle"].by_key().get(
        "color", ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    )
    import matplotlib.colors as mcolors

    species_rgb = []
    for idx, sym in enumerate(species_list):
        if sym in colors_map:
            species_rgb.append(colors_map[sym])
        else:
            rgb = mcolors.to_rgb(fallback_palette[idx % len(fallback_palette)])
            colors_map[sym] = rgb
            species_rgb.append(rgb)
    color_matrix = np.asarray(species_rgb, dtype=np.float64)  # (n_species, 3)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    n_bands = frequencies.shape[1]

    if method == "mixed":
        # Vectorized RGB blending: (nqpts, nbnds, 3)
        blended = np.clip(weights @ color_matrix, 0.0, 1.0)
        for band in range(n_bands):
            start = 0
            for nseg in segment_nqpoint:
                if nseg < 2:
                    start += nseg
                    continue
                x = distances[start : start + nseg]
                y = frequencies[start : start + nseg, band]
                c = blended[start : start + nseg, band, :]
                pts = np.column_stack([x, y]).reshape(-1, 1, 2)
                segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
                seg_colors = 0.5 * (c[:-1] + c[1:])
                lc = LineCollection(segs, colors=seg_colors, linewidths=2.2)
                ax.add_collection(lc)
                start += nseg
    else:
        # Faint guide lines per segment + vectorized scatter per species
        for band in range(n_bands):
            start = 0
            for nseg in segment_nqpoint:
                x = distances[start : start + nseg]
                y = frequencies[start : start + nseg, band]
                ax.plot(x, y, lw=0.5, color="gray", alpha=0.5, zorder=1)
                start += nseg

        x_grid = np.broadcast_to(distances[:, np.newaxis], frequencies.shape)
        for sp_idx, sym in enumerate(species_list):
            w = weights[:, :, sp_idx]
            mask = w > 0.01
            if not np.any(mask):
                continue
            rgb = colors_map[sym]
            rgba = np.zeros((int(np.sum(mask)), 4), dtype=np.float64)
            rgba[:, :3] = rgb
            rgba[:, 3] = np.clip(w[mask], 0.0, 1.0)
            ax.scatter(
                x_grid[mask],
                frequencies[mask],
                s=w[mask] * 20.0,
                c=rgba,
                zorder=3,
            )

    # High-symmetry vertical lines & tick labels (matching plot_pam_data)
    cum = np.cumsum(segment_nqpoint)
    for bnd in cum[:-1]:
        ax.axvline(x=distances[int(bnd)], ls="--", color="gray", alpha=0.8, lw=0.6)

    tick_indices = np.r_[[0], cum - 1]
    tick_indices = np.clip(tick_indices, 0, len(distances) - 1)
    ax.set_xticks(distances[tick_indices])
    if labels and len(labels) == len(tick_indices):
        ax.set_xticklabels(labels)

    ax.axhline(y=0, ls="-", lw=0.5, color="k", alpha=0.6)
    ax.grid(True, ls="--", lw=0.5, color="gray", alpha=0.4)
    ax.set_xlim(float(distances.min()), float(distances.max()))

    y_min = fmin if fmin is not None else min(0.0, float(np.min(frequencies)))
    if fmax is not None:
        y_max = fmax
    else:
        freq_max = float(np.max(frequencies))
        margin = 0.05 * (freq_max - y_min) if freq_max > y_min else 1.0
        y_max = freq_max + margin
    ax.set_ylim(y_min, y_max)

    if ylabel is None:
        _, ylabel, _ = resolve_frequency_unit(
            unit_conversion_factor=unit_conversion_factor,
            calculator=calculator,
        )
    ax.set_ylabel(ylabel)

    legend_handles = [
        Patch(facecolor=colors_map[sym], label=sym) for sym in species_list
    ]
    if legend_handles:
        ax.legend(handles=legend_handles, loc="upper right")

    fig.tight_layout()
    return fig
