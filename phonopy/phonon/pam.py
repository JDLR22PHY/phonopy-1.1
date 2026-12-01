"""Calculation of Phonon Angular Momentum (PAM)."""

# Copyright (C) 2011 Atsushi Togo
# All rights reserved.
#
# This file is part of phonopy.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
#   * Redistributions of source code must retain the above copyright
#     notice, this list of conditions and the following disclaimer.
#   * Redistributions in binary form must reproduce the above copyright
#     notice, this list of conditions and the following disclaimer in the
#     documentation and/or other materials provided with the distribution.
#   * Neither the name of the phonopy project nor the names of its
#     contributors may be used to endorse or promote products derived
#     from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
# THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
# IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from phonopy.phonon.degeneracy import DEFAULT_CUTOFF, degenerate_sets
from phonopy.physical_units import (
    get_calculator_physical_units,
    get_physical_units,
)


def resolve_frequency_unit(
    unit_conversion_factor: float | None = None,
    calculator: str | None = None,
    default_factor: float | None = None,
) -> tuple[str, str, float]:
    """Infer frequency unit string, plot axis label, and conversion factor to THz.

    Parameters
    ----------
    unit_conversion_factor : float, optional
        Phonopy frequency unit conversion factor (e.g.
        ``phonon.unit_conversion_factor``). When ``None``, assumes the default
        THz unit.
    calculator : str, optional
        Calculator interface name (e.g. ``"vasp"``, ``"qe"``) used to look up
        the default THz conversion factor if ``default_factor`` is ``None``.
    default_factor : float, optional
        Reference conversion factor to THz for the calculator.

    Returns
    -------
    tuple[str, str, float]
        ``(unit_str, axis_label, to_THz)`` where:
        - ``unit_str`` is ``"THz"``, ``"cm⁻¹"``, ``"eV"``, ``"meV"``, or ``""``
        - ``axis_label`` is ``"Frequency (THz)"``, ``r"Frequency (cm$^{-1}$)"``,
          ``"Frequency (eV)"``, ``"Frequency (meV)"``, or ``"Frequency"``
        - ``to_THz`` multiplies frequencies in the active unit to obtain THz.

    """
    physical_units = get_physical_units()
    if default_factor is None:
        default_factor = get_calculator_physical_units(calculator).factor

    if unit_conversion_factor is None:
        return "THz", "Frequency (THz)", 1.0

    ratio = float(unit_conversion_factor) / float(default_factor)
    to_THz = float(default_factor) / float(unit_conversion_factor)

    if np.isclose(ratio, 1.0, rtol=1e-3):
        return "THz", "Frequency (THz)", 1.0
    if np.isclose(ratio, physical_units.THzToCm, rtol=1e-3):
        return "cm⁻¹", r"Frequency (cm$^{-1}$)", 1.0 / physical_units.THzToCm
    if np.isclose(ratio, physical_units.THzToEv, rtol=1e-3):
        return "eV", "Frequency (eV)", 1.0 / physical_units.THzToEv
    if np.isclose(ratio, physical_units.THzToEv * 1000.0, rtol=1e-3):
        return "meV", "Frequency (meV)", 1.0 / (physical_units.THzToEv * 1000.0)
    return "", "Frequency", to_THz


def resolve_frequency_unit_from_scale(
    scale_factor: float = 1.0,
    base_unit_conversion_factor: float | None = None,
    calculator: str | None = None,
) -> tuple[str, str, float]:
    """Infer frequency unit from a post-processing frequency multiplier.

    Parameters
    ----------
    scale_factor : float, optional
        Multiplier applied to frequencies already stored in a file (e.g.
        ``1.0`` for unchanged THz, ``33.35641`` for THz -> cm⁻¹).
    base_unit_conversion_factor : float, optional
        The Phonopy ``unit_conversion_factor`` originally used when the file
        was written. When ``None``, the file is assumed to be in THz.
    calculator : str, optional
        Calculator interface name used to obtain the default THz factor.

    Returns
    -------
    tuple[str, str, float]
        ``(unit_str, axis_label, to_THz)``.

    """
    default_factor = get_calculator_physical_units(calculator).factor
    base_factor = (
        float(base_unit_conversion_factor)
        if base_unit_conversion_factor is not None
        else default_factor
    )
    effective_factor = base_factor * float(scale_factor)
    return resolve_frequency_unit(
        unit_conversion_factor=effective_factor,
        calculator=calculator,
        default_factor=default_factor,
    )


def phonon_angular_momentum(
    freq: np.ndarray,
    polar_vec: np.ndarray,
    temp: float = 0.0,
    freq_to_THz: float = 1.0,
    degeneracy_tolerance: float | None = DEFAULT_CUTOFF,
    cutoff_frequency: float = 1e-3,
) -> np.ndarray:
    """Calculate phonon angular momentum (PAM) in units of ℏ.

    Evaluates :math:`J_\\alpha(\\mathbf{q}, \\nu) = l_\\alpha(\\mathbf{q}, \\nu)
    \\left(n_{\\mathrm{Bose}}(\\omega, T) + \\tfrac{1}{2}\\right)` (in units of
    :math:`\\hbar`), where :math:`l_\\alpha = \\epsilon^\\dagger M_\\alpha
    \\epsilon \\in [-1, 1]` and :math:`(M_\\alpha)_{\\beta\\gamma} =
    -i\\varepsilon_{\\alpha\\beta\\gamma}` (Zhang & Niu, PRL 112, 085503, 2014).

    Within degenerate frequency subspaces (defined by ``degeneracy_tolerance``
    in THz), the Hermitian operator :math:`M_\\alpha` is projected onto the
    degenerate subspace and diagonalized independently for each Cartesian axis
    :math:`\\alpha \\in \\{x, y, z\\}` so that the resulting PAM eigenvalues are
    gauge-invariant with respect to the arbitrary basis returned by ``eigh``.

    Parameters
    ----------
    freq : np.ndarray
        Phonon frequencies (in THz by default, or in another unit when
        ``freq_to_THz`` is provided). Shape ``(nqpts, nbnds)``.
    polar_vec : np.ndarray
        Phonon eigenvectors. Can be:
        - shape ``(nqpts, nbnds, natoms, 3)`` for directly using components
        - shape ``(nqpts, nbnds, 3*natoms)`` which will be reshaped
    temp : float, optional
        Temperature in Kelvin (default: 0.0).
    freq_to_THz : float, optional
        Multiplicative factor converting ``freq`` into THz for the
        Bose-Einstein distribution and degeneracy detection (default: 1.0).
    degeneracy_tolerance : float or None, optional
        Frequency difference threshold in THz below which modes at the same
        q-point are treated as degenerate and diagonalized in the
        :math:`M_\\alpha` basis (default: ``1e-4`` THz). Set to ``None`` or
        ``0`` to disable degenerate-subspace diagonalization.

    Returns
    -------
    np.ndarray
        Phonon angular momentum in units of ℏ; shape ``(3, nqpts, nbnds)``.

    """
    physical_units = get_physical_units()
    kb = physical_units.KB  # eV/K
    thz_to_ev = physical_units.THzToEv  # eV/THz

    freq_arr = np.asarray(freq, dtype=np.float64)
    freqs_thz = freq_arr * freq_to_THz

    # Handle temperature effects with numerically stable Bose-Einstein factor.
    # Exclude zero/translational (|freq| <= cutoff_frequency in THz) and
    # imaginary modes from the thermal 1/(exp(x)-1) divergence at T > 0.
    if np.isclose(temp, 0.0):
        nbose: float | np.ndarray = 0.5
    else:
        positive = freqs_thz > cutoff_frequency
        freq_ev = freqs_thz * thz_to_ev
        x = np.clip(np.where(positive, freq_ev / (kb * temp), 1.0), 1e-12, 700.0)
        nbose = np.where(positive, 0.5 + np.exp(-x) / (-np.expm1(-x)), 0.5)

    # Determine if we need to reshape the eigenvectors
    if len(polar_vec.shape) == 3:  # shape=(nqpts, nbnds, 3*natoms)
        num_atoms = polar_vec.shape[2] // 3
        if polar_vec.shape[2] != 3 * num_atoms:
            raise ValueError(
                f"Eigenvectors third dimension size {polar_vec.shape[2]} "
                "is not divisible by 3."
            )
        E = polar_vec.reshape(polar_vec.shape[0], polar_vec.shape[1], num_atoms, 3)
    else:  # Already shape=(nqpts, nbnds, natoms, 3)
        E = polar_vec

    # Component pairs for angular momentum calculation (Jx, Jy, Jz):
    # l_alpha = <e | M_alpha | e> = sum_kappa Im(e1^* e2 - e1 e2^*)
    #         = 2 * sum_kappa Im(e1^* e2) in [-1, 1].
    ixyz = [[1, 2], [2, 0], [0, 1]]

    Jxyz = np.zeros((3, freq_arr.shape[0], freq_arr.shape[1]), dtype=np.float64)

    for ii in range(3):
        e1 = E[:, :, :, ixyz[ii][0]]
        e2 = E[:, :, :, ixyz[ii][1]]
        Jxyz[ii] = np.sum(e1.conj() * e2 - e1 * e2.conj(), axis=2).imag

    # Diagonalize M_alpha within degenerate subspaces so PAM is gauge-invariant.
    if (
        degeneracy_tolerance is not None
        and degeneracy_tolerance > 0.0
        and freqs_thz.shape[1] > 1
    ):
        sorted_freqs = np.sort(freqs_thz, axis=1)
        deg_q_indices = np.flatnonzero(
            np.any(np.diff(sorted_freqs, axis=1) < degeneracy_tolerance, axis=1)
        )
        for q_idx in deg_q_indices:
            for band_indices in degenerate_sets(
                freqs_thz[q_idx], cutoff=degeneracy_tolerance
            ):
                if len(band_indices) <= 1:
                    continue
                E_sub = E[q_idx, band_indices]  # shape: (d, natoms, 3)
                for ii in range(3):
                    u1 = E_sub[:, :, ixyz[ii][0]]  # (d, natoms)
                    u2 = E_sub[:, :, ixyz[ii][1]]  # (d, natoms)
                    # Projected Hermitian matrix L_ab = <e_a | M_alpha | e_b>
                    mat = -1j * (u1.conj() @ u2.T) + 1j * (u2.conj() @ u1.T)
                    mat = 0.5 * (mat + mat.conj().T)
                    Jxyz[ii, q_idx, band_indices] = np.linalg.eigvalsh(mat)
                if isinstance(nbose, np.ndarray):
                    nbose[q_idx, band_indices] = np.mean(nbose[q_idx, band_indices])

    return Jxyz * nbose  # shape=(3, nqpts, nbnds)


def phonon_angular_momentum_by_species(
    freq: np.ndarray,
    polar_vec: np.ndarray,
    symbols: Sequence[str],
    temp: float = 0.0,
    freq_to_THz: float = 1.0,
    degeneracy_tolerance: float | None = DEFAULT_CUTOFF,
    cutoff_frequency: float = 1e-3,
    return_species_weights: bool = False,
):
    """Calculate total and atomic-species-resolved phonon angular momentum (PAM).

    Decomposes the phonon angular momentum into atomic-species contributions:

    .. math::

        J_\\alpha^{(s)}(\\mathbf{q}, \\nu)
        = \\left( \\sum_{\\kappa \\in s}
          \\operatorname{Im}\\!\\left(
              \\epsilon_{\\mathbf{q}\\nu,\\kappa,\\beta_1}^*
              \\epsilon_{\\mathbf{q}\\nu,\\kappa,\\beta_2}
              - \\epsilon_{\\mathbf{q}\\nu,\\kappa,\\beta_1}
              \\epsilon_{\\mathbf{q}\\nu,\\kappa,\\beta_2}^*
          \\right) \\right)
          \\left( n_{\\mathrm{Bose}}(\\omega_{\\mathbf{q}\\nu}, T)
                 + \\tfrac{1}{2} \\right) \\hbar

    satisfying the exact sum rule
    :math:`\\sum_s J_\\alpha^{(s)}(\\mathbf{q}, \\nu) = J_\\alpha^{\\mathrm{total}}(\\mathbf{q}, \\nu)`.

    Within degenerate frequency subspaces, the total Hermitian operator
    :math:`M_\\alpha` is diagonalized and the rotated eigenstates are used to
    evaluate each species' contribution so that the sum rule holds identically
    and opposing species contributions are resolved consistently in the
    :math:`M_\\alpha` eigenbasis.

    Parameters
    ----------
    freq : np.ndarray
        Phonon frequencies, shape ``(nqpts, nbnds)``.
    polar_vec : np.ndarray
        Phonon eigenvectors, shape ``(nqpts, nbnds, natoms, 3)`` or
        ``(nqpts, nbnds, 3*natoms)``.
    symbols : Sequence[str]
        Atomic symbols for the primitive cell (length ``natoms``).
    temp : float, optional
        Temperature in Kelvin (default: 0.0).
    freq_to_THz : float, optional
        Factor converting ``freq`` into THz (default: 1.0).
    degeneracy_tolerance : float or None, optional
        Frequency threshold in THz for degenerate-subspace diagonalization
        (default: ``1e-4`` THz).
    cutoff_frequency : float, optional
        Frequency cutoff in THz below which thermal Bose-Einstein occupation
        is suppressed (default: ``1e-3`` THz).
    return_species_weights : bool, optional
        When True, also return normalized per-species eigenvector weights
        ``weights_by_species`` (shape ``(3, nqpts, nbnds)`` per species,
        evaluated in the rotated :math:`M_\\alpha` eigenbasis inside
        degenerate subspaces so ``|l_s| <= w_s`` and ``sum_s w_s == 1``).

    Returns
    -------
    tuple
        ``(Jxyz_total, species_list, Jxyz_by_species)`` by default, or
        ``(Jxyz_total, species_list, Jxyz_by_species, weights_by_species)``
        when ``return_species_weights=True``.

    """
    physical_units = get_physical_units()
    kb = physical_units.KB  # eV/K
    thz_to_ev = physical_units.THzToEv  # eV/THz

    freq_arr = np.asarray(freq, dtype=np.float64)
    freqs_thz = freq_arr * freq_to_THz

    if np.isclose(temp, 0.0):
        nbose: float | np.ndarray = 0.5
    else:
        positive = freqs_thz > cutoff_frequency
        freq_ev = freqs_thz * thz_to_ev
        x = np.clip(np.where(positive, freq_ev / (kb * temp), 1.0), 1e-12, 700.0)
        nbose = np.where(positive, 0.5 + np.exp(-x) / (-np.expm1(-x)), 0.5)

    if len(polar_vec.shape) == 3:
        num_atoms = polar_vec.shape[2] // 3
        if polar_vec.shape[2] != 3 * num_atoms:
            raise ValueError(
                f"Eigenvectors third dimension size {polar_vec.shape[2]} "
                "is not divisible by 3."
            )
        E = polar_vec.reshape(polar_vec.shape[0], polar_vec.shape[1], num_atoms, 3)
    else:
        E = polar_vec
        num_atoms = E.shape[2]

    if len(symbols) != num_atoms:
        raise ValueError(
            f"Length of symbols ({len(symbols)}) does not match number of atoms ({num_atoms})."
        )

    species_list: list[str] = []
    species_indices: dict[str, list[int]] = {}
    for atom_idx, sym in enumerate(symbols):
        if sym not in species_indices:
            species_list.append(sym)
            species_indices[sym] = []
        species_indices[sym].append(atom_idx)

    ixyz = [[1, 2], [2, 0], [0, 1]]
    nqpts, nbnds = freq_arr.shape
    Jxyz_total = np.zeros((3, nqpts, nbnds), dtype=np.float64)
    Jxyz_by_species: dict[str, np.ndarray] = {
        sym: np.zeros((3, nqpts, nbnds), dtype=np.float64) for sym in species_list
    }
    weights_by_species: dict[str, np.ndarray] | None = None
    if return_species_weights:
        atom_sq = np.sum(E.real**2 + E.imag**2, axis=3)  # (nqpts, nbnds, natoms)
        tot_sq = np.sum(atom_sq, axis=2, keepdims=True)
        atom_sq = np.where(tot_sq > 0.0, atom_sq / np.where(tot_sq > 0.0, tot_sq, 1.0), 0.0)
        weights_by_species = {}
        for sym in species_list:
            w_2d = np.sum(atom_sq[:, :, species_indices[sym]], axis=2)  # (nqpts, nbnds)
            weights_by_species[sym] = np.broadcast_to(
                w_2d[None, :, :], (3, nqpts, nbnds)
            ).copy()

    for ii in range(3):
        e1 = E[:, :, :, ixyz[ii][0]]
        e2 = E[:, :, :, ixyz[ii][1]]
        l_atom = (e1.conj() * e2 - e1 * e2.conj()).imag  # (nqpts, nbnds, natoms)
        Jxyz_total[ii] = np.sum(l_atom, axis=2)
        for sym in species_list:
            Jxyz_by_species[sym][ii] = np.sum(l_atom[:, :, species_indices[sym]], axis=2)

    if (
        degeneracy_tolerance is not None
        and degeneracy_tolerance > 0.0
        and freqs_thz.shape[1] > 1
    ):
        sorted_freqs = np.sort(freqs_thz, axis=1)
        deg_q_indices = np.flatnonzero(
            np.any(np.diff(sorted_freqs, axis=1) < degeneracy_tolerance, axis=1)
        )
        for q_idx in deg_q_indices:
            for band_indices in degenerate_sets(
                freqs_thz[q_idx], cutoff=degeneracy_tolerance
            ):
                if len(band_indices) <= 1:
                    continue
                E_sub = E[q_idx, band_indices]  # (d, natoms, 3)
                for ii in range(3):
                    c1, c2 = ixyz[ii]
                    u1 = E_sub[:, :, c1]  # (d, natoms)
                    u2 = E_sub[:, :, c2]  # (d, natoms)
                    mat = -1j * (u1.conj() @ u2.T) + 1j * (u2.conj() @ u1.T)
                    mat = 0.5 * (mat + mat.conj().T)
                    evals, eigvecs_sub = np.linalg.eigh(mat)
                    # Rotate degenerate subspace into M_alpha eigenbasis:
                    # |e_tilde_m> = sum_a V_{a, m} |e_a>
                    E_rot = np.einsum("am,akc->mkc", eigvecs_sub, E_sub)
                    r1 = E_rot[:, :, c1]
                    r2 = E_rot[:, :, c2]
                    l_atom_rot = (r1.conj() * r2 - r1 * r2.conj()).imag  # (d, natoms)
                    Jxyz_total[ii, q_idx, band_indices] = evals
                    for sym in species_list:
                        Jxyz_by_species[sym][ii, q_idx, band_indices] = np.sum(
                            l_atom_rot[:, species_indices[sym]], axis=1
                        )
                    if weights_by_species is not None:
                        sq_rot = np.sum(E_rot.real**2 + E_rot.imag**2, axis=2)  # (d, natoms)
                        tot_rot = np.sum(sq_rot, axis=1, keepdims=True)
                        sq_rot = np.where(
                            tot_rot > 0.0,
                            sq_rot / np.where(tot_rot > 0.0, tot_rot, 1.0),
                            0.0,
                        )
                        for sym in species_list:
                            weights_by_species[sym][ii, q_idx, band_indices] = np.sum(
                                sq_rot[:, species_indices[sym]], axis=1
                            )
                if isinstance(nbose, np.ndarray):
                    nbose[q_idx, band_indices] = np.mean(nbose[q_idx, band_indices])

    Jxyz_total = Jxyz_total * nbose
    for sym in species_list:
        Jxyz_by_species[sym] = Jxyz_by_species[sym] * nbose

    if return_species_weights:
        assert weights_by_species is not None
        return Jxyz_total, species_list, Jxyz_by_species, weights_by_species
    return Jxyz_total, species_list, Jxyz_by_species


def read_band_yaml(
    filename: str | os.PathLike,
    return_metadata: bool = False,
):
    """Read phonon data from a YAML file.

    Parameters
    ----------
    filename : str or os.PathLike
        Path to the YAML file (e.g. ``band.yaml``).
    return_metadata : bool, optional
        When True, append a metadata dictionary (``calculator``,
        ``length_unit``, ``frequency_unit_conversion_factor``) as an 8th
        element of the returned tuple. Default is False.

    Returns
    -------
    tuple
        ``(Bcell, distances, frequencies, qpoints, segment_nqpoint, labels,
        eigenvectors)`` (plus ``metadata`` when ``return_metadata=True``).

    """
    try:
        from yaml import CLoader as Loader
    except ImportError:
        from yaml import Loader
    import yaml

    def open_file(file_path):
        _, ext = os.path.splitext(str(file_path))
        if ext in (".xz", ".lzma"):
            import lzma

            return lzma.open(file_path)
        elif ext == ".gz":
            import gzip

            return gzip.open(file_path)
        else:
            return open(file_path)

    with open_file(filename) as f:
        data = yaml.load(f, Loader=Loader)

    freqs, dists, qpoints, labels, eigvec = [], [], [], [], []
    Bcell = np.array(data["reciprocal_lattice"])
    for v in data["phonon"]:
        labels.append(v.get("label", None))
        freqs.append([f["frequency"] for f in v["band"]])
        if "eigenvector" in v["band"][0]:
            eigvec.append([np.array(f["eigenvector"]) for f in v["band"]])
        qpoints.append(v["q-position"])
        dists.append(v["distance"])

    if all(x is None for x in labels):
        if "labels" in data:
            ss = np.array(data["labels"])
            labels = list(ss[0])
            for ii, f in enumerate(ss[:-1, 1] == ss[1:, 0]):
                if not f:
                    labels[-1] += r"|" + ss[ii + 1, 0]
                labels.append(ss[ii + 1, 1])
        else:
            labels = []

    segment_nqpoint = data.get("segment_nqpoint", [])
    result = (
        Bcell,
        np.array(dists),
        np.array(freqs),
        np.array(qpoints),
        segment_nqpoint,
        labels,
        np.array(eigvec),
    )
    if return_metadata:
        metadata = {
            "calculator": data.get("calculator"),
            "length_unit": data.get("length_unit"),
            "frequency_unit_conversion_factor": data.get(
                "frequency_unit_conversion_factor"
            ),
            "symbols": [pt["symbol"] for pt in data.get("points", [])],
        }
        return (*result, metadata)
    return result


def calculate_pam(
    yaml_file: str | os.PathLike | None = None,
    freq: np.ndarray | None = None,
    polar_vec: np.ndarray | None = None,
    temp: float = 0.0,
    unit_conversion_factor: float | None = None,
    calculator: str | None = None,
    frequency_scale_factor: float | None = None,
):
    """Calculate phonon angular momentum (PAM) from a YAML file or arrays.

    Parameters
    ----------
    yaml_file : str or os.PathLike, optional
        Path to the YAML file containing phonon data (e.g. ``"band.yaml"``).
    freq : np.ndarray, optional
        Phonon frequencies; shape ``(nqpts, nbnds)``. Used if ``yaml_file`` is
        ``None``.
    polar_vec : np.ndarray, optional
        Eigenvector data; shape ``(nqpts, nbnds, 3*num_atoms)`` or
        ``(nqpts, nbnds, num_atoms, 3)``. Used if ``yaml_file`` is ``None``.
    temp : float, optional
        Temperature in Kelvin (default: 0.0).
    unit_conversion_factor : float, optional
        Target Phonopy frequency unit conversion factor. When ``yaml_file``
        contains ``frequency_unit_conversion_factor`` (or defaults to THz),
        frequencies are automatically converted to match
        ``unit_conversion_factor``.
    calculator : str, optional
        Calculator interface name used to resolve the default THz factor.
    frequency_scale_factor : float, optional
        Explicit multiplicative frequency scale factor applied on top of the
        YAML frequencies (e.g. ``33.35641`` for THz -> cm⁻¹).

    Returns
    -------
    tuple or np.ndarray
        If ``yaml_file`` is provided:
        ``(Jxyz, distances, frequencies, segment_nqpoint, labels)``.
        Otherwise: ``Jxyz`` with shape ``(3, nqpts, nbnds)``.

    """
    if yaml_file is not None:
        (
            Bcell,
            distances,
            frequencies,
            qpoints,
            segment_nqpoint,
            labels,
            eigvec,
            metadata,
        ) = read_band_yaml(yaml_file, return_metadata=True)
        if eigvec.size == 0:
            raise ValueError("PHONON EIGENVECTORS MUST NOT BE EMPTY!")

        calc = calculator if calculator is not None else metadata.get("calculator")
        default_factor = get_calculator_physical_units(calc).factor
        yaml_factor = metadata.get("frequency_unit_conversion_factor")

        effective_factor = yaml_factor if yaml_factor is not None else default_factor
        if frequency_scale_factor is not None:
            frequencies = frequencies * float(frequency_scale_factor)
            effective_factor = effective_factor * float(frequency_scale_factor)
        elif unit_conversion_factor is not None:
            scale = float(unit_conversion_factor) / float(effective_factor)
            if not np.isclose(scale, 1.0, rtol=1e-6):
                frequencies = frequencies * scale
            effective_factor = float(unit_conversion_factor)

        _, _, freq_to_THz = resolve_frequency_unit(
            unit_conversion_factor=effective_factor,
            calculator=calc,
            default_factor=default_factor,
        )

        # Combine real and imaginary parts: eigvec shape is (nqpts, nbnds, natoms, 3, 2)
        E_complex = eigvec[..., 0] + 1j * eigvec[..., 1]
        Jxyz = phonon_angular_momentum(
            frequencies, E_complex, temp=temp, freq_to_THz=freq_to_THz
        )
        return Jxyz, distances, frequencies, segment_nqpoint, labels
    else:
        if freq is None or polar_vec is None:
            raise ValueError(
                "Either yaml_file or both freq and polar_vec must be provided."
            )
        _, _, freq_to_THz = resolve_frequency_unit(
            unit_conversion_factor=unit_conversion_factor,
            calculator=calculator,
        )
        Jxyz = phonon_angular_momentum(
            freq, polar_vec, temp=temp, freq_to_THz=freq_to_THz
        )
        return Jxyz


def calculate_pam_by_species(
    yaml_file: str | os.PathLike | None = None,
    freq: np.ndarray | None = None,
    polar_vec: np.ndarray | None = None,
    symbols: Sequence[str] | None = None,
    temp: float = 0.0,
    unit_conversion_factor: float | None = None,
    calculator: str | None = None,
    frequency_scale_factor: float | None = None,
    selected_species: Sequence[str] | None = None,
):
    """Calculate total and species-resolved PAM from a YAML file or arrays.

    Parameters
    ----------
    yaml_file : str or os.PathLike, optional
        Path to ``band.yaml``.
    freq, polar_vec, symbols : optional
        Direct arrays and atomic symbols when ``yaml_file`` is ``None``.
    temp : float, optional
        Temperature in Kelvin (default: 0.0).
    unit_conversion_factor : float, optional
        Target Phonopy frequency unit conversion factor.
    calculator : str, optional
        Calculator interface name.
    frequency_scale_factor : float, optional
        Explicit multiplicative scale factor on top of YAML frequencies.
    selected_species : Sequence[str], optional
        Subset of chemical symbols to retain in the returned species dict.
        When ``None``, all species present in the structure are included.

    Returns
    -------
    tuple
        If ``yaml_file`` is provided:
        ``(Jxyz_total, Jxyz_by_species, species_list, distances, frequencies,
        segment_nqpoint, labels)``.
        Otherwise: ``(Jxyz_total, Jxyz_by_species, species_list)``.

    """

    def _filter_species(
        all_species: list[str], by_species: dict[str, np.ndarray]
    ) -> tuple[list[str], dict[str, np.ndarray]]:
        if selected_species is None:
            return all_species, by_species
        requested = [s.strip() for s in selected_species if s and s.strip()]
        if not requested or (len(requested) == 1 and requested[0].lower() == "all"):
            return all_species, by_species
        missing = [s for s in requested if s not in by_species]
        if missing:
            raise ValueError(
                f"Requested species {missing} not found in structure. "
                f"Available species: {all_species}."
            )
        # Deduplicate while preserving requested order
        ordered = list(dict.fromkeys(requested))
        return ordered, {s: by_species[s] for s in ordered}

    if yaml_file is not None:
        (
            Bcell,
            distances,
            frequencies,
            qpoints,
            segment_nqpoint,
            labels,
            eigvec,
            metadata,
        ) = read_band_yaml(yaml_file, return_metadata=True)
        if eigvec.size == 0:
            raise ValueError("PHONON EIGENVECTORS MUST NOT BE EMPTY!")
        yaml_symbols = metadata.get("symbols") or []
        if not yaml_symbols:
            raise ValueError(
                "band.yaml does not contain atomic 'points' metadata required "
                "for species-resolved PAM."
            )

        calc = calculator if calculator is not None else metadata.get("calculator")
        default_factor = get_calculator_physical_units(calc).factor
        yaml_factor = metadata.get("frequency_unit_conversion_factor")

        effective_factor = yaml_factor if yaml_factor is not None else default_factor
        if frequency_scale_factor is not None:
            frequencies = frequencies * float(frequency_scale_factor)
            effective_factor = effective_factor * float(frequency_scale_factor)
        elif unit_conversion_factor is not None:
            scale = float(unit_conversion_factor) / float(effective_factor)
            if not np.isclose(scale, 1.0, rtol=1e-6):
                frequencies = frequencies * scale
            effective_factor = float(unit_conversion_factor)

        _, _, freq_to_THz = resolve_frequency_unit(
            unit_conversion_factor=effective_factor,
            calculator=calc,
            default_factor=default_factor,
        )

        E_complex = eigvec[..., 0] + 1j * eigvec[..., 1]
        Jxyz_total, all_species, Jxyz_by_species = phonon_angular_momentum_by_species(
            frequencies,
            E_complex,
            symbols=yaml_symbols,
            temp=temp,
            freq_to_THz=freq_to_THz,
        )
        species_list, Jxyz_by_species = _filter_species(all_species, Jxyz_by_species)
        return (
            Jxyz_total,
            Jxyz_by_species,
            species_list,
            distances,
            frequencies,
            segment_nqpoint,
            labels,
        )
    else:
        if freq is None or polar_vec is None or symbols is None:
            raise ValueError(
                "Either yaml_file or freq, polar_vec, and symbols must be provided."
            )
        _, _, freq_to_THz = resolve_frequency_unit(
            unit_conversion_factor=unit_conversion_factor,
            calculator=calculator,
        )
        Jxyz_total, all_species, Jxyz_by_species = phonon_angular_momentum_by_species(
            freq,
            polar_vec,
            symbols=symbols,
            temp=temp,
            freq_to_THz=freq_to_THz,
        )
        species_list, Jxyz_by_species = _filter_species(all_species, Jxyz_by_species)
        return Jxyz_total, Jxyz_by_species, species_list


def write_pam_data(
    output_file: str | os.PathLike,
    distances: np.ndarray,
    frequencies: np.ndarray,
    Jxyz: np.ndarray,
    segment_nqpoint,
    frequency_unit: str | None = None,
    species: str | None = None,
) -> None:
    """Write phonon angular momentum data to a text file.

    The file contains data organized by band with columns:
    Distance, Frequency, Jx, Jy, Jz.

    Parameters
    ----------
    output_file : str or os.PathLike
        Path to the output file.
    distances : np.ndarray
        1D array of distances along the phonon path.
    frequencies : np.ndarray
        2D array of phonon frequencies with shape ``(nqpts, nbnds)``.
    Jxyz : np.ndarray
        3D array of angular momentum components with shape ``(3, nqpts, nbnds)``.
    segment_nqpoint : list or array
        List of numbers of q-points in each segment.
    frequency_unit : str, optional
        Frequency unit label for the file header (e.g. ``"THz"`` or ``"cm⁻¹"``).
    species : str, optional
        Atomic species symbol when writing species-resolved PAM data.

    """
    freq_col = f"Frequency ({frequency_unit})" if frequency_unit else "Frequency"
    with open(output_file, "w") as f:
        f.write("# Data organized by band\n")
        if species is not None:
            f.write(f"# Species: {species}\n")
        f.write("# Each band is separated by a blank line\n")
        f.write(f"# Columns: Distance\t{freq_col}\tJx\tJy\tJz\n\n")
        _, nbnds = frequencies.shape
        for band in range(nbnds):
            f.write(f"# Band {band + 1}\n")
            data = np.column_stack(
                (
                    distances,
                    frequencies[:, band],
                    Jxyz[0, :, band],
                    Jxyz[1, :, band],
                    Jxyz[2, :, band],
                )
            )
            np.savetxt(f, data, fmt="%.8f", delimiter="\t")
            f.write("\n")


def _plot_pam_component(
    ax: Any,
    distances: np.ndarray,
    frequencies: np.ndarray,
    pam_comp: np.ndarray,
    segment_nqpoint,
    bands_to_plot,
    plt_type: str,
    cmap: str,
    norm: Any,
    s_m: Any,
    freq_tol: float | None = None,
    pam_eps: float = 1e-3,
) -> None:
    """Render one PAM Cartesian component on a band-structure Axes.

    At degenerate q-points where modes carry opposite-sign PAM (e.g. a chiral
    doublet ``-J`` and ``+J``), renders the negative contribution as an outer
    halo (blue in standard diverging colormaps) and the positive contribution
    as an inner core (red), preserving both signs, both magnitudes, and the
    degeneracy on the same colormap scale without cancelling them to zero.
    """
    from matplotlib.collections import LineCollection

    bands_arr = np.asarray(list(bands_to_plot), dtype=int)
    nqpts, nbnds = frequencies.shape

    # 1. Gray dispersion backbone
    line_width = 2.0 if plt_type == "colormap" else 0.5
    for band in bands_arr:
        start = 0
        for nseg in segment_nqpoint:
            x = distances[start : start + nseg]
            y = frequencies[start : start + nseg, band]
            ax.plot(x, y, lw=line_width, color="gray", zorder=1)
            start += nseg

    # 2. Detect degenerate groups with opposite-sign PAM
    deg_mask = np.zeros((nqpts, nbnds), dtype=bool)
    deg_points: list[tuple[int, int, float, float, float]] = []
    deg_by_qb: dict[tuple[int, int], tuple[int, float, float, float]] = {}

    if len(bands_arr) > 1 and freq_tol is not None and freq_tol > 0.0:
        sub_freqs = frequencies[:, bands_arr]
        sorted_sub = np.sort(sub_freqs, axis=1)
        cand_qs = np.flatnonzero(
            np.any(np.diff(sorted_sub, axis=1) < freq_tol, axis=1)
        )
        grp_id = 0
        for q_idx in cand_qs:
            for local_grp in degenerate_sets(sub_freqs[q_idx], cutoff=freq_tol):
                if len(local_grp) <= 1:
                    continue
                grp_bands = bands_arr[local_grp]
                vals = pam_comp[q_idx, grp_bands]
                j_pos = float(np.max(vals))
                j_neg = float(np.min(vals))
                if j_pos > pam_eps and j_neg < -pam_eps:
                    f_mean = float(np.mean(frequencies[q_idx, grp_bands]))
                    deg_mask[q_idx, grp_bands] = True
                    deg_points.append((grp_id, int(q_idx), f_mean, j_pos, j_neg))
                    if plt_type == "colormap":
                        for b in grp_bands:
                            deg_by_qb[(int(q_idx), int(b))] = (
                                grp_id,
                                f_mean,
                                j_pos,
                                j_neg,
                            )
                    grp_id += 1

    def _draw_deg_scatter(pts: list[tuple[int, int, float, float, float]]) -> None:
        if not pts:
            return
        x_deg = np.array([distances[p[1]] for p in pts], dtype=float)
        y_deg = np.array([p[2] for p in pts], dtype=float)
        jp = np.array([p[3] for p in pts], dtype=float)
        jn = np.array([p[4] for p in pts], dtype=float)
        order = np.argsort(np.maximum(jp, -jn))
        x_deg = x_deg[order]
        y_deg = y_deg[order]
        jp = jp[order]
        jn = jn[order]

        # Additive area rule: visible positive core area = 16*|J+|,
        # visible negative halo ring area = 32*|J-| (radius ratio sqrt(3) for |J+|=|J-|).
        s_core = 16.0 * np.abs(jp)
        s_halo = s_core + 32.0 * np.abs(jn)

        # Draw all halos before all cores so continuous degenerate branches form
        # an unbroken red core flanked by an unbroken blue halo.
        ax.scatter(
            x_deg,
            y_deg,
            s=s_halo,
            c=jn,
            cmap=cmap,
            norm=norm,
            edgecolors="none",
            zorder=4,
        )
        ax.scatter(
            x_deg,
            y_deg,
            s=s_core,
            c=jp,
            cmap=cmap,
            norm=norm,
            edgecolors="none",
            zorder=5,
        )

    if plt_type == "scatter":
        # Non-degenerate (or same-sign) modes sorted by |J| ascending so strong
        # chiral modes are never hidden beneath weak/zero modes.
        sub_mask = ~deg_mask[:, bands_arr]
        sub_pam = pam_comp[:, bands_arr]
        nz_mask = sub_mask & (np.abs(sub_pam) > 1e-6)
        q_idx_arr, b_pos_arr = np.nonzero(nz_mask)
        if q_idx_arr.size > 0:
            b_idx_arr = bands_arr[b_pos_arr]
            x_reg = distances[q_idx_arr]
            y_reg = frequencies[q_idx_arr, b_idx_arr]
            j_reg = pam_comp[q_idx_arr, b_idx_arr]
            order = np.argsort(np.abs(j_reg))
            ax.scatter(
                x_reg[order],
                y_reg[order],
                s=np.abs(j_reg[order]) * 20.0,
                c=j_reg[order],
                cmap=cmap,
                norm=norm,
                edgecolors="none",
                zorder=3,
            )
        _draw_deg_scatter(deg_points)

    elif plt_type == "colormap":
        deg_halo_segs: list[list[list[float]]] = []
        deg_halo_vals: list[float] = []
        deg_core_segs: list[list[list[float]]] = []
        deg_core_vals: list[float] = []
        emitted_deg_pairs: set[tuple[int, int]] = set()
        covered_grp_ids: set[int] = set()

        for band in bands_arr:
            start = 0
            for nseg in segment_nqpoint:
                reg_segs: list[list[list[float]]] = []
                reg_vals: list[float] = []
                for k in range(nseg - 1):
                    q0 = start + k
                    q1 = start + k + 1
                    d0 = deg_by_qb.get((q0, int(band)))
                    d1 = deg_by_qb.get((q1, int(band)))
                    if d0 is not None and d1 is not None:
                        pair_key = (d0[0], d1[0])
                        if pair_key not in emitted_deg_pairs:
                            emitted_deg_pairs.add(pair_key)
                            covered_grp_ids.add(d0[0])
                            covered_grp_ids.add(d1[0])
                            seg = [[distances[q0], d0[1]], [distances[q1], d1[1]]]
                            deg_halo_segs.append(seg)
                            deg_halo_vals.append(0.5 * (d0[3] + d1[3]))
                            deg_core_segs.append(seg)
                            deg_core_vals.append(0.5 * (d0[2] + d1[2]))
                    else:
                        reg_segs.append(
                            [
                                [distances[q0], frequencies[q0, band]],
                                [distances[q1], frequencies[q1, band]],
                            ]
                        )
                        reg_vals.append(
                            0.5 * (pam_comp[q0, band] + pam_comp[q1, band])
                        )

                if reg_segs:
                    lc = LineCollection(
                        reg_segs,
                        colors=[s_m.to_rgba(ww) for ww in reg_vals],
                        linewidths=2.0,
                        alpha=0.8,
                        zorder=2,
                    )
                    ax.add_collection(lc)
                start += nseg

        if deg_halo_segs:
            jn_arr = np.abs(np.asarray(deg_halo_vals, dtype=float))
            jp_arr = np.abs(np.asarray(deg_core_vals, dtype=float))
            lw_halo = 2.0 + 2.6 * np.clip(jn_arr, 0.0, 1.0)
            lw_core = 1.0 + 1.0 * np.clip(jp_arr, 0.0, 1.0)
            lc_halo = LineCollection(
                deg_halo_segs,
                colors=[s_m.to_rgba(ww) for ww in deg_halo_vals],
                linewidths=lw_halo,
                capstyle="round",
                joinstyle="round",
                zorder=4,
            )
            lc_core = LineCollection(
                deg_core_segs,
                colors=[s_m.to_rgba(ww) for ww in deg_core_vals],
                linewidths=lw_core,
                capstyle="round",
                joinstyle="round",
                zorder=5,
            )
            ax.add_collection(lc_halo)
            ax.add_collection(lc_core)

        # Isolated point degeneracies (e.g. at Gamma, A, K, H) that are not
        # part of a continuous degenerate segment.
        isolated_pts = [p for p in deg_points if p[0] not in covered_grp_ids]
        _draw_deg_scatter(isolated_pts)


def plot_pam_bands_from_data(
    Jxyz: np.ndarray,
    distances: np.ndarray,
    frequencies: np.ndarray,
    segment_nqpoint: list,
    labels: list | None = None,
    direction: str = "x",
    plt_type: str = "scatter",
    normalization: str = "per_direction",
    ax: Any = None,
    figsize: tuple | None = None,
    cmap: str = "seismic",
    ylabel: str | None = None,
    unit_conversion_factor: float | None = None,
    calculator: str | None = None,
    species: str | None = None,
    degeneracy_tolerance: float | None = 1e-3,
):
    """Plot phonon angular momentum (PAM) projection on band structure.

    Parameters
    ----------
    Jxyz : np.ndarray
        3D array of angular momentum components; shape ``(3, nqpts, nbnds)``.
    distances : np.ndarray
        1D array of distances along the phonon path.
    frequencies : np.ndarray
        2D array of phonon frequencies; shape ``(nqpts, nbnds)``.
    segment_nqpoint : list
        List of q-point counts per segment.
    labels : list, optional
        High-symmetry point labels for x-axis ticks.
    direction : str, optional
        Direction to plot: ``'x'``, ``'y'``, or ``'z'`` (default: ``'x'``).
    plt_type : str, optional
        Plot type: ``'scatter'`` (default) or ``'colormap'``.
    normalization : str, optional
        Color normalization method: ``'per_direction'`` (default) or ``'all'``.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure and axes are created.
    figsize : tuple, optional
        Figure size when creating a new figure.
    cmap : str, optional
        Matplotlib colormap name (default: ``'seismic'``).
    ylabel : str, optional
        Custom y-axis label. When None, inferred from
        ``unit_conversion_factor`` (e.g. ``"Frequency (THz)"``,
        ``r"Frequency (cm$^{-1}$)"``, or ``"Frequency"``).
    unit_conversion_factor : float, optional
        Phonopy frequency unit conversion factor used to build the default
        y-axis label.
    calculator : str, optional
        Calculator interface name used when resolving ``unit_conversion_factor``.
    degeneracy_tolerance : float or None, optional
        Frequency difference threshold in THz below which overlapping modes
        carrying opposite-sign PAM are rendered with a positive inner core and
        negative outer halo (default: ``1e-3`` THz). Set to ``None`` or ``0``
        to disable.

    Returns
    -------
    tuple
        ``(fig, ax, color_mapper)``

    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    dir_to_idx = {"x": 0, "y": 1, "z": 2}
    if direction not in dir_to_idx:
        raise ValueError(f"Direction must be one of 'x', 'y', 'z', got {direction}")

    comp = dir_to_idx[direction]

    if ax is None:
        if figsize is None:
            figsize = (8, 6)
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    _, inferred_ylabel, to_thz = resolve_frequency_unit(
        unit_conversion_factor=unit_conversion_factor,
        calculator=calculator,
    )
    freq_tol = (
        float(degeneracy_tolerance) / to_thz
        if degeneracy_tolerance is not None and degeneracy_tolerance > 0.0
        else None
    )

    norm = mpl.colors.Normalize(vmin=-1, vmax=1)
    s_m = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    s_m.set_array([])

    _plot_pam_component(
        ax=ax,
        distances=distances,
        frequencies=frequencies,
        pam_comp=Jxyz[comp],
        segment_nqpoint=segment_nqpoint,
        bands_to_plot=range(frequencies.shape[1]),
        plt_type=plt_type,
        cmap=cmap,
        norm=norm,
        s_m=s_m,
        freq_tol=freq_tol,
    )

    for bnd in np.cumsum(segment_nqpoint)[:-1]:
        ax.axvline(x=distances[int(bnd)], ls="--", color="gray", alpha=0.8, lw=0.5)

    ax.axhline(y=0, ls="-", lw=0.5, color="k", alpha=0.6)
    ax.grid(True, ls="--", lw=0.5, color="gray", alpha=0.5)
    ax.set_xlim(distances.min(), distances.max())

    tick_indices = np.r_[[0], np.cumsum(segment_nqpoint) - 1]
    ax.set_xticks(distances[tick_indices])
    if labels:
        ax.set_xticklabels(labels)

    if ylabel is None:
        ylabel = inferred_ylabel
    ax.set_ylabel(ylabel)
    if species is not None:
        ax.set_title(f"J{direction} ({species}) Band Structure")
    else:
        ax.set_title(f"J{direction} Band Structure")

    return fig, ax, s_m


def plot_pam_data(
    distances: np.ndarray,
    frequencies: np.ndarray,
    Jxyz: np.ndarray,
    segment_nqpoint,
    labels=None,
    direction: str = "a",
    plt_type: str = "scatter",
    normalization: str = "per_direction",
    layout: str = "v",
    figsize=None,
    ax=None,
    band_index: int | None = None,
    cmap: str = "seismic",
    ylabel: str | None = None,
    unit_conversion_factor: float | None = None,
    calculator: str | None = None,
    species: str | None = None,
    fmin: float | None = None,
    fmax: float | None = None,
    degeneracy_tolerance: float | None = 1e-3,
):
    """Plot phonon angular momentum (PAM) along the phonon dispersion.

    Parameters
    ----------
    distances : np.ndarray
        1D array of distances along the phonon path.
    frequencies : np.ndarray
        2D array of phonon frequencies; shape ``(nqpts, nbnds)``.
    Jxyz : np.ndarray
        3D array of angular momentum components; shape ``(3, nqpts, nbnds)``.
    segment_nqpoint : list or array
        List of q-point counts per segment.
    labels : list, optional
        High-symmetry point labels for x-axis ticks.
    direction : str, optional
        ``'a'`` to plot all three components, or ``'x'``, ``'y'``, ``'z'`` for
        a single component (default: ``'a'``).
    plt_type : str, optional
        Plot type: ``'scatter'`` (default) or ``'colormap'``.
    normalization : str, optional
        Color normalization method: ``'per_direction'`` (default) or ``'all'``.
    layout : str, optional
        Layout of subplots: ``'v'`` (vertical, default) or ``'h'`` (horizontal).
    figsize : tuple, optional
        Figure size; if None, defaults are chosen based on layout.
    ax : matplotlib.axes.Axes, optional
        Unused placeholder kept for API compatibility.
    band_index : int, optional
        If provided, only the specified band index is plotted.
    cmap : str, optional
        Matplotlib colormap name (default: ``'seismic'``).
    ylabel : str, optional
        Custom y-axis label. When None, inferred from
        ``unit_conversion_factor``.
    unit_conversion_factor : float, optional
        Phonopy frequency unit conversion factor used to infer the default
        y-axis label.
    calculator : str, optional
        Calculator interface name used when resolving ``unit_conversion_factor``.
    degeneracy_tolerance : float or None, optional
        Frequency difference threshold in THz below which overlapping modes
        carrying opposite-sign PAM are rendered with a positive inner core and
        negative outer halo (default: ``1e-3`` THz). Set to ``None`` or ``0``
        to disable.

    Returns
    -------
    matplotlib.figure.Figure
        The figure object containing the plot.

    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    _, inferred_ylabel, to_thz = resolve_frequency_unit(
        unit_conversion_factor=unit_conversion_factor,
        calculator=calculator,
    )
    if ylabel is None:
        ylabel = inferred_ylabel
    freq_tol = (
        float(degeneracy_tolerance) / to_thz
        if degeneracy_tolerance is not None and degeneracy_tolerance > 0.0
        else None
    )

    nsub = 3 if direction == "a" else 1
    if figsize is None:
        figsize = (
            (6.4, 9.0)
            if layout == "v" and nsub == 3
            else (6.4, 4.8)
            if nsub == 1
            else (12.0, 4.8)
        )

    if layout == "v":
        fig, axes = plt.subplots(nsub, 1, figsize=figsize, dpi=300)
    else:
        fig, axes = plt.subplots(1, nsub, figsize=figsize, dpi=300)
    if nsub == 1:
        axes = [axes]
    else:
        axes = list(axes)

    norm = mpl.colors.Normalize(vmin=-1, vmax=1)
    bands_to_plot = (
        [band_index] if band_index is not None else range(frequencies.shape[1])
    )
    for i, ax_cur in enumerate(axes):
        comp = i if direction == "a" else "xyz".index(direction)
        s_m = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        s_m.set_array([Jxyz[comp]])

        _plot_pam_component(
            ax=ax_cur,
            distances=distances,
            frequencies=frequencies,
            pam_comp=Jxyz[comp],
            segment_nqpoint=segment_nqpoint,
            bands_to_plot=bands_to_plot,
            plt_type=plt_type,
            cmap=cmap,
            norm=norm,
            s_m=s_m,
            freq_tol=freq_tol,
        )

        for bnd in np.cumsum(segment_nqpoint)[:-1]:
            ax_cur.axvline(
                x=distances[int(bnd)], ls="--", color="gray", alpha=0.8, lw=0.5
            )

        ax_cur.axhline(y=0, ls="-", lw=0.5, color="k", alpha=0.6)
        ax_cur.grid(True, ls="--", lw=0.5, color="gray", alpha=0.5)
        ax_cur.set_xlim(distances.min(), distances.max())

        segment_nqpoint_np = np.array(segment_nqpoint)
        tick_indices = np.r_[[0], np.cumsum(segment_nqpoint_np) - 1]
        ax_cur.set_xticks(distances[tick_indices])
        if labels:
            ax_cur.set_xticklabels(labels)

        ax_cur.set_ylabel(ylabel)
        if fmin is not None or fmax is not None:
            cur_ymin, cur_ymax = ax_cur.get_ylim()
            ax_cur.set_ylim(
                fmin if fmin is not None else cur_ymin,
                fmax if fmax is not None else cur_ymax,
            )

        divider = make_axes_locatable(ax_cur)
        cax = divider.append_axes(
            "right" if layout == "v" else "top",
            size="2%" if layout == "v" else "4%",
            pad=0.04 if layout == "v" else 0.03,
        )

        cbar = plt.colorbar(
            s_m,
            cax=cax,
            extend="both",
            shrink=0.5,
            orientation="vertical" if layout == "v" else "horizontal",
        )
        cbar.ax.tick_params(which="both", labelsize="small")

        axis_name = "xyz"[comp]
        if species is not None:
            cbar_label = rf"$J_{{{axis_name}}}^{{\mathrm{{{species}}}}}\,/\,\hbar$"
        else:
            cbar_label = rf"$J_{{{axis_name}}}\,/\,\hbar$"

        if layout == "h":
            cbar.ax.xaxis.set_ticks_position("top")
            cbar.ax.xaxis.set_label_position("top")
            cbar.ax.set_xlabel(cbar_label)
        else:
            cbar.ax.text(
                1.60,
                1.02,
                cbar_label,
                ha="left",
                va="bottom",
                fontweight="bold",
                transform=cbar.ax.transAxes,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.5, lw=0.5),
            )

    if species is not None:
        fig.suptitle(
            f"Phonon Angular Momentum — {species}",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout(pad=1.0, rect=(0.0, 0.0, 1.0, 0.97))
    else:
        plt.tight_layout(pad=1.0)
    return fig
