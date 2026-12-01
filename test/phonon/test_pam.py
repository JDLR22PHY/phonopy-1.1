# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Phonon Angular Momentum (PAM), PAMDOS, and dynamic frequency units."""

from __future__ import annotations

import os
import pathlib
import tempfile

import matplotlib
import numpy as np
import pytest
import yaml

from phonopy import Phonopy
from phonopy.cui.phonopy_argparse import PhonopyMockArgs
from phonopy.cui.phonopy_script import main
from phonopy.cui.settings import PhonopyConfParser
from phonopy.phonon.pam import (
    calculate_pam,
    calculate_pam_by_species,
    phonon_angular_momentum,
    phonon_angular_momentum_by_species,
    read_band_yaml,
    resolve_frequency_unit,
    resolve_frequency_unit_from_scale,
)
from phonopy.physical_units import get_calculator_physical_units, get_physical_units

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NACL_YAML = REPO_ROOT / "test" / "phonopy_params_NaCl-fd.yaml.xz"


def test_resolve_frequency_unit_known_and_custom():
    """Verify automatic resolution of THz, cm^-1, eV, meV, and custom factors."""
    pu = get_physical_units()
    vasp_thz = get_calculator_physical_units("vasp").factor
    qe_thz = get_calculator_physical_units("qe").factor

    unit, label, to_thz = resolve_frequency_unit(vasp_thz, calculator="vasp")
    assert unit == "THz"
    assert label == "Frequency (THz)"
    assert np.isclose(to_thz, 1.0)

    unit, label, to_thz = resolve_frequency_unit(
        vasp_thz * pu.THzToCm, calculator="vasp"
    )
    assert unit == "cm⁻¹"
    assert label == r"Frequency (cm$^{-1}$)"
    assert np.isclose(to_thz, 1.0 / pu.THzToCm)

    unit, label, to_thz = resolve_frequency_unit(
        vasp_thz * pu.THzToEv, calculator="vasp"
    )
    assert unit == "eV"
    assert label == "Frequency (eV)"
    assert np.isclose(to_thz, 1.0 / pu.THzToEv)

    unit, label, to_thz = resolve_frequency_unit(
        vasp_thz * pu.THzToEv * 1000.0, calculator="vasp"
    )
    assert unit == "meV"
    assert label == "Frequency (meV)"
    assert np.isclose(to_thz, 1.0 / (pu.THzToEv * 1000.0))

    # QE calculator in cm^-1
    unit, label, to_thz = resolve_frequency_unit(qe_thz * pu.THzToCm, calculator="qe")
    assert unit == "cm⁻¹"
    assert label == r"Frequency (cm$^{-1}$)"
    assert np.isclose(to_thz, 1.0 / pu.THzToCm)

    # Custom factor falls back to generic "Frequency"
    unit, label, to_thz = resolve_frequency_unit(vasp_thz * 2.5, calculator="vasp")
    assert unit == ""
    assert label == "Frequency"
    assert np.isclose(to_thz, 1.0 / 2.5)

    # Scale-based resolution (e.g. post-processing THz -> cm^-1)
    unit, label, to_thz = resolve_frequency_unit_from_scale(
        scale_factor=pu.THzToCm,
        base_unit_conversion_factor=vasp_thz,
        calculator="vasp",
    )
    assert unit == "cm⁻¹"
    assert label == r"Frequency (cm$^{-1}$)"
    assert np.isclose(to_thz, 1.0 / pu.THzToCm)


def test_phonon_angular_momentum_units_and_stability():
    """PAM is invariant under frequency unit conversion and safe at freq <= 0."""
    pu = get_physical_units()

    # Right- and left-circularly polarized modes in xy plane: e = (1, +-i, 0) / sqrt(2)
    # shape = (nqpts=1, nbnds=3, natoms=1, 3)
    e_plus = np.array([1.0, 1.0j, 0.0]) / np.sqrt(2.0)
    e_minus = np.array([1.0, -1.0j, 0.0]) / np.sqrt(2.0)
    e_zero = np.array([0.0, 0.0, 1.0])
    polar_vec = np.array([[e_plus, e_minus, e_zero]])  # (1, 3, 3) -> 1 atom

    freqs_thz = np.array([[5.0, 0.0, -0.5]])
    freqs_cm = freqs_thz * pu.THzToCm
    freqs_mev = freqs_thz * pu.THzToEv * 1000.0

    # At T=0, nbose = 0.5 and l_z = Im(e_x* e_y - e_x e_y*) = +-1.0 -> J_z = +-0.5 hbar
    J_t0 = phonon_angular_momentum(freqs_thz, polar_vec, temp=0.0)
    assert J_t0.shape == (3, 1, 3)
    np.testing.assert_allclose(J_t0[2, 0, :], [0.5, -0.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(J_t0[:2], 0.0, atol=1e-12)

    # At T=300 K, THz, cm^-1, and meV inputs give identical PAM when freq_to_THz is set
    J_thz = phonon_angular_momentum(freqs_thz, polar_vec, temp=300.0, freq_to_THz=1.0)
    J_cm = phonon_angular_momentum(
        freqs_cm, polar_vec, temp=300.0, freq_to_THz=1.0 / pu.THzToCm
    )
    J_mev = phonon_angular_momentum(
        freqs_mev, polar_vec, temp=300.0, freq_to_THz=1.0 / (pu.THzToEv * 1000.0)
    )
    assert np.all(np.isfinite(J_thz))
    np.testing.assert_allclose(J_thz, J_cm, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(J_thz, J_mev, rtol=1e-12, atol=1e-12)
    assert J_thz[2, 0, 0] > J_t0[2, 0, 0]


def test_phonon_angular_momentum_degenerate_subspaces_gauge_invariance():
    """Diagonalizing M_alpha in degenerate subspaces yields gauge-invariant PAM."""
    pu = get_physical_units()

    # 2-fold degenerate linearly polarized basis in xy + 1 non-degenerate z mode
    e_x = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    e_y = np.array([0.0, 1.0, 0.0], dtype=np.complex128)
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    E_linear = np.array([[e_x, e_y, e_z]])  # (1, 3, 3)

    freqs_thz = np.array([[4.0, 4.0 + 1e-6, 7.0]])
    freqs_cm = freqs_thz * pu.THzToCm

    # Without degenerate-subspace diagonalization, linear basis gives J_z = 0
    J_no_deg = phonon_angular_momentum(
        freqs_thz, E_linear, temp=0.0, degeneracy_tolerance=None
    )
    np.testing.assert_allclose(J_no_deg, 0.0, atol=1e-12)

    # With degenerate-subspace diagonalization, M_z eigenvalues are [-1, +1] -> J_z = [-0.5, +0.5]
    J_deg = phonon_angular_momentum(freqs_thz, E_linear, temp=0.0)
    np.testing.assert_allclose(J_deg[2, 0, :], [-0.5, 0.5, 0.0], atol=1e-12)
    np.testing.assert_allclose(J_deg[:2, 0, :], 0.0, atol=1e-12)

    # Apply an arbitrary unitary rotation inside the 2D degenerate subspace
    theta = 0.73
    phi = 1.29
    U = np.array(
        [
            [np.cos(theta), np.exp(1j * phi) * np.sin(theta)],
            [-np.exp(-1j * phi) * np.sin(theta), np.cos(theta)],
        ],
        dtype=np.complex128,
    )
    E_rot = E_linear.copy()
    E_rot[0, :2, :] = U @ E_linear[0, :2, :]

    J_rot_t0 = phonon_angular_momentum(freqs_thz, E_rot, temp=0.0)
    np.testing.assert_allclose(J_rot_t0, J_deg, atol=1e-12)

    # Gauge invariance also holds at T = 300 K and in cm^-1 units
    J_lin_300 = phonon_angular_momentum(freqs_thz, E_linear, temp=300.0)
    J_rot_300_cm = phonon_angular_momentum(
        freqs_cm, E_rot, temp=300.0, freq_to_THz=1.0 / pu.THzToCm
    )
    np.testing.assert_allclose(J_rot_300_cm, J_lin_300, rtol=1e-12, atol=1e-12)

    # 3-fold degenerate subspace: M_x, M_y, M_z each have eigenvalues [-1, 0, +1] -> [-0.5, 0, +0.5]
    freqs_3deg = np.array([[3.0, 3.0, 3.0]])
    rng = np.random.default_rng(42)
    A = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    Q, _ = np.linalg.qr(A)
    E_3rot = Q[None, :, :]  # (1, 3, 3)
    J_3deg = phonon_angular_momentum(freqs_3deg, E_3rot, temp=0.0)
    for axis in range(3):
        np.testing.assert_allclose(J_3deg[axis, 0, :], [-0.5, 0.0, 0.5], atol=1e-12)


@pytest.mark.parametrize("use_tetrahedron_method", [True, False])
def test_pam_dos_dynamic_units_and_invariance(
    ph_nacl_nofcsym: Phonopy,
    use_tetrahedron_method: bool,
    tmp_path: pathlib.Path,
):
    """PAMDOS adapts labels/headers dynamically and preserves integrated DOS across units."""
    pu = get_physical_units()
    vasp_thz = get_calculator_physical_units("vasp").factor
    vasp_cm = vasp_thz * pu.THzToCm

    sigma = None if use_tetrahedron_method else 0.2

    # Run in THz (default)
    ph_nacl_nofcsym.unit_conversion_factor = vasp_thz
    ph_nacl_nofcsym.run_mesh([5, 5, 5], is_mesh_symmetry=False, with_eigenvectors=True)
    pam_thz = ph_nacl_nofcsym.run_pam_dos(
        sigma=sigma,
        use_tetrahedron_method=use_tetrahedron_method,
        temperature=300.0,
    )
    assert pam_thz.frequency_unit == "THz"
    assert pam_thz.frequency_label == "Frequency (THz)"
    f_thz, pos_thz, neg_thz = pam_thz.get_pam_dos()
    assert pos_thz is not None and neg_thz is not None
    assert pos_thz.shape == (3, len(f_thz))
    assert neg_thz.shape == (3, len(f_thz))
    assert np.all(np.isfinite(pos_thz)) and np.all(np.isfinite(neg_thz))

    # Write THz dat & integration file
    dat_thz = tmp_path / "pam_dos_thz.dat"
    pam_thz.write_pam_dos(filename=str(dat_thz))
    header_thz = dat_thz.read_text().splitlines()[0]
    assert "THz" in header_thz
    assert "cm⁻¹" not in header_thz

    # Plot THz and check axis label + custom override
    plt_mod = ph_nacl_nofcsym.plot_pam_dos()
    assert plt_mod.gca().get_xlabel() == "Frequency (THz)"
    plt.close("all")

    plt_mod = ph_nacl_nofcsym.plot_pam_dos(xlabel="Custom Freq")
    assert plt_mod.gca().get_xlabel() == "Custom Freq"
    plt.close("all")

    # Run in cm^-1
    ph_nacl_nofcsym.unit_conversion_factor = vasp_cm
    ph_nacl_nofcsym.run_mesh([5, 5, 5], is_mesh_symmetry=False, with_eigenvectors=True)
    sigma_cm = None if use_tetrahedron_method else sigma * pu.THzToCm
    pam_cm = ph_nacl_nofcsym.run_pam_dos(
        sigma=sigma_cm,
        use_tetrahedron_method=use_tetrahedron_method,
        temperature=300.0,
    )
    assert pam_cm.frequency_unit == "cm⁻¹"
    assert pam_cm.frequency_label == r"Frequency (cm$^{-1}$)"
    f_cm, pos_cm, neg_cm = pam_cm.get_pam_dos()
    assert pos_cm is not None and neg_cm is not None

    # Frequencies scale by THzToCm; DOS density scales by 1/THzToCm
    np.testing.assert_allclose(f_cm, f_thz * pu.THzToCm, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pos_cm, pos_thz / pu.THzToCm, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(neg_cm, neg_thz / pu.THzToCm, rtol=1e-4, atol=1e-6)

    dat_cm = tmp_path / "pam_dos_cm.dat"
    pam_cm.write_pam_dos(filename=str(dat_cm))
    header_cm = dat_cm.read_text().splitlines()[0]
    assert "cm⁻¹" in header_cm

    # Integration output works on NumPy 2 and writes active unit
    int_file = tmp_path / "int_pamdos_results.dat"
    pam_cm.save_integration_results(filename=str(int_file))
    int_text = int_file.read_text()
    assert "cm⁻¹" in int_text

    plt_mod = ph_nacl_nofcsym.plot_pam_dos()
    assert plt_mod.gca().get_xlabel() == r"Frequency (cm$^{-1}$)"
    plt.close("all")

    # Reset factor so shared fixture stays clean
    ph_nacl_nofcsym.unit_conversion_factor = vasp_thz


def test_band_yaml_pam_roundtrip_auto_conversion(
    ph_nacl_nofcsym: Phonopy,
    tmp_path: pathlib.Path,
):
    """band.yaml stores frequency_unit_conversion_factor and PAM auto-converts THz <-> cm^-1."""
    pu = get_physical_units()
    vasp_thz = get_calculator_physical_units("vasp").factor
    vasp_cm = vasp_thz * pu.THzToCm

    ph_nacl_nofcsym.unit_conversion_factor = vasp_thz
    ph_nacl_nofcsym.run_band_structure(
        [[[0.0, 0.0, 0.0], [0.5, 0.0, 0.5]]],
        with_eigenvectors=True,
        labels=["G", "X"],
    )
    band_yaml_thz = tmp_path / "band_thz.yaml"
    ph_nacl_nofcsym.write_yaml_band_structure(
        filename=band_yaml_thz,
        comment={"frequency_unit_conversion_factor": float(vasp_thz)},
    )

    # Confirm metadata written and parsed
    _, _, _, _, _, _, _, meta = read_band_yaml(
        str(band_yaml_thz), return_metadata=True
    )
    assert np.isclose(meta["frequency_unit_conversion_factor"], vasp_thz)

    # Calculate PAM in THz
    J_thz, _, freqs_thz, _, _ = calculate_pam(
        str(band_yaml_thz),
        temp=300.0,
        unit_conversion_factor=vasp_thz,
        calculator="vasp",
    )

    # Calculate PAM from the SAME THz band.yaml but requesting cm^-1
    J_cm, _, freqs_cm, _, _ = calculate_pam(
        str(band_yaml_thz),
        temp=300.0,
        unit_conversion_factor=vasp_cm,
        calculator="vasp",
    )
    np.testing.assert_allclose(freqs_cm, freqs_thz * pu.THzToCm, rtol=1e-6)
    # Physical PAM values must match identically!
    np.testing.assert_allclose(J_cm, J_thz, rtol=1e-10, atol=1e-10)

    # Check plot_pam_from_yaml dynamic y-axis labels
    ph_nacl_nofcsym.unit_conversion_factor = vasp_cm
    fig_pam = ph_nacl_nofcsym.plot_pam_from_yaml(str(band_yaml_thz), temperature=300.0)
    assert fig_pam.axes[0].get_ylabel() == r"Frequency (cm$^{-1}$)"
    plt.close("all")

    # Check combined band + PAMDOS plot uses dynamic frequency label
    ph_nacl_nofcsym.run_mesh([5, 5, 5], is_mesh_symmetry=False, with_eigenvectors=True)
    ph_nacl_nofcsym.run_pam_dos(use_tetrahedron_method=False, sigma=5.0)
    fig_comb = ph_nacl_nofcsym.plot_band_structure_and_pam_dos(
        yaml_file=str(band_yaml_thz),
        temperature=300.0,
    )
    fig_obj = fig_comb.gcf() if hasattr(fig_comb, "gcf") else fig_comb
    assert fig_obj.axes[0].get_ylabel() == r"Frequency (cm$^{-1}$)"
    plt.close("all")

    ph_nacl_nofcsym.unit_conversion_factor = vasp_thz


def test_cui_pam_does_not_disable_symmetry_globally():
    """Standard mesh run keeps mesh symmetry enabled; --pamdos disables it only when active."""
    args_normal = PhonopyMockArgs(mesh_numbers="5 5 5")
    conf_normal = PhonopyConfParser(args=args_normal)
    assert conf_normal.settings.is_mesh_symmetry is True
    assert conf_normal.settings.pamdos is False

    args_pam = PhonopyMockArgs(mesh_numbers="5 5 5", pamdos=True)
    conf_pam = PhonopyConfParser(args=args_pam)
    assert conf_pam.settings.pamdos is True
    assert conf_pam.settings.is_mesh_symmetry is False
    assert conf_pam.settings.is_eigenvectors is True


@pytest.mark.skipif(not NACL_YAML.exists(), reason="NaCl test data not found")
def test_cui_pamdos_and_pam_bands_cli_units():
    """End-to-end CUI test for --pamdos (without -p) and --pam-bands with --factor."""
    pu = get_physical_units()
    vasp_cm = get_calculator_physical_units("vasp").factor * pu.THzToCm

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            # 1. --pamdos with --int-pamdos in cm^-1 WITHOUT -p (verifies no UnboundLocalError)
            args = PhonopyMockArgs(
                filename=[NACL_YAML],
                mesh_numbers="5 5 5",
                pamdos=True,
                int_pamdos=True,
                frequency_conversion_factor=vasp_cm,
                log_level=0,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(args=args, load_phonopy_yaml=True)
            assert excinfo.value.code == 0

            pam_dat = pathlib.Path("pam_dos.dat")
            int_dat = pathlib.Path("int_pamdos_results.dat")
            assert pam_dat.exists()
            assert int_dat.exists()
            assert "cm⁻¹" in pam_dat.read_text().splitlines()[0]
            assert "cm⁻¹" in int_dat.read_text()

            # 2. Generate band.yaml in THz, then run --pam-bands in cm^-1 with -p -s
            args_band = PhonopyMockArgs(
                filename=[NACL_YAML],
                band_paths="0 0 0 0.5 0 0.5",
                band_points=11,
                is_eigenvectors=True,
                log_level=0,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(args=args_band, load_phonopy_yaml=True)
            assert excinfo.value.code == 0

            band_yaml_path = pathlib.Path("band.yaml")
            assert band_yaml_path.exists()
            band_meta = yaml.safe_load(band_yaml_path.read_text())
            assert "frequency_unit_conversion_factor" in band_meta

            args_pam_bands = PhonopyMockArgs(
                filename=[NACL_YAML],
                pam_bands=True,
                is_graph_plot=True,
                is_graph_save=True,
                frequency_conversion_factor=vasp_cm,
                log_level=0,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(args=args_pam_bands, load_phonopy_yaml=True)
            assert excinfo.value.code == 0

            pam_bands_dat = pathlib.Path("pam_data.txt")
            assert pam_bands_dat.exists()
            header_block = "\n".join(pam_bands_dat.read_text().splitlines()[:5])
            assert "cm⁻¹" in header_block
            assert pathlib.Path("pam.png").exists()
            plt.close("all")
        finally:
            os.chdir(original_cwd)


def test_pam_by_species_opposing_rotations_and_degeneracy():
    """Species-resolved PAM resolves opposing species signs and satisfies exact sum rule."""
    # Two atoms [A, B]: atom A rotates positively (weight 0.7), atom B negatively (weight 0.3)
    # Normalization: 0.7 + 0.3 = 1.0 -> l_z(A) = +0.7, l_z(B) = -0.3, l_z(total) = +0.4
    # At T=0 (nbose=0.5): J_z(A) = +0.35, J_z(B) = -0.15, J_z(total) = +0.20
    e_mode0 = np.array(
        [
            [np.sqrt(0.7 / 2.0), 1j * np.sqrt(0.7 / 2.0), 0.0],  # Atom A (+)
            [np.sqrt(0.3 / 2.0), -1j * np.sqrt(0.3 / 2.0), 0.0],  # Atom B (-)
        ],
        dtype=np.complex128,
    )
    # Two degenerate modes in xy plane across atoms A & B with arbitrary linear basis
    e_deg1 = np.array([[np.sqrt(0.6), 0.0, 0.0], [np.sqrt(0.4), 0.0, 0.0]], dtype=np.complex128)
    e_deg2 = np.array([[0.0, np.sqrt(0.6), 0.0], [0.0, np.sqrt(0.4), 0.0]], dtype=np.complex128)
    polar_vec = np.array([[e_mode0, e_deg1, e_deg2]])  # (1, 3, 2, 3)
    freqs = np.array([[5.0, 8.0, 8.0 + 1e-6]])

    J_tot, species, J_sp = phonon_angular_momentum_by_species(
        freqs, polar_vec, symbols=["A", "B"], temp=0.0
    )
    assert species == ["A", "B"]

    # Mode 0: opposing species contributions, A wins (+0.35 vs -0.15 -> +0.20)
    np.testing.assert_allclose(J_sp["A"][2, 0, 0], 0.35, atol=1e-12)
    np.testing.assert_allclose(J_sp["B"][2, 0, 0], -0.15, atol=1e-12)
    np.testing.assert_allclose(J_tot[2, 0, 0], 0.20, atol=1e-12)

    # Exact sum rule across ALL axes and ALL bands (including degenerate subspace!)
    np.testing.assert_allclose(J_sp["A"] + J_sp["B"], J_tot, atol=1e-12)

    # Total matches phonon_angular_momentum exactly
    J_ref = phonon_angular_momentum(freqs, polar_vec, temp=0.0)
    np.testing.assert_allclose(J_tot, J_ref, atol=1e-12)

    # In degenerate subspace (bands 1, 2): M_z eigenstates have l_z = -1, +1 -> A gets 60%, B gets 40%
    np.testing.assert_allclose(J_sp["A"][2, 0, 1:], [-0.3, 0.3], atol=1e-12)
    np.testing.assert_allclose(J_sp["B"][2, 0, 1:], [-0.2, 0.2], atol=1e-12)

    # Selected species validation
    _, J_only_a, sp_a = calculate_pam_by_species(
        freq=freqs, polar_vec=polar_vec, symbols=["A", "B"], selected_species=["A"]
    )
    assert sp_a == ["A"]
    assert list(J_only_a.keys()) == ["A"]

    with pytest.raises(ValueError, match="not found in structure"):
        calculate_pam_by_species(
            freq=freqs, polar_vec=polar_vec, symbols=["A", "B"], selected_species=["Z"]
        )


@pytest.mark.skipif(not NACL_YAML.exists(), reason="NaCl test data not found")
def test_cui_pam_bands_by_species_end_to_end():
    """End-to-end CUI test for --pam-bands --pam-species and --pam-select-species."""
    pu = get_physical_units()
    vasp_cm = get_calculator_physical_units("vasp").factor * pu.THzToCm

    def _load_cols(path: pathlib.Path) -> np.ndarray:
        rows = []
        for line in path.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            rows.append([float(x) for x in s.split()])
        return np.array(rows)

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            # Generate band.yaml
            args_band = PhonopyMockArgs(
                filename=[NACL_YAML],
                band_paths="0 0 0 0.5 0 0.5",
                band_points=11,
                is_eigenvectors=True,
                log_level=0,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(args=args_band, load_phonopy_yaml=True)
            assert excinfo.value.code == 0

            # 1. All species via --pam-bands --pam-species
            args_all = PhonopyMockArgs(
                filename=[NACL_YAML],
                pam_bands=True,
                pam_species=True,
                is_graph_plot=True,
                is_graph_save=True,
                frequency_conversion_factor=vasp_cm,
                log_level=0,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(args=args_all, load_phonopy_yaml=True)
            assert excinfo.value.code == 0

            for fname in (
                "pam_data.txt",
                "pam_data_Na.txt",
                "pam_data_Cl.txt",
                "pam.png",
                "pam_Na.png",
                "pam_Cl.png",
            ):
                assert pathlib.Path(fname).exists(), f"Missing {fname}"

            na_head = "\n".join(pathlib.Path("pam_data_Na.txt").read_text().splitlines()[:5])
            assert "# Species: Na" in na_head
            assert "cm⁻¹" in na_head

            # Verify sum rule from written text files: J(Na) + J(Cl) == J(total)
            tot_arr = _load_cols(pathlib.Path("pam_data.txt"))
            na_arr = _load_cols(pathlib.Path("pam_data_Na.txt"))
            cl_arr = _load_cols(pathlib.Path("pam_data_Cl.txt"))
            np.testing.assert_allclose(na_arr[:, 2:] + cl_arr[:, 2:], tot_arr[:, 2:], atol=1e-6)

            # 2. Filtered species via --pam-select-species Na
            for fname in ("pam_data_Na.txt", "pam_data_Cl.txt", "pam_Na.png", "pam_Cl.png"):
                pathlib.Path(fname).unlink()

            args_sel = PhonopyMockArgs(
                filename=[NACL_YAML],
                pam_bands=True,
                pam_select_species="Na",
                is_graph_plot=True,
                is_graph_save=True,
                frequency_conversion_factor=vasp_cm,
                log_level=0,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(args=args_sel, load_phonopy_yaml=True)
            assert excinfo.value.code == 0

            assert pathlib.Path("pam_data_Na.txt").exists()
            assert pathlib.Path("pam_Na.png").exists()
            assert not pathlib.Path("pam_data_Cl.txt").exists()
            assert not pathlib.Path("pam_Cl.png").exists()
            plt.close("all")
        finally:
            os.chdir(original_cwd)


@pytest.mark.parametrize("use_tetrahedron_method", [True, False])
def test_pam_dos_threshold_mean_pam_and_plot(
    ph_nacl_nofcsym: Phonopy,
    use_tetrahedron_method: bool,
    tmp_path: pathlib.Path,
):
    """Verify state counting on |l_alpha| > threshold, mean_pam, and colormap/linewidth plot."""
    sigma = None if use_tetrahedron_method else 0.25
    ph_nacl_nofcsym.run_mesh([5, 5, 5], is_mesh_symmetry=False, with_eigenvectors=True)

    # State-count DOS uses intrinsic l_alpha > threshold, so T=0 and T=300 give IDENTICAL DOS,
    # while mean_pam reflects the thermal J_alpha(T) magnitude per state.
    c_t0 = ph_nacl_nofcsym.run_pam_dos(
        sigma=sigma,
        use_tetrahedron_method=use_tetrahedron_method,
        temperature=0.0,
        threshold=0.05,
    )
    c_t300 = ph_nacl_nofcsym.run_pam_dos(
        sigma=sigma,
        use_tetrahedron_method=use_tetrahedron_method,
        temperature=300.0,
        threshold=0.05,
    )
    assert c_t0.dos_positive is not None and c_t300.dos_positive is not None
    assert c_t0.dos_negative is not None and c_t300.dos_negative is not None
    assert c_t0.mean_pam_positive is not None and c_t300.mean_pam_positive is not None
    np.testing.assert_allclose(c_t0.dos_positive, c_t300.dos_positive, atol=1e-12)
    np.testing.assert_allclose(c_t0.dos_negative, c_t300.dos_negative, atol=1e-12)
    assert np.all(np.isfinite(c_t0.mean_pam_positive))
    assert np.all(np.isfinite(c_t300.mean_pam_positive))

    # Higher threshold reduces or maintains counted states
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    c_high = ph_nacl_nofcsym.run_pam_dos(
        sigma=sigma,
        use_tetrahedron_method=use_tetrahedron_method,
        temperature=0.0,
        threshold=0.3,
    )
    assert c_high.dos_positive is not None
    assert np.all(
        trapezoid(c_high.dos_positive, c_high.frequency_points, axis=-1)
        <= trapezoid(c_t0.dos_positive, c_t0.frequency_points, axis=-1) + 1e-6
    )

    # Plot creates 3 main axes + 3 colorbar axes (no thickness legend)
    plt_mod = ph_nacl_nofcsym.plot_pam_dos(pam_cmap="coolwarm")
    fig = plt_mod.gcf()
    assert len(fig.axes) == 6  # 3 DOS panels + 3 colorbars
    assert fig.axes[0].get_legend() is None
    plt.close("all")

    # Check metadata written to pam_dos.dat and int_pamdos_results.dat
    dat_file = tmp_path / "pam_dos.dat"
    c_t300.write_pam_dos(str(dat_file))
    assert "Threshold:" in "\n".join(dat_file.read_text().splitlines()[:3])

    int_file = tmp_path / "int_pamdos_results.dat"
    c_t300.save_integration_results(str(int_file))
    int_txt = int_file.read_text()
    assert "states/cell" in int_txt
    assert "Bose-Einstein Occupied" in int_txt


def test_plot_pam_degenerate_core_halo_rendering():
    """Opposite-sign degenerate modes render as negative outer halo + positive inner core."""
    from matplotlib.collections import LineCollection, PathCollection

    from phonopy.phonon.pam import plot_pam_bands_from_data, plot_pam_data

    # 5 q-points, 3 bands:
    # - q=0: isolated symmetric doublet (bands 0,1 at f=5.0 THz with Jz=[-0.5, +0.5])
    # - q=1: non-degenerate (bands split)
    # - q=2,3,4: continuous degenerate branch (bands 0,1 at f=6.0 THz with Jz=[-0.2, +0.6])
    # - band 2: non-degenerate at f=10.0 THz with Jz=+0.4 everywhere
    distances = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    frequencies = np.array(
        [
            [5.0, 5.0, 10.0],
            [4.5, 5.5, 10.0],
            [6.0, 6.0, 10.0],
            [6.0, 6.0, 10.0],
            [6.0, 6.0, 10.0],
        ],
        dtype=float,
    )
    Jxyz = np.zeros((3, 5, 3), dtype=float)
    Jxyz[2, 0, :] = [-0.5, 0.5, 0.4]
    Jxyz[2, 1, :] = [-0.3, 0.3, 0.4]
    Jxyz[2, 2:, 0] = -0.2
    Jxyz[2, 2:, 1] = 0.6
    Jxyz[2, 2:, 2] = 0.4

    # 1. Scatter mode via plot_pam_bands_from_data
    fig, ax, _ = plot_pam_bands_from_data(
        Jxyz,
        distances,
        frequencies,
        segment_nqpoint=[5],
        labels=["G", "A"],
        direction="z",
        plt_type="scatter",
        cmap="coolwarm",
    )
    scatters = [c for c in ax.collections if isinstance(c, PathCollection)]
    by_zorder = {c.get_zorder(): c for c in scatters}
    assert {3, 4, 5}.issubset(by_zorder.keys())

    # 4 degenerate q-points (q=0, 2, 3, 4) -> 4 halos (zorder=4) and 4 cores (zorder=5)
    halo_col = by_zorder[4]
    core_col = by_zorder[5]
    assert len(halo_col.get_offsets()) == 4
    assert len(core_col.get_offsets()) == 4
    assert np.all(halo_col.get_array() < 0.0)
    assert np.all(core_col.get_array() > 0.0)
    assert np.all(halo_col.get_sizes() > core_col.get_sizes())
    np.testing.assert_allclose(
        halo_col.get_offsets(), core_col.get_offsets(), atol=1e-12
    )
    # Regular points: 5 points on band 2 + 2 split points at q=1 = 7
    assert len(by_zorder[3].get_offsets()) == 7
    plt.close(fig)

    # 2. Colormap mode via plot_pam_data
    fig_cm = plot_pam_data(
        distances,
        frequencies,
        Jxyz,
        segment_nqpoint=[5],
        labels=["G", "A"],
        direction="z",
        plt_type="colormap",
        cmap="coolwarm",
    )
    ax_cm = fig_cm.axes[0]
    lcs = [c for c in ax_cm.collections if isinstance(c, LineCollection)]
    lc_by_z = {c.get_zorder(): c for c in lcs}
    assert 4 in lc_by_z and 5 in lc_by_z
    # Continuous degenerate branch covers segments (2->3) and (3->4)
    assert len(lc_by_z[4].get_segments()) == 2
    assert len(lc_by_z[5].get_segments()) == 2
    assert np.all(lc_by_z[4].get_linewidths() > lc_by_z[5].get_linewidths())
    # Isolated degenerate point at q=0 gets halo+core scatter markers
    cm_scatters = {
        c.get_zorder(): c
        for c in ax_cm.collections
        if isinstance(c, PathCollection)
    }
    assert 4 in cm_scatters and 5 in cm_scatters
    assert len(cm_scatters[4].get_offsets()) == 1
    assert len(cm_scatters[5].get_offsets()) == 1
    plt.close(fig_cm)

    # 3. Disabling degeneracy_tolerance removes halo+core collections
    fig_off, ax_off, _ = plot_pam_bands_from_data(
        Jxyz,
        distances,
        frequencies,
        segment_nqpoint=[5],
        direction="z",
        plt_type="scatter",
        degeneracy_tolerance=None,
    )
    off_zorders = {
        c.get_zorder()
        for c in ax_off.collections
        if isinstance(c, PathCollection)
    }
    assert off_zorders == {3}
    plt.close(fig_off)


@pytest.mark.parametrize("use_tetrahedron_method", [True, False])
def test_pam_dos_by_species_tetrahedron_and_smearing(
    ph_nacl_nofcsym: Phonopy,
    use_tetrahedron_method: bool,
    tmp_path: pathlib.Path,
):
    """Species-resolved PAMDOS (Option B) matches total, respects PDOS bounds, and plots."""
    sigma = None if use_tetrahedron_method else 0.25
    ph_nacl_nofcsym.run_mesh([5, 5, 5], is_mesh_symmetry=False, with_eigenvectors=True)

    # 1. Verify return_species_weights sum rule and |l_s| <= w_s
    assert ph_nacl_nofcsym.mesh is not None
    eig_qbn = ph_nacl_nofcsym.mesh.eigenvectors.transpose(0, 2, 1)
    _, sp_names, j_sp, w_sp = phonon_angular_momentum_by_species(
        ph_nacl_nofcsym.mesh.frequencies,
        eig_qbn,
        symbols=ph_nacl_nofcsym.mesh.primitive.symbols,
        temp=0.0,
        return_species_weights=True,
    )
    assert sp_names == ["Na", "Cl"]
    np.testing.assert_allclose(w_sp["Na"] + w_sp["Cl"], 1.0, atol=1e-12)
    for sym in sp_names:
        assert np.all(np.abs(2.0 * j_sp[sym]) <= w_sp[sym] + 1e-10)

    # 2. Total PAMDOS with by_species=True must match by_species=False identically
    pam_tot = ph_nacl_nofcsym.run_pam_dos(
        sigma=sigma,
        use_tetrahedron_method=use_tetrahedron_method,
        temperature=0.0,
        threshold=0.01,
        by_species=False,
    )
    pam_sp = ph_nacl_nofcsym.run_pam_dos(
        sigma=sigma,
        use_tetrahedron_method=use_tetrahedron_method,
        temperature=0.0,
        threshold=0.01,
        by_species=True,
    )
    assert pam_tot.dos_positive is not None and pam_sp.dos_positive is not None
    assert pam_tot.dos_negative is not None and pam_sp.dos_negative is not None
    np.testing.assert_allclose(pam_sp.dos_positive, pam_tot.dos_positive, atol=1e-12)
    np.testing.assert_allclose(pam_sp.dos_negative, pam_tot.dos_negative, atol=1e-12)

    assert pam_sp.species_list == ["Na", "Cl"]
    assert pam_sp.dos_positive_by_species is not None
    assert pam_sp.dos_negative_by_species is not None
    assert pam_sp.mean_pam_positive_by_species is not None
    assert pam_sp.mean_pam_negative_by_species is not None

    # Each species' integrated positive + negative chiral PDOS <= 3 * n_atoms_of_species (= 3.0 for NaCl)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    for sym in ("Na", "Cl"):
        dp = pam_sp.dos_positive_by_species[sym]
        dn = pam_sp.dos_negative_by_species[sym]
        assert dp.shape == pam_sp.dos_positive.shape
        assert np.all(dp >= -1e-12) and np.all(dn >= -1e-12)
        tot_int = trapezoid(dp + dn, pam_sp.frequency_points, axis=-1)
        assert np.all(tot_int <= 3.0 + 0.05)

    # 3. Export per-species data & integration results
    int_file = tmp_path / "int_pamdos_results.dat"
    pam_sp.save_integration_results(filename=str(int_file))
    int_txt = int_file.read_text()
    assert "Species: Na" in int_txt
    assert "Species: Cl" in int_txt

    written = ph_nacl_nofcsym.write_pam_dos_by_species(prefix=str(tmp_path / "pam_dos"))
    assert len(written) == 2
    for sym in ("Na", "Cl"):
        p = tmp_path / f"pam_dos_{sym}.dat"
        assert p.exists()
        assert f"# Species: {sym}" in p.read_text()

    # 4. Individual species plot and comparative VESTA overlay plot
    plt_na = ph_nacl_nofcsym.plot_pam_dos(pam_cmap="coolwarm", species="Na")
    assert len(plt_na.gcf().axes) == 6
    plt.close("all")

    plt_cmp = ph_nacl_nofcsym.plot_pam_dos_species()
    assert len(plt_cmp.gcf().axes) == 3
    assert plt_cmp.gcf().axes[0].get_legend() is not None
    plt.close("all")

    # 5. Unknown species raises ValueError
    with pytest.raises(ValueError, match="not found in structure"):
        ph_nacl_nofcsym.run_pam_dos(
            sigma=sigma,
            use_tetrahedron_method=use_tetrahedron_method,
            selected_species=["Au"],
        )


@pytest.mark.skipif(not NACL_YAML.exists(), reason="NaCl test data not found")
def test_cui_pamdos_by_species_end_to_end():
    """End-to-end CUI test for --pamdos --pam-species and --pam-select-species."""
    pu = get_physical_units()
    vasp_cm = get_calculator_physical_units("vasp").factor * pu.THzToCm

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
            args_all = PhonopyMockArgs(
                filename=[NACL_YAML],
                mesh_numbers="5 5 5",
                pamdos=True,
                pam_species=True,
                int_pamdos=True,
                pam_threshold=0.01,
                is_graph_plot=True,
                is_graph_save=True,
                frequency_conversion_factor=vasp_cm,
                log_level=0,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(args=args_all, load_phonopy_yaml=True)
            assert excinfo.value.code == 0

            for fname in (
                "pam_dos.dat",
                "pam_dos_Na.dat",
                "pam_dos_Cl.dat",
                "pam_dos.pdf",
                "pam_dos_species.pdf",
                "pam_dos_Na.pdf",
                "pam_dos_Cl.pdf",
                "int_pamdos_results.dat",
            ):
                assert pathlib.Path(fname).exists(), f"Missing {fname}"
            assert "Species: Na" in pathlib.Path("int_pamdos_results.dat").read_text()
            assert "Species: Cl" in pathlib.Path("int_pamdos_results.dat").read_text()

            # Test --pam-select-species Na
            for fname in (
                "pam_dos_Na.dat",
                "pam_dos_Cl.dat",
                "pam_dos_Na.pdf",
                "pam_dos_Cl.pdf",
                "pam_dos_species.pdf",
            ):
                pathlib.Path(fname).unlink()

            args_sel = PhonopyMockArgs(
                filename=[NACL_YAML],
                mesh_numbers="5 5 5",
                pamdos=True,
                pam_select_species="Na",
                pam_threshold=0.01,
                is_graph_plot=True,
                is_graph_save=True,
                frequency_conversion_factor=vasp_cm,
                log_level=0,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(args=args_sel, load_phonopy_yaml=True)
            assert excinfo.value.code == 0

            assert pathlib.Path("pam_dos_Na.dat").exists()
            assert pathlib.Path("pam_dos_Na.pdf").exists()
            assert pathlib.Path("pam_dos_species.pdf").exists()
            assert not pathlib.Path("pam_dos_Cl.dat").exists()
            assert not pathlib.Path("pam_dos_Cl.pdf").exists()
            plt.close("all")
        finally:
            os.chdir(original_cwd)
