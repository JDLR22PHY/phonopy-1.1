# SPDX-License-Identifier: BSD-3-Clause
"""Tests for atomic-species-projected phonon band structures (--species-bands)."""

from __future__ import annotations

import os
import pathlib
import tempfile

import matplotlib
import numpy as np
import pytest

from phonopy import Phonopy
from phonopy.cui.phonopy_argparse import PhonopyMockArgs
from phonopy.cui.phonopy_script import main
from phonopy.cui.settings import PhonopyConfParser
from phonopy.phonon.species_bands import (
    DEFAULT_VESTA_COLORS,
    calculate_species_bands,
    calculate_species_weights,
    read_vesta_colors,
)
from phonopy.physical_units import get_calculator_physical_units, get_physical_units

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
NACL_YAML = REPO_ROOT / "test" / "phonopy_params_NaCl-fd.yaml.xz"


def test_calculate_species_weights_normalization_and_grouping():
    """Species weights group identical elements and sum to 1 per mode."""
    # 3 atoms: [V, Si, Si], 1 qpt, 2 bands
    # Band 0: pure V displacement along x
    # Band 1: 25% V, 75% Si (split equally between the two Si atoms)
    eig = np.zeros((1, 2, 3, 3), dtype=np.complex128)
    eig[0, 0, 0, 0] = 1.0
    eig[0, 1, 0, 0] = 0.5
    eig[0, 1, 1, 1] = np.sqrt(0.375) * 1j
    eig[0, 1, 2, 2] = np.sqrt(0.375)

    species, weights = calculate_species_weights(eig, ["V", "Si", "Si"])
    assert species == ["V", "Si"]
    assert weights.shape == (1, 2, 2)
    np.testing.assert_allclose(weights[0, 0], [1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(weights[0, 1], [0.25, 0.75], atol=1e-12)
    np.testing.assert_allclose(np.sum(weights, axis=-1), 1.0, atol=1e-12)


def test_read_vesta_colors_default_and_custom(tmp_path: pathlib.Path):
    """Default VESTA table is built-in and can be overridden by a custom file."""
    default_colors = read_vesta_colors(None)
    assert "V" in default_colors and "Si" in default_colors
    assert default_colors["V"] == DEFAULT_VESTA_COLORS["V"]

    custom = tmp_path / "custom_colors.ini"
    custom.write_text("23  V  1.35  1.88  0.580  0.10  0.20  0.30\n")
    overridden = read_vesta_colors(custom)
    assert overridden["V"] == (0.10, 0.20, 0.30)
    assert overridden["Si"] == DEFAULT_VESTA_COLORS["Si"]


@pytest.mark.parametrize("method", ["mixed", "scatter"])
def test_species_bands_api_roundtrip_and_dynamic_units(
    ph_nacl_nofcsym: Phonopy,
    method: str,
    tmp_path: pathlib.Path,
):
    """Species bands auto-convert THz <-> cm^-1 and set dynamic y-axis labels."""
    pu = get_physical_units()
    vasp_thz = get_calculator_physical_units("vasp").factor
    vasp_cm = vasp_thz * pu.THzToCm

    ph_nacl_nofcsym.unit_conversion_factor = vasp_thz
    ph_nacl_nofcsym.run_band_structure(
        [[[0.0, 0.0, 0.0], [0.5, 0.0, 0.5]]],
        with_eigenvectors=True,
        labels=["G", "X"],
    )
    band_yaml = tmp_path / "band.yaml"
    ph_nacl_nofcsym.write_yaml_band_structure(
        filename=band_yaml,
        comment={"frequency_unit_conversion_factor": float(vasp_thz)},
    )

    # THz run
    species, w_thz, _, f_thz, _, _, _, _ = calculate_species_bands(
        band_yaml, unit_conversion_factor=vasp_thz, calculator="vasp"
    )
    assert species == ["Na", "Cl"]
    np.testing.assert_allclose(np.sum(w_thz, axis=-1), 1.0, atol=1e-6)

    # Convert to cm^-1 via Phonopy API
    ph_nacl_nofcsym.unit_conversion_factor = vasp_cm
    out_txt = tmp_path / "species_bands_data.txt"
    _, w_cm, _, f_cm, _, _ = ph_nacl_nofcsym.write_species_bands_from_yaml(
        yaml_file=band_yaml,
        output_file=out_txt,
    )
    np.testing.assert_allclose(f_cm, f_thz * pu.THzToCm, rtol=1e-6)
    np.testing.assert_allclose(w_cm, w_thz, atol=1e-12)
    header = "\n".join(out_txt.read_text().splitlines()[:4])
    assert "Frequency (cm⁻¹)" in header
    assert "Na\tCl" in header

    fig = ph_nacl_nofcsym.plot_species_bands_from_yaml(
        yaml_file=band_yaml,
        method=method,
    )
    assert fig.axes[0].get_ylabel() == r"Frequency (cm$^{-1}$)"
    plt.close("all")

    ph_nacl_nofcsym.unit_conversion_factor = vasp_thz


def test_cui_species_bands_settings():
    """--species-bands sets run_mode='species_bands' without affecting normal runs."""
    args_normal = PhonopyMockArgs(mesh_numbers="5 5 5")
    conf_normal = PhonopyConfParser(args=args_normal)
    assert conf_normal.settings.species_bands is False
    assert conf_normal.settings.species_method == "mixed"

    args_sp = PhonopyMockArgs(
        species_bands=True,
        species_method="scatter",
        species_colors="my_colors.ini",
    )
    conf_sp = PhonopyConfParser(args=args_sp)
    assert conf_sp.settings.species_bands is True
    assert conf_sp.settings.run_mode == "species_bands"
    assert conf_sp.settings.species_method == "scatter"
    assert conf_sp.settings.species_colors == "my_colors.ini"


@pytest.mark.skipif(not NACL_YAML.exists(), reason="NaCl test data not found")
def test_cui_species_bands_cli_end_to_end():
    """End-to-end CUI test for phonopy --species-bands --factor ... -p -s."""
    pu = get_physical_units()
    vasp_cm = get_calculator_physical_units("vasp").factor * pu.THzToCm

    with tempfile.TemporaryDirectory() as temp_dir:
        original_cwd = pathlib.Path.cwd()
        os.chdir(temp_dir)
        try:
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

            args_sp = PhonopyMockArgs(
                filename=[NACL_YAML],
                species_bands=True,
                species_method="mixed",
                is_graph_plot=True,
                is_graph_save=True,
                frequency_conversion_factor=vasp_cm,
                log_level=0,
            )
            with pytest.raises(SystemExit) as excinfo:
                main(args=args_sp, load_phonopy_yaml=True)
            assert excinfo.value.code == 0

            dat = pathlib.Path("species_bands_data.txt")
            png = pathlib.Path("species_bands.png")
            assert dat.exists()
            assert png.exists()
            assert "Frequency (cm⁻¹)" in "\n".join(dat.read_text().splitlines()[:4])
            plt.close("all")
        finally:
            os.chdir(original_cwd)
