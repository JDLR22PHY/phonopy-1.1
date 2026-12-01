# SPDX-License-Identifier: BSD-3-Clause
"""Calculation of density of states."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

from phonopy.phonon.mesh import Mesh
from phonopy.phonon.pam import (
    phonon_angular_momentum,
    phonon_angular_momentum_by_species,
    resolve_frequency_unit,
)
from phonopy.phonon.spectrum import TetrahedronDOSAccumulator
from phonopy.physical_units import get_physical_units


class TotalDosDict(TypedDict):
    """Return type of Phonopy.get_total_dos_dict."""

    frequency_points: NDArray[np.double]
    total_dos: NDArray[np.double]


class ProjectedDosDict(TypedDict):
    """Return type of Phonopy.get_projected_dos_dict."""

    frequency_points: NDArray[np.double]
    projected_dos: NDArray[np.double] | None


class NormalDistribution:
    """Class to represent normal distribution."""

    def __init__(self, sigma: float) -> None:
        """Init method."""
        self._sigma = sigma

    def calc(self, x: NDArray[np.double]) -> NDArray[np.double]:
        """Return normal distribution."""
        return (
            1.0
            / np.sqrt(2 * np.pi)
            / self._sigma
            * np.exp(-(x**2) / 2.0 / self._sigma**2)
        )


class CauchyDistribution:
    """Class to represent Cauchy distribution."""

    def __init__(self, gamma: float) -> None:
        """Init method."""
        self._gamma = gamma

    def calc(self, x: NDArray[np.double]) -> NDArray[np.double]:
        """Return Cauchy distribution."""
        return self._gamma / np.pi / (x**2 + self._gamma**2)


class Dos:
    """Base class to calculate density of states."""

    def __init__(
        self,
        mesh_object: Mesh,
        sigma: float | None = None,
        use_tetrahedron_method: bool = False,
        smearing_function: Literal["Normal", "Cauchy"] = "Normal",
        lang: Literal["C", "Rust"] = "Rust",
    ) -> None:
        """Init method.

        Parameters
        ----------
        mesh_object : Mesh
            Mesh object. IterMesh object cannot be used currently since
            pre-computed frequencies and weights are used.
        sigma : float, optional
            Sigma for smearing method. When set, the smearing method is
            used regardless of ``use_tetrahedron_method``.
        smearing_function : {"Normal", "Cauchy"}, optional
            Distribution used by the smearing method.  "Normal" is a normal
            distribution and "Cauchy" is a Cauchy (Lorentzian) distribution.
            Default is "Normal".
        lang : {"C", "Rust"}, optional
            Backend selector for the tetrahedron-method kernels.  Default
            is "C".

        """
        self._mesh_object = mesh_object
        self._frequencies = mesh_object.frequencies
        self._weights = mesh_object.weights
        # A given sigma selects the smearing method; the tetrahedron
        # method applies only without sigma.
        self._use_tetrahedron_method = use_tetrahedron_method and sigma is None
        self._frequency_points: NDArray[np.double]
        self._smearing_function: NormalDistribution | CauchyDistribution
        self._sigma = sigma
        self._lang: Literal["C", "Rust"] = lang

        if self._use_tetrahedron_method:
            self.set_draw_area()
        else:
            sigma_value = self.set_draw_area()
            self._sigma = sigma_value
            if smearing_function == "Cauchy":
                self._smearing_function = CauchyDistribution(sigma_value)
            else:
                self._smearing_function = NormalDistribution(sigma_value)

    @property
    def frequency_points(self) -> NDArray[np.double]:
        """Return frequency points."""
        return self._frequency_points

    def set_draw_area(
        self,
        freq_min: float | None = None,
        freq_max: float | None = None,
        freq_pitch: float | None = None,
    ) -> float:
        """Set frequency points."""
        f_min = self._frequencies.min()
        f_max = self._frequencies.max()

        sigma = self._sigma
        if sigma is None:
            sigma = (f_max - f_min) / 100.0

        if freq_min is None:
            f_min -= sigma * 10
        else:
            f_min = freq_min

        if freq_max is None:
            f_max += sigma * 10
        else:
            f_max = freq_max

        if freq_pitch is None:
            f_delta = (f_max - f_min) / 200.0
        else:
            f_delta = freq_pitch
        self._frequency_points = np.arange(
            f_min, f_max + f_delta * 0.1, f_delta, dtype="double"
        )

        return sigma


class TotalDos(Dos):
    """Class to calculate total DOS."""

    def __init__(
        self,
        mesh_object: Mesh,
        sigma: float | None = None,
        use_tetrahedron_method: bool = False,
        smearing_function: Literal["Normal", "Cauchy"] = "Normal",
        lang: Literal["C", "Rust"] = "Rust",
    ) -> None:
        """Init method."""
        super().__init__(
            mesh_object,
            sigma=sigma,
            use_tetrahedron_method=use_tetrahedron_method,
            smearing_function=smearing_function,
            lang=lang,
        )
        self._dos: NDArray[np.double] | None = None
        self._freq_Debye: float | None = None
        self._Debye_fit_coef = None

    def run(self) -> None:
        """Calculate total DOS."""
        if self._use_tetrahedron_method:
            self._run_tetrahedron_method_dos()
        else:
            self._dos = np.array(
                [self._get_density_of_states_at_freq(f) for f in self._frequency_points]
            )

    @property
    def dos(self) -> NDArray[np.double] | None:
        """Return total DOS."""
        return self._dos

    @property
    def debye_frequency(self) -> float | None:
        """Return a kind of Debye frequency."""
        return self._freq_Debye

    def run_debye_frequency(self, freq_max_fit: float | None = None) -> None:
        """Calculate a kind of Debye frequency."""
        try:
            from scipy.optimize import curve_fit
        except ImportError as exc:
            raise ModuleNotFoundError("You need to install python-scipy.") from exc

        if self._dos is None:
            raise RuntimeError("Run total DOS calculation first.")

        num_atoms = len(self._mesh_object.primitive)

        def Debye_dos(freq, a):
            return a * freq**2

        freq_min = self._frequency_points.min()
        freq_max = self._frequency_points.max()

        if freq_max_fit is None:
            N_fit = int(len(self._frequency_points) / 4.0)  # Hard coded
        else:
            N_fit = int(
                freq_max_fit / (freq_max - freq_min) * len(self._frequency_points)
            )
        popt, pcov = curve_fit(
            Debye_dos, self._frequency_points[0:N_fit], self._dos[0:N_fit]
        )
        a2 = popt[0]
        self._freq_Debye = (3 * 3 * num_atoms / a2) ** (1.0 / 3)
        self._Debye_fit_coef = a2

    def plot(
        self,
        ax,
        xlabel: str | None = None,
        ylabel: str | None = None,
        draw_grid: bool = True,
        flip_xy: bool = False,
    ) -> None:
        """Plot total DOS."""
        if self._dos is None:
            raise RuntimeError("Run total DOS calculation first.")

        if flip_xy:
            _xlabel = "Density of states"
            _ylabel = "Frequency"
        else:
            _xlabel = "Frequency"
            _ylabel = "Density of states"

        if xlabel is not None:
            _xlabel = xlabel
        if ylabel is not None:
            _ylabel = ylabel

        plot_total_dos(
            ax,
            self._frequency_points,
            self._dos,
            freq_Debye=self._freq_Debye,
            Debye_fit_coef=self._Debye_fit_coef,
            xlabel=_xlabel,
            ylabel=_ylabel,
            draw_grid=draw_grid,
            flip_xy=flip_xy,
        )

    def write(self, filename: str | os.PathLike = "total_dos.dat") -> None:
        """Write total DOS to total_dos.dat."""
        if self._dos is None:
            raise RuntimeError("Run total DOS calculation first.")

        if self._use_tetrahedron_method:
            comment = "Tetrahedron method"
        else:
            comment = "Sigma = %f" % self._sigma

        write_total_dos(
            self._frequency_points, self._dos, comment=comment, filename=filename
        )

    def _run_tetrahedron_method_dos(self) -> None:
        res = TetrahedronDOSAccumulator(
            self._mesh_object.frequencies,
            self._mesh_object.bz_grid,
            ir_grid_points=self._mesh_object.ir_grid_points,
            ir_grid_weights=self._mesh_object.weights,
            ir_grid_map=self._mesh_object.grid_mapping_table,
            sampling_points=self._frequency_points,
            lang=self._lang,
        ).result
        # res.density shape: (1, n_sampling, 1) for plain DOS.
        self._dos = res.density[0, :, 0]

    def _get_density_of_states_at_freq(self, f: float) -> np.double:
        return np.sum(
            np.dot(self._weights, self._smearing_function.calc(self._frequencies - f))
        ) / np.sum(self._weights)


class ProjectedDos(Dos):
    """Class to calculate projected DOS.

    Attributes
    ----------
    projected_dos : ndarray
        Projected DOS.
        shape=(pdos, frequency_points), dtype="double"
        The first dimension depends on init argument of `xyz_projection`.
        With it True, the length is the number of atoms times 3, otherwise
        the number of atoms.

    """

    def __init__(
        self,
        mesh_object: Mesh,
        sigma: float | None = None,
        use_tetrahedron_method: bool = False,
        direction: Sequence[float] | NDArray[np.double] | None = None,
        xyz_projection: bool = False,
        smearing_function: Literal["Normal", "Cauchy"] = "Normal",
        lang: Literal["C", "Rust"] = "Rust",
    ) -> None:
        """Init method."""
        super().__init__(
            mesh_object,
            sigma=sigma,
            use_tetrahedron_method=use_tetrahedron_method,
            smearing_function=smearing_function,
            lang=lang,
        )
        eigvecs = self._mesh_object.eigenvectors
        if eigvecs is None:
            raise ValueError("Mesh object does not have eigenvectors.")
        self._projected_dos = None

        if xyz_projection:
            self._eigvecs2 = np.abs(eigvecs) ** 2
        else:
            n_ir, n_comp, n_mode = eigvecs.shape
            # Split the component axis [x1,y1,z1,x2,y2,z2,...] into (atom, xyz).
            ev = eigvecs.reshape(n_ir, n_comp // 3, 3, n_mode)
            if direction is None:
                self._eigvecs2 = (np.abs(ev) ** 2).sum(axis=2)
            else:
                d = np.asarray(direction, dtype="double")
                d = d / np.linalg.norm(d)
                # Project each atom's xyz amplitude onto the direction (sum over
                # the xyz axis j), then square.
                proj = np.einsum("iajm,j->iam", ev, d)
                self._eigvecs2 = np.abs(proj) ** 2

        weights = self._mesh_object.primitive.mixture_weights
        if weights is not None:
            # Per-atom non-merge site-mixture concentration weight x_a scales
            # each atom's PDOS linearly: |sqrt(x_a) e|^2 = x_a |e|^2. The xyz
            # projection has 3 rows per atom.
            row_weights = np.repeat(weights, 3) if xyz_projection else weights
            self._eigvecs2 = self._eigvecs2 * row_weights[None, :, None]

    @property
    def projected_dos(self) -> NDArray[np.double] | None:
        """Return projected DOS."""
        return self._projected_dos

    def run(self) -> None:
        """Calculate projected DOS."""
        if self._use_tetrahedron_method:
            self._run_tetrahedron_method_dos()
        else:
            if self._frequency_points is None:
                raise RuntimeError("Run projected DOS calculation first.")
            self._run_smearing_method()

    def plot(
        self,
        ax,
        indices: Sequence[Sequence[int]] | None,
        legend: Sequence[str] | None = None,
        legend_prop: dict | None = None,
        legend_frameon: bool = True,
        xlabel: str | None = None,
        ylabel: str | None = None,
        draw_grid: bool = True,
        flip_xy: bool = False,
    ) -> None:
        """Plot projected DOS."""
        if self._projected_dos is None:
            raise RuntimeError("Run projected DOS calculation first.")

        if flip_xy:
            _xlabel = "Partial density of states"
            _ylabel = "Frequency"
        else:
            _xlabel = "Frequency"
            _ylabel = "Partial density of states"

        if xlabel is not None:
            _xlabel = xlabel
        if ylabel is not None:
            _ylabel = ylabel

        plot_projected_dos(
            ax,
            self._frequency_points,
            self._projected_dos,
            indices=indices,
            legend=legend,
            legend_prop=legend_prop,
            legend_frameon=legend_frameon,
            xlabel=_xlabel,
            ylabel=_ylabel,
            draw_grid=draw_grid,
            flip_xy=flip_xy,
        )

    def write(self, filename: str | os.PathLike = "projected_dos.dat") -> None:
        """Write projected DOS to projected_dos.dat."""
        if self._frequency_points is None or self._projected_dos is None:
            raise RuntimeError("Run projected DOS calculation first.")

        if self._use_tetrahedron_method:
            comment = "Tetrahedron method"
        else:
            comment = "Sigma = %f" % self._sigma

        write_projected_dos(
            self._frequency_points,
            self._projected_dos,
            comment=comment,
            filename=filename,
        )

    def _run_smearing_method(self) -> None:
        assert self._frequency_points is not None
        num_pdos = self._eigvecs2.shape[1]
        num_freqs = len(self._frequency_points)
        self._projected_dos = np.zeros((num_pdos, num_freqs), dtype="double")
        weights = self._weights / float(np.sum(self._weights))
        for i, freq in enumerate(self._frequency_points):
            amplitudes = self._smearing_function.calc(self._frequencies - freq)
            for j in range(self._projected_dos.shape[0]):
                self._projected_dos[j, i] = np.dot(
                    weights, self._eigvecs2[:, j, :] * amplitudes
                ).sum()

    def _run_tetrahedron_method_dos(self) -> None:
        # Projections cannot be copied over a star, so the mesh has to hold
        # every grid point.
        num_grid_points = int(np.prod(self._mesh_object.mesh_numbers))
        if not np.array_equal(
            self._mesh_object.ir_grid_points, np.arange(num_grid_points)
        ):
            raise RuntimeError("Mesh has to be run with is_mesh_symmetry=False.")
        # eigvecs2 shape: (n_grid, num_pdos, n_band) -> (1, n_grid, n_band,
        # num_pdos) for TetrahedronDOSAccumulator.
        mode_property = self._eigvecs2.transpose(0, 2, 1)[None]
        res = TetrahedronDOSAccumulator(
            self._mesh_object.frequencies,
            self._mesh_object.bz_grid,
            mode_property=mode_property,
            sampling_points=self._frequency_points,
            lang=self._lang,
        ).result
        # res.density shape: (1, n_sampling, num_pdos) -> (num_pdos, n_sampling).
        self._projected_dos = res.density[0].T


def write_total_dos(
    frequency_points: NDArray[np.double],
    total_dos: NDArray[np.double],
    comment: str | None = None,
    filename: str | os.PathLike = "total_dos.dat",
) -> None:
    """Write total_dos.dat."""
    with open(filename, "w") as fp:
        if comment is not None:
            fp.write("# %s\n" % comment)

        for freq, dos in zip(frequency_points, total_dos, strict=True):
            fp.write("%20.10f%20.10f\n" % (freq, dos))


def write_projected_dos(
    frequency_points: NDArray[np.double],
    projected_dos: NDArray[np.double],
    comment: str | None = None,
    filename: str | os.PathLike = "projected_dos.dat",
) -> None:
    """Write projected_dos.dat."""
    with open(filename, "w") as fp:
        if comment is not None:
            fp.write("# %s\n" % comment)

        for freq, pdos in zip(frequency_points, projected_dos.T, strict=True):
            fp.write("%20.10f" % freq)
            fp.write(("%20.10f" * len(pdos)) % tuple(pdos))
            fp.write("\n")


def plot_total_dos(
    ax,
    frequency_points: NDArray[np.double],
    total_dos: NDArray[np.double],
    freq_Debye: float | None = None,
    Debye_fit_coef: float | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    draw_grid: bool = True,
    flip_xy: bool = False,
    linestyle: str = "solid",
    color: str = "red",
    linewidth: float = 1.0,
    linestyle_Debye: str = "solid",
    color_Debye: str = "blue",
) -> None:
    """Plot total DOS."""
    ax.xaxis.set_ticks_position("both")
    ax.yaxis.set_ticks_position("both")
    ax.xaxis.set_tick_params(which="both", direction="in")
    ax.yaxis.set_tick_params(which="both", direction="in")

    if freq_Debye is not None:
        freq_pitch = frequency_points[1] - frequency_points[0]
        num_points = int(freq_Debye / freq_pitch)
        freqs = np.linspace(0, freq_Debye, num_points + 1)

    if flip_xy:
        ax.plot(
            total_dos,
            frequency_points,
            linestyle=linestyle,
            color=color,
            linewidth=linewidth,
        )
        if freq_Debye is not None and Debye_fit_coef is not None:
            ax.plot(
                np.append(Debye_fit_coef * freqs**2, 0),
                np.append(freqs, freq_Debye),
                linestyle=linestyle_Debye,
                color=color_Debye,
                linewidth=1,
            )
    else:
        ax.plot(
            frequency_points,
            total_dos,
            linestyle=linestyle,
            color=color,
            linewidth=linewidth,
        )
        if freq_Debye is not None and Debye_fit_coef is not None:
            ax.plot(
                np.append(freqs, freq_Debye),
                np.append(Debye_fit_coef * freqs**2, 0),
                linestyle=linestyle_Debye,
                color=color_Debye,
                linewidth=1,
            )

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    ax.grid(draw_grid)


def plot_projected_dos(
    ax,
    frequency_points: NDArray[np.double],
    projected_dos: NDArray[np.double],
    indices: Sequence[Sequence[int]] | None = None,
    legend: Sequence[str] | None = None,
    legend_prop: dict | None = None,
    legend_frameon: bool = True,
    xlabel: str | None = None,
    ylabel: str | None = None,
    draw_grid: bool = True,
    flip_xy: bool = False,
) -> None:
    """Plot projected DOS."""
    ax.xaxis.set_ticks_position("both")
    ax.yaxis.set_ticks_position("both")
    ax.xaxis.set_tick_params(which="both", direction="in")
    ax.yaxis.set_tick_params(which="both", direction="in")

    plots = []
    num_pdos = len(projected_dos)

    if indices is None:
        indices = []
        for i in range(num_pdos):
            indices.append([i])

    for set_for_sum in indices:
        pdos_sum = np.zeros_like(frequency_points)
        for i in set_for_sum:
            if i > num_pdos - 1:
                print("Index number '%d' is specified," % (i + 1))
                print("but it is not allowed to be larger than the number of atoms.")
                raise ValueError
            if i < 0:
                print(
                    "Index number '%d' is specified, but it must be positive." % (i + 1)
                )
                raise ValueError
            pdos_sum += projected_dos[i]
        if flip_xy:
            plots.append(ax.plot(pdos_sum, frequency_points, linewidth=1))
        else:
            plots.append(ax.plot(frequency_points, pdos_sum, linewidth=1))

    if legend is not None:
        ax.legend(legend, prop=legend_prop, frameon=legend_frameon)

    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)

    ax.grid(draw_grid)


def get_dos_frequency_range(
    freqs: NDArray[np.double], dos: NDArray[np.double]
) -> tuple[float, float]:
    """Return reasonable frequency range."""
    i_min = 0
    i_max = 1000

    for i, (_, d) in enumerate(zip(freqs, dos, strict=True)):
        if d > 1e-5:
            i_min = i
            break

    for i, (_, d) in enumerate(zip(freqs[::-1], dos[::-1], strict=True)):
        if d > 1e-5:
            i_max = len(freqs) - 1 - i
            break

    f_min = freqs[i_min]
    if f_min > 0:
        f_min = 0

    f_max = freqs[i_max]
    f_max += (f_max - f_min) * 0.05

    return f_min, f_max


class PAMDos(Dos):
    """Calculate phonon DOS separated by positive and negative PAM per axis.

    Counts phonon states whose intrinsic chirality :math:`l_\\alpha(\\mathbf{q},
    \\nu) \\in [-1, 1]` satisfies :math:`l_\\alpha > \\text{threshold}` or
    :math:`l_\\alpha < -\\text{threshold}` (in units of ``states / frequency``
    per primitive cell), while also tracking the mean angular momentum
    magnitude per state :math:`\\langle |J_\\alpha| \\rangle(\\omega)` at each
    frequency for linewidth/colormap visualization.
    """

    def __init__(
        self,
        mesh_object: Mesh,
        sigma: float | None = None,
        use_tetrahedron_method: bool = False,
        temperature: float = 0.0,
        threshold: float = 1e-5,
        freq_min: float | None = None,
        freq_max: float | None = None,
        unit_conversion_factor: float | None = None,
        calculator: str | None = None,
        smearing_function: Literal["Normal", "Cauchy"] = "Normal",
        lang: Literal["C", "Rust"] = "Rust",
        by_species: bool = False,
        selected_species: Sequence[str] | None = None,
    ) -> None:
        """Initialize PAMDos."""
        super().__init__(
            mesh_object,
            sigma=sigma,
            use_tetrahedron_method=use_tetrahedron_method,
            smearing_function=smearing_function,
            lang=lang,
        )
        self.temperature = temperature
        self.threshold = threshold
        self._unit_conversion_factor = unit_conversion_factor
        self._calculator = calculator
        (
            self._frequency_unit,
            self._frequency_label,
            self._freq_to_THz,
        ) = resolve_frequency_unit(
            unit_conversion_factor=unit_conversion_factor,
            calculator=calculator,
        )
        self.by_species: bool = bool(by_species or selected_species is not None)
        self.selected_species: list[str] | None = (
            list(selected_species) if selected_species is not None else None
        )
        self.species_list: list[str] = []
        self.Jxyz: NDArray[np.double] | None = None
        self.lxyz: NDArray[np.double] | None = None
        self.Jxyz_by_species: dict[str, NDArray[np.double]] | None = None
        self.lxyz_by_species: dict[str, NDArray[np.double]] | None = None
        self._species_weights: dict[str, NDArray[np.double]] | None = None
        self.dos_positive: NDArray[np.double] | None = None
        self.dos_negative: NDArray[np.double] | None = None
        self.mean_pam_positive: NDArray[np.double] | None = None
        self.mean_pam_negative: NDArray[np.double] | None = None
        self.dos_positive_by_species: dict[str, NDArray[np.double]] | None = None
        self.dos_negative_by_species: dict[str, NDArray[np.double]] | None = None
        self.mean_pam_positive_by_species: dict[str, NDArray[np.double]] | None = None
        self.mean_pam_negative_by_species: dict[str, NDArray[np.double]] | None = None
        self.axis_labels = ["x", "y", "z"]
        self.freq_min = freq_min
        self.freq_max = freq_max
        self.integrated_positive_dos: NDArray[np.double] | None = None
        self.integrated_negative_dos: NDArray[np.double] | None = None
        self.integrated_positive_dos_by_species: dict[str, NDArray[np.double]] | None = None
        self.integrated_negative_dos_by_species: dict[str, NDArray[np.double]] | None = None

    @property
    def frequency_unit(self) -> str:
        """Return inferred frequency unit string (e.g. 'THz', 'cm⁻¹', or '')."""
        return self._frequency_unit

    @property
    def frequency_label(self) -> str:
        """Return default frequency axis label."""
        return self._frequency_label

    def set_draw_area(
        self,
        freq_min: float | None = None,
        freq_max: float | None = None,
        freq_pitch: float | None = None,
    ) -> float:
        """Set frequency points (defaulting to 600 intervals when pitch is None)."""
        f_min = self._frequencies.min()
        f_max = self._frequencies.max()

        sigma = self._sigma
        if sigma is None:
            sigma = (f_max - f_min) / 100.0

        if freq_min is None:
            f_min -= sigma * 10
        else:
            f_min = freq_min

        if freq_max is None:
            f_max += sigma * 10
        else:
            f_max = freq_max

        if freq_pitch is None:
            f_delta = (f_max - f_min) / 600.0
        else:
            f_delta = freq_pitch
        self._frequency_points = np.arange(
            f_min, f_max + f_delta * 0.1, f_delta, dtype="double"
        )
        return sigma

    def integrate_states_in_frequency_range(
        self,
        freq_min: float,
        freq_max: float,
        states: NDArray[np.double],
        temperature: float,
        apply_bose_einstein: bool = False,
    ) -> NDArray[np.double] | float:
        """Integrate DOS states over ``[freq_min, freq_max]``.

        Parameters
        ----------
        freq_min, freq_max : float
            Frequency bounds in the active frequency unit.
        states : ndarray
            DOS array whose last axis matches ``len(self.frequency_points)``.
        temperature : float
            Temperature in Kelvin.
        apply_bose_einstein : bool, optional
            When True, weight states by the Bose-Einstein occupation factor
            using automatic conversion to eV. Default is False (state counting).

        """
        if states.shape[-1] != len(self._frequency_points):
            raise ValueError(
                "The last dimension of states must match the length of "
                "frequency_points."
            )

        freq_mask = (self._frequency_points >= freq_min) & (
            self._frequency_points <= freq_max
        )
        freq_subset = self._frequency_points[freq_mask]
        states_subset = states[..., freq_mask]

        if apply_bose_einstein:
            physical_units = get_physical_units()
            if np.isclose(temperature, 0.0):
                bose_einstein = np.zeros_like(freq_subset)
            else:
                freq_thz = freq_subset * self._freq_to_THz
                positive = freq_thz > 1e-3
                freq_ev = freq_thz * physical_units.THzToEv
                x = np.clip(
                    np.where(positive, freq_ev / (physical_units.KB * temperature), 1.0),
                    1e-12,
                    700.0,
                )
                bose_einstein = np.where(
                    positive, np.exp(-x) / (-np.expm1(-x)), 0.0
                )
            weighted_states = states_subset * bose_einstein
        else:
            weighted_states = states_subset

        trapezoid = getattr(np, "trapezoid", None) or np.trapz
        return trapezoid(weighted_states, freq_subset, axis=-1)

    def _select_species_list(self, all_species: list[str]) -> list[str]:
        """Resolve and validate selected atomic species."""
        if self.selected_species is None:
            return list(all_species)
        requested = [s.strip() for s in self.selected_species if s and s.strip()]
        if not requested or (len(requested) == 1 and requested[0].lower() == "all"):
            return list(all_species)
        missing = [s for s in requested if s not in all_species]
        if missing:
            raise ValueError(
                f"Requested species {missing} not found in structure. "
                f"Available species: {all_species}."
            )
        return list(dict.fromkeys(requested))

    def run(self, int_pamdos: bool = False) -> None:
        """Calculate PAM-resolved DOS (and optional species-resolved PAMDOS)."""
        eigvecs = self._mesh_object.eigenvectors
        if eigvecs is None:
            raise ValueError("Mesh object does not have eigenvectors.")

        # Mesh.eigenvectors has shape (nqpts, 3*natoms, nbnds) from eigh;
        # transpose to (nqpts, nbnds, 3*natoms) expected by phonon_angular_momentum.
        eigvecs_qbn = eigvecs.transpose(0, 2, 1)

        if self.by_species:
            symbols = self._mesh_object.primitive.symbols
            j_t0, all_species, j_t0_by_sp, w_by_sp = phonon_angular_momentum_by_species(
                self._frequencies,
                eigvecs_qbn,
                symbols=symbols,
                temp=0.0,
                freq_to_THz=self._freq_to_THz,
                return_species_weights=True,
            )
            self.species_list = self._select_species_list(all_species)
            self.lxyz = 2.0 * j_t0
            self.lxyz_by_species = {
                sym: 2.0 * j_t0_by_sp[sym] for sym in self.species_list
            }
            self._species_weights = {sym: w_by_sp[sym] for sym in self.species_list}
            if np.isclose(self.temperature, 0.0):
                self.Jxyz = j_t0
                self.Jxyz_by_species = {
                    sym: j_t0_by_sp[sym] for sym in self.species_list
                }
            else:
                j_t, _, j_t_by_sp = phonon_angular_momentum_by_species(
                    self._frequencies,
                    eigvecs_qbn,
                    symbols=symbols,
                    temp=self.temperature,
                    freq_to_THz=self._freq_to_THz,
                )
                self.Jxyz = j_t
                self.Jxyz_by_species = {
                    sym: j_t_by_sp[sym] for sym in self.species_list
                }
        else:
            # Intrinsic chirality l_alpha in [-1, 1] (temperature-independent):
            # at T=0, nbose = 0.5 so J(T=0) = 0.5 * l_alpha.
            j_t0 = phonon_angular_momentum(
                self._frequencies,
                eigvecs_qbn,
                temp=0.0,
                freq_to_THz=self._freq_to_THz,
            )
            self.lxyz = 2.0 * j_t0
            if np.isclose(self.temperature, 0.0):
                self.Jxyz = j_t0
            else:
                self.Jxyz = phonon_angular_momentum(
                    self._frequencies,
                    eigvecs_qbn,
                    temp=self.temperature,
                    freq_to_THz=self._freq_to_THz,
                )

        if self._use_tetrahedron_method:
            self._run_tetrahedron_method_dos()
        else:
            self._run_smearing_method()

        if int_pamdos:
            self.save_integration_results()

    def _get_channel_coefficients_for(
        self,
        j_arr: NDArray[np.double],
        l_arr: NDArray[np.double],
        weights: NDArray[np.double] | None = None,
    ) -> tuple[
        NDArray[np.double],
        NDArray[np.double],
        NDArray[np.double],
        NDArray[np.double],
    ]:
        """Return (j_sum_pos, j_sum_neg, count_pos, count_neg) of shape (3, n_q, n_b).

        When ``weights`` is ``None`` (total PAMDOS), each mode above the
        chirality threshold contributes unit state weight ``1.0``. When
        ``weights`` is provided (species-resolved chiral PDOS), each mode
        classified by ``|l_alpha^(s)| > threshold`` contributes its normalized
        eigenvector weight ``w_s`` so the density stays bounded by the
        species PDOS while resolving opposing sublattice rotations.
        """
        pos_mask = l_arr > self.threshold
        neg_mask = l_arr < -self.threshold
        if weights is None:
            j_sum_pos = np.where(pos_mask, np.maximum(j_arr, 0.0), 0.0)
            j_sum_neg = np.where(neg_mask, np.maximum(-j_arr, 0.0), 0.0)
            count_pos = np.where(pos_mask, 1.0, 0.0)
            count_neg = np.where(neg_mask, 1.0, 0.0)
        else:
            j_sum_pos = np.where(pos_mask, weights * np.maximum(j_arr, 0.0), 0.0)
            j_sum_neg = np.where(neg_mask, weights * np.maximum(-j_arr, 0.0), 0.0)
            count_pos = np.where(pos_mask, weights, 0.0)
            count_neg = np.where(neg_mask, weights, 0.0)
        return (
            np.asarray(j_sum_pos, dtype="double"),
            np.asarray(j_sum_neg, dtype="double"),
            np.asarray(count_pos, dtype="double"),
            np.asarray(count_neg, dtype="double"),
        )

    def _get_channel_coefficients(
        self,
    ) -> tuple[
        NDArray[np.double],
        NDArray[np.double],
        NDArray[np.double],
        NDArray[np.double],
    ]:
        """Return total (j_sum_pos, j_sum_neg, count_pos, count_neg)."""
        assert self.Jxyz is not None
        assert self.lxyz is not None
        return self._get_channel_coefficients_for(self.Jxyz, self.lxyz)

    @staticmethod
    def _compute_final_channels(
        j_sum_pos: NDArray[np.double],
        j_sum_neg: NDArray[np.double],
        c_pos: NDArray[np.double],
        c_neg: NDArray[np.double],
        max_j: float,
    ) -> tuple[
        NDArray[np.double],
        NDArray[np.double],
        NDArray[np.double],
        NDArray[np.double],
    ]:
        """Convert accumulated channels into (dos_pos, dos_neg, mean_pos, mean_neg)."""
        dos_pos = np.ascontiguousarray(c_pos, dtype="double")
        dos_neg = np.ascontiguousarray(c_neg, dtype="double")
        eps_pos = max(float(np.max(c_pos)) * 1e-6, 1e-12)
        eps_neg = max(float(np.max(c_neg)) * 1e-6, 1e-12)
        mean_pos = np.where(
            c_pos > eps_pos, j_sum_pos / np.where(c_pos > eps_pos, c_pos, 1.0), 0.0
        )
        mean_neg = np.where(
            c_neg > eps_neg, j_sum_neg / np.where(c_neg > eps_neg, c_neg, 1.0), 0.0
        )
        return (
            dos_pos,
            dos_neg,
            np.clip(mean_pos, 0.0, max_j),
            np.clip(mean_neg, 0.0, max_j),
        )

    def _finalize_dos_channels(
        self,
        j_sum_pos: NDArray[np.double],
        j_sum_neg: NDArray[np.double],
        c_pos: NDArray[np.double],
        c_neg: NDArray[np.double],
        species_raw: dict[
            str,
            tuple[
                NDArray[np.double],
                NDArray[np.double],
                NDArray[np.double],
                NDArray[np.double],
            ],
        ]
        | None = None,
    ) -> None:
        """Store state-count DOS and mean |J| per state at each frequency."""
        assert self.Jxyz is not None
        max_j = float(np.max(np.abs(self.Jxyz))) if self.Jxyz.size else 0.0
        (
            self.dos_positive,
            self.dos_negative,
            self.mean_pam_positive,
            self.mean_pam_negative,
        ) = self._compute_final_channels(j_sum_pos, j_sum_neg, c_pos, c_neg, max_j)

        if species_raw is not None:
            assert self.Jxyz_by_species is not None
            self.dos_positive_by_species = {}
            self.dos_negative_by_species = {}
            self.mean_pam_positive_by_species = {}
            self.mean_pam_negative_by_species = {}
            for sym, (sp_jp, sp_jn, sp_cp, sp_cn) in species_raw.items():
                sp_j = self.Jxyz_by_species[sym]
                sp_max_j = float(np.max(np.abs(sp_j))) if sp_j.size else 0.0
                dp, dn, mp, mn = self._compute_final_channels(
                    sp_jp, sp_jn, sp_cp, sp_cn, sp_max_j
                )
                self.dos_positive_by_species[sym] = dp
                self.dos_negative_by_species[sym] = dn
                self.mean_pam_positive_by_species[sym] = mp
                self.mean_pam_negative_by_species[sym] = mn

    def save_integration_results(
        self, filename: str | os.PathLike = "int_pamdos_results.dat"
    ) -> None:
        """Integrate positive and negative PAM DOS over [freq_min, freq_max] and save."""
        if self.dos_positive is None or self.dos_negative is None:
            raise RuntimeError("Run PAM DOS calculation first.")

        freq_min = 0.0 if self.freq_min is None else self.freq_min
        freq_max = (
            float(self._frequency_points.max())
            if self.freq_max is None
            else self.freq_max
        )
        unit_suffix = f" {self._frequency_unit}" if self._frequency_unit else ""

        self.integrated_positive_dos = np.asarray(
            self.integrate_states_in_frequency_range(
                freq_min, freq_max, self.dos_positive, self.temperature
            ),
            dtype="double",
        )
        self.integrated_negative_dos = np.asarray(
            self.integrate_states_in_frequency_range(
                freq_min, freq_max, self.dos_negative, self.temperature
            ),
            dtype="double",
        )
        diff = self.integrated_positive_dos - self.integrated_negative_dos

        print(
            f"Integrated Positive PAM DOS (states/cell) from "
            f"{freq_min} to {freq_max}{unit_suffix} (|l| > {self.threshold}):"
        )
        print(self.integrated_positive_dos)
        print(
            f"Integrated Negative PAM DOS (states/cell) from "
            f"{freq_min} to {freq_max}{unit_suffix} (|l| > {self.threshold}):"
        )
        print(self.integrated_negative_dos)
        print(
            f"Difference between Integrated Positive and Negative PAM DOS "
            f"(states/cell) from {freq_min} to {freq_max}{unit_suffix}:"
        )
        print(diff)

        if self.dos_positive_by_species is not None and self.dos_negative_by_species is not None:
            self.integrated_positive_dos_by_species = {}
            self.integrated_negative_dos_by_species = {}
            for sym in self.species_list:
                self.integrated_positive_dos_by_species[sym] = np.asarray(
                    self.integrate_states_in_frequency_range(
                        freq_min,
                        freq_max,
                        self.dos_positive_by_species[sym],
                        self.temperature,
                    ),
                    dtype="double",
                )
                self.integrated_negative_dos_by_species[sym] = np.asarray(
                    self.integrate_states_in_frequency_range(
                        freq_min,
                        freq_max,
                        self.dos_negative_by_species[sym],
                        self.temperature,
                    ),
                    dtype="double",
                )

        with open(filename, "w") as f:
            f.write(f"Threshold (|l_alpha|): {self.threshold}\n")
            f.write("Integrated units: states/cell\n")
            f.write(
                f"Integrated Positive PAM DOS: {self.integrated_positive_dos}\n"
            )
            f.write(
                f"Integrated Negative PAM DOS: {self.integrated_negative_dos}\n"
            )
            f.write(f"Difference: {diff}\n")
            f.write(f"Frequency range: {freq_min} - {freq_max}{unit_suffix}\n")
            f.write(f"Temperature: {self.temperature} K\n")
            if not np.isclose(self.temperature, 0.0):
                occ_pos = np.asarray(
                    self.integrate_states_in_frequency_range(
                        freq_min,
                        freq_max,
                        self.dos_positive,
                        self.temperature,
                        apply_bose_einstein=True,
                    ),
                    dtype="double",
                )
                occ_neg = np.asarray(
                    self.integrate_states_in_frequency_range(
                        freq_min,
                        freq_max,
                        self.dos_negative,
                        self.temperature,
                        apply_bose_einstein=True,
                    ),
                    dtype="double",
                )
                f.write(
                    f"Bose-Einstein Occupied Positive Phonons (phonons/cell): {occ_pos}\n"
                )
                f.write(
                    f"Bose-Einstein Occupied Negative Phonons (phonons/cell): {occ_neg}\n"
                )
            if (
                self.integrated_positive_dos_by_species is not None
                and self.integrated_negative_dos_by_species is not None
                and self.dos_positive_by_species is not None
                and self.dos_negative_by_species is not None
            ):
                f.write("\n# Per-Species Chiral PDOS Integration (states/cell)\n")
                for sym in self.species_list:
                    sp_pos = self.integrated_positive_dos_by_species[sym]
                    sp_neg = self.integrated_negative_dos_by_species[sym]
                    sp_diff = sp_pos - sp_neg
                    f.write(f"Species: {sym}\n")
                    f.write(f"  Integrated Positive PAM DOS ({sym}): {sp_pos}\n")
                    f.write(f"  Integrated Negative PAM DOS ({sym}): {sp_neg}\n")
                    f.write(f"  Difference ({sym}): {sp_diff}\n")
                    if not np.isclose(self.temperature, 0.0):
                        sp_occ_pos = np.asarray(
                            self.integrate_states_in_frequency_range(
                                freq_min,
                                freq_max,
                                self.dos_positive_by_species[sym],
                                self.temperature,
                                apply_bose_einstein=True,
                            ),
                            dtype="double",
                        )
                        sp_occ_neg = np.asarray(
                            self.integrate_states_in_frequency_range(
                                freq_min,
                                freq_max,
                                self.dos_negative_by_species[sym],
                                self.temperature,
                                apply_bose_einstein=True,
                            ),
                            dtype="double",
                        )
                        f.write(
                            f"  Bose-Einstein Occupied Positive ({sym}): {sp_occ_pos}\n"
                        )
                        f.write(
                            f"  Bose-Einstein Occupied Negative ({sym}): {sp_occ_neg}\n"
                        )
        print(f"Data saved successfully in {filename}")

    def _smearing_4channels(
        self,
        w_pos_c: NDArray[np.double],
        w_neg_c: NDArray[np.double],
        c_pos_c: NDArray[np.double],
        c_neg_c: NDArray[np.double],
        broadcast_weights: NDArray[np.double],
    ) -> tuple[
        NDArray[np.double],
        NDArray[np.double],
        NDArray[np.double],
        NDArray[np.double],
    ]:
        """Run smearing integration for a 4x3 channel block."""
        n_f = len(self._frequency_points)
        w_pos = np.zeros((3, n_f), dtype="double")
        w_neg = np.zeros((3, n_f), dtype="double")
        c_pos = np.zeros((3, n_f), dtype="double")
        c_neg = np.zeros((3, n_f), dtype="double")

        for axis in range(3):
            pos_mask = c_pos_c[axis] > 0.0
            pos_freqs = self._frequencies[pos_mask]
            pos_bw = broadcast_weights[pos_mask]
            c_pos[axis] = self._calculate_dos(pos_freqs, pos_bw * c_pos_c[axis][pos_mask])
            w_pos[axis] = self._calculate_dos(pos_freqs, pos_bw * w_pos_c[axis][pos_mask])

            neg_mask = c_neg_c[axis] > 0.0
            neg_freqs = self._frequencies[neg_mask]
            neg_bw = broadcast_weights[neg_mask]
            c_neg[axis] = self._calculate_dos(neg_freqs, neg_bw * c_neg_c[axis][neg_mask])
            w_neg[axis] = self._calculate_dos(neg_freqs, neg_bw * w_neg_c[axis][neg_mask])

        return w_pos, w_neg, c_pos, c_neg

    def _run_smearing_method(self) -> None:
        """Calculate PAM-resolved DOS using the smearing method."""
        expanded_weights = self._weights[:, np.newaxis]
        broadcast_weights = np.repeat(
            expanded_weights, self._frequencies.shape[1], axis=1
        )
        w_pos, w_neg, c_pos, c_neg = self._smearing_4channels(
            *self._get_channel_coefficients(), broadcast_weights
        )

        species_raw = None
        if self.by_species:
            assert self.Jxyz_by_species is not None
            assert self.lxyz_by_species is not None
            assert self._species_weights is not None
            species_raw = {}
            for sym in self.species_list:
                ch = self._get_channel_coefficients_for(
                    self.Jxyz_by_species[sym],
                    self.lxyz_by_species[sym],
                    weights=self._species_weights[sym],
                )
                species_raw[sym] = self._smearing_4channels(*ch, broadcast_weights)

        self._finalize_dos_channels(w_pos, w_neg, c_pos, c_neg, species_raw=species_raw)

    def _run_tetrahedron_method_dos(self) -> None:
        """Calculate PAM-resolved DOS using the Phonopy v4 tetrahedron accumulator."""
        num_grid_points = int(np.prod(self._mesh_object.mesh_numbers))
        if not np.array_equal(
            self._mesh_object.ir_grid_points, np.arange(num_grid_points)
        ):
            raise RuntimeError("Mesh has to be run with is_mesh_symmetry=False.")

        # Build projection channels in a single accumulator pass:
        # 12 channels for total + 12 channels per species when by_species=True.
        channel_blocks: list[NDArray[np.double]] = list(self._get_channel_coefficients())
        if self.by_species:
            assert self.Jxyz_by_species is not None
            assert self.lxyz_by_species is not None
            assert self._species_weights is not None
            for sym in self.species_list:
                channel_blocks.extend(
                    self._get_channel_coefficients_for(
                        self.Jxyz_by_species[sym],
                        self.lxyz_by_species[sym],
                        weights=self._species_weights[sym],
                    )
                )

        all_coefs = np.concatenate(channel_blocks, axis=0)  # (12*(1+Ns), n_q, n_b)
        mode_property = np.ascontiguousarray(
            all_coefs.transpose(1, 2, 0)[None], dtype="double"
        )

        res = TetrahedronDOSAccumulator(
            self._mesh_object.frequencies,
            self._mesh_object.bz_grid,
            mode_property=mode_property,
            sampling_points=self._frequency_points,
            lang=self._lang,
        ).result
        # res.density shape: (1, n_sampling, n_channels) -> (n_channels, n_sampling)
        densities = res.density[0].T

        species_raw = None
        if self.by_species:
            species_raw = {}
            for idx, sym in enumerate(self.species_list):
                off = 12 * (idx + 1)
                species_raw[sym] = (
                    densities[off : off + 3],
                    densities[off + 3 : off + 6],
                    densities[off + 6 : off + 9],
                    densities[off + 9 : off + 12],
                )

        self._finalize_dos_channels(
            densities[0:3],
            densities[3:6],
            densities[6:9],
            densities[9:12],
            species_raw=species_raw,
        )

    def _calculate_dos(
        self,
        freqs_subset: NDArray[np.double],
        weights_subset: NDArray[np.double],
    ) -> NDArray[np.double]:
        """Calculate DOS for a subset of frequencies and weights."""
        if freqs_subset.size == 0:
            return np.zeros(len(self._frequency_points), dtype="double")
        delta = self._frequency_points[:, np.newaxis] - freqs_subset[np.newaxis, :]
        dos = np.sum(weights_subset * self._smearing_function.calc(delta), axis=1)
        dos /= np.sum(self._weights)
        return dos

    def get_pam_dos(
        self,
    ) -> tuple[
        NDArray[np.double],
        NDArray[np.double] | None,
        NDArray[np.double] | None,
    ]:
        """Return frequency points and PAM-resolved DOS."""
        return self._frequency_points, self.dos_positive, self.dos_negative

    def get_pam_dos_by_species(
        self,
    ) -> tuple[
        NDArray[np.double],
        list[str],
        dict[str, NDArray[np.double]] | None,
        dict[str, NDArray[np.double]] | None,
    ]:
        """Return frequency points, species list, and species-resolved PAMDOS."""
        return (
            self._frequency_points,
            list(self.species_list),
            self.dos_positive_by_species,
            self.dos_negative_by_species,
        )

    def plot_pam_dos(
        self,
        axes=None,
        figsize: tuple[float, float] = (12, 9),
        xlabel: str | None = None,
        ylabel: str | None = None,
        draw_grid: bool = True,
        cmap: str = "seismic",
        lw_range: tuple[float, float] = (0.6, 3.8),
        species: str | None = None,
    ) -> None:
        """Plot PAM-resolved DOS with three subplots (Jx, Jy, Jz).

        Height represents state density ``g(omega)`` (positive PAM above 0,
        negative PAM mirrored below 0) with spatially varying translucent fill.
        Line color (via a diverging colormap + colorbar), line width, and fill
        opacity all encode the mean angular momentum magnitude per state
        ``<J_alpha>(omega)``.

        When ``species`` is given (e.g. ``"Ta"``), plots that atomic species'
        chiral partial DOS on the shared total/species colorbar scale.
        """
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection, PolyCollection
        from mpl_toolkits.axes_grid1 import make_axes_locatable

        if self.dos_positive is None or self.dos_negative is None:
            raise RuntimeError("Run PAM DOS calculation first.")

        if species is not None:
            if (
                self.dos_positive_by_species is None
                or self.dos_negative_by_species is None
                or species not in self.dos_positive_by_species
            ):
                raise ValueError(
                    f"Species '{species}' not available in PAMDos. "
                    f"Run with by_species=True. Available: {self.species_list}."
                )
            dos_pos_arr = self.dos_positive_by_species[species]
            dos_neg_arr = self.dos_negative_by_species[species]
            mean_pos_arr = (
                self.mean_pam_positive_by_species[species]
                if self.mean_pam_positive_by_species is not None
                else None
            )
            mean_neg_arr = (
                self.mean_pam_negative_by_species[species]
                if self.mean_pam_negative_by_species is not None
                else None
            )
        else:
            dos_pos_arr = self.dos_positive
            dos_neg_arr = self.dos_negative
            mean_pos_arr = self.mean_pam_positive
            mean_neg_arr = self.mean_pam_negative

        _xlabel = self._frequency_label if xlabel is None else xlabel
        if ylabel is None:
            _ylabel = (
                f"DOS (states / {self._frequency_unit})"
                if self._frequency_unit
                else "DOS (states / freq)"
            )
        else:
            _ylabel = ylabel

        pam_labels = ["x", "y", "z"]
        cmap_obj = plt.get_cmap(cmap)
        pos_fill_color = cmap_obj(0.82)
        neg_fill_color = cmap_obj(0.18)

        max_dos = max(
            float(np.max(dos_pos_arr)),
            float(np.max(dos_neg_arr)),
        )
        lim = max_dos * 1.12 if max_dos > 1e-12 else 1.0
        if axes is None:
            _, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

        has_mean = mean_pos_arr is not None and mean_neg_arr is not None
        mag_ref = 1.0
        if has_mean:
            assert mean_pos_arr is not None
            assert mean_neg_arr is not None
            max_mag = max(
                float(np.max(mean_pos_arr)),
                float(np.max(mean_neg_arr)),
            )
            # Keep species colorbars directly comparable with the total PAMDOS scale
            if (
                species is not None
                and self.mean_pam_positive is not None
                and self.mean_pam_negative is not None
            ):
                max_mag = max(
                    max_mag,
                    float(np.max(self.mean_pam_positive)),
                    float(np.max(self.mean_pam_negative)),
                )
            mag_ref = max_mag if max_mag > 1e-12 else 1.0

        norm = mpl.colors.Normalize(vmin=-mag_ref, vmax=mag_ref)
        lw_min, lw_max = lw_range
        freqs = self._frequency_points

        for i, ax in enumerate(axes):
            pos_dos = dos_pos_arr[i]
            neg_dos = dos_neg_arr[i]

            if has_mean:
                assert mean_pos_arr is not None
                assert mean_neg_arr is not None

                mag_pos = 0.5 * (mean_pos_arr[i][:-1] + mean_pos_arr[i][1:])
                mag_neg = 0.5 * (mean_neg_arr[i][:-1] + mean_neg_arr[i][1:])
                frac_pos = np.clip(mag_pos / mag_ref, 0.0, 1.0)
                frac_neg = np.clip(mag_neg / mag_ref, 0.0, 1.0)

                # Spatially varying translucent fill: color & alpha coupled to <|J_alpha|>
                n_seg = len(freqs) - 1
                verts_pos = np.zeros((n_seg, 4, 2), dtype="double")
                verts_pos[:, 0, 0] = freqs[:-1]
                verts_pos[:, 1, 0] = freqs[:-1]
                verts_pos[:, 1, 1] = pos_dos[:-1]
                verts_pos[:, 2, 0] = freqs[1:]
                verts_pos[:, 2, 1] = pos_dos[1:]
                verts_pos[:, 3, 0] = freqs[1:]

                rgba_pos = cmap_obj(norm(mag_pos)).copy()
                rgba_pos[:, 3] = 0.06 + 0.54 * frac_pos
                ax.add_collection(
                    PolyCollection(
                        verts_pos,
                        facecolors=rgba_pos,
                        edgecolors="none",
                        antialiased=False,
                        zorder=1,
                    )
                )

                verts_neg = np.zeros((n_seg, 4, 2), dtype="double")
                verts_neg[:, 0, 0] = freqs[:-1]
                verts_neg[:, 1, 0] = freqs[:-1]
                verts_neg[:, 1, 1] = -neg_dos[:-1]
                verts_neg[:, 2, 0] = freqs[1:]
                verts_neg[:, 2, 1] = -neg_dos[1:]
                verts_neg[:, 3, 0] = freqs[1:]

                rgba_neg = cmap_obj(norm(-mag_neg)).copy()
                rgba_neg[:, 3] = 0.06 + 0.54 * frac_neg
                ax.add_collection(
                    PolyCollection(
                        verts_neg,
                        facecolors=rgba_neg,
                        edgecolors="none",
                        antialiased=False,
                        zorder=1,
                    )
                )

                # Subtle outline so low-PAM regions remain legible on white background
                ax.plot(freqs, pos_dos, color=pos_fill_color, lw=0.4, alpha=0.35, zorder=2)
                ax.plot(freqs, -neg_dos, color=neg_fill_color, lw=0.4, alpha=0.35, zorder=2)

                # Positive half outline: color & thickness driven by +<|J_alpha|>
                pts_pos = np.column_stack([freqs, pos_dos]).reshape(-1, 1, 2)
                segs_pos = np.concatenate([pts_pos[:-1], pts_pos[1:]], axis=1)
                lws_pos = lw_min + (lw_max - lw_min) * frac_pos
                nz_p = (pos_dos[:-1] > 1e-12) | (pos_dos[1:] > 1e-12)
                if np.any(nz_p):
                    lc_pos = LineCollection(
                        segs_pos[nz_p],
                        colors=cmap_obj(norm(mag_pos[nz_p])),
                        linewidths=lws_pos[nz_p],
                        capstyle="round",
                        joinstyle="round",
                        zorder=3,
                    )
                    ax.add_collection(lc_pos)

                # Negative half outline: color & thickness driven by -<|J_alpha|>
                pts_neg = np.column_stack([freqs, -neg_dos]).reshape(-1, 1, 2)
                segs_neg = np.concatenate([pts_neg[:-1], pts_neg[1:]], axis=1)
                lws_neg = lw_min + (lw_max - lw_min) * frac_neg
                nz_n = (neg_dos[:-1] > 1e-12) | (neg_dos[1:] > 1e-12)
                if np.any(nz_n):
                    lc_neg = LineCollection(
                        segs_neg[nz_n],
                        colors=cmap_obj(norm(-mag_neg[nz_n])),
                        linewidths=lws_neg[nz_n],
                        capstyle="round",
                        joinstyle="round",
                        zorder=3,
                    )
                    ax.add_collection(lc_neg)
            else:
                ax.fill_between(
                    freqs, 0.0, pos_dos, color=pos_fill_color, alpha=0.25, linewidth=0
                )
                ax.fill_between(
                    freqs, 0.0, -neg_dos, color=neg_fill_color, alpha=0.25, linewidth=0
                )
                ax.plot(freqs, pos_dos, color=pos_fill_color, lw=1.6)
                ax.plot(freqs, -neg_dos, color=neg_fill_color, lw=1.6)

            ax.axhline(0.0, color="k", linewidth=0.8, zorder=10)
            ax.set_xlim(float(freqs.min()), float(freqs.max()))
            ax.set_ylim(-lim, lim)
            ax.set_ylabel(_ylabel)
            if species is not None:
                ax.set_title(
                    rf"PAM-Resolved Partial DOS ({species}) — "
                    rf"$J_{pam_labels[i]}^{{\mathrm{{{species}}}}}$ "
                    rf"($|l^{{\mathrm{{{species}}}}}| > {self.threshold:g}$)"
                )
            else:
                ax.set_title(
                    rf"PAM-Resolved Phonon DOS — $J_{pam_labels[i]}$ ($|l| > {self.threshold:g}$)"
                )
            if draw_grid:
                ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

            # Diverging colorbar showing mean <J_alpha>/hbar
            s_m = mpl.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
            s_m.set_array([])
            divider = make_axes_locatable(ax)
            cax = divider.append_axes("right", size="2%", pad=0.06)
            cbar = plt.colorbar(s_m, cax=cax)
            if species is not None:
                cbar.set_label(
                    rf"$\langle J_{pam_labels[i]}^{{\mathrm{{{species}}}}} \rangle\,/\,\hbar$"
                )
            else:
                cbar.set_label(rf"$\langle J_{pam_labels[i]} \rangle\,/\,\hbar$")
            cbar.ax.tick_params(labelsize="small")

        axes[-1].set_xlabel(_xlabel)
        plt.sca(axes[-1])

    def plot_pam_dos_species(
        self,
        axes=None,
        figsize: tuple[float, float] = (12, 9),
        xlabel: str | None = None,
        ylabel: str | None = None,
        draw_grid: bool = True,
        element_colors: dict[str, tuple[float, float, float]] | None = None,
        colors_file: str | os.PathLike | None = None,
        lw_range: tuple[float, float] = (0.7, 3.4),
        show_total: bool = True,
    ) -> None:
        """Plot comparative species-resolved PAMDOS using VESTA element colors.

        Overlays each atomic species' chiral partial DOS (mirrored positive above
        zero, negative below zero) against an optional light-gray Total PAMDOS
        envelope. For each species, both line thickness and translucent fill
        opacity scale with that species' local mean angular momentum
        ``<|J_alpha^(s)|>(omega)``.
        """
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection, PolyCollection
        from matplotlib.lines import Line2D
        from phonopy.phonon.species_bands import read_vesta_colors

        if (
            self.dos_positive is None
            or self.dos_negative is None
            or self.dos_positive_by_species is None
            or self.dos_negative_by_species is None
            or not self.species_list
        ):
            raise RuntimeError(
                "Run PAM DOS calculation with by_species=True first."
            )

        colors_map = (
            dict(element_colors)
            if element_colors is not None
            else read_vesta_colors(colors_file)
        )
        fallback_palette = plt.get_cmap("tab10")

        _xlabel = self._frequency_label if xlabel is None else xlabel
        if ylabel is None:
            _ylabel = (
                f"DOS (states / {self._frequency_unit})"
                if self._frequency_unit
                else "DOS (states / freq)"
            )
        else:
            _ylabel = ylabel

        pam_labels = ["x", "y", "z"]
        freqs = self._frequency_points
        n_seg = len(freqs) - 1

        max_dos = (
            max(float(np.max(self.dos_positive)), float(np.max(self.dos_negative)))
            if show_total
            else 0.0
        )
        for sym in self.species_list:
            max_dos = max(
                max_dos,
                float(np.max(self.dos_positive_by_species[sym])),
                float(np.max(self.dos_negative_by_species[sym])),
            )
        lim = max_dos * 1.12 if max_dos > 1e-12 else 1.0

        # Shared magnitude reference across species for consistent thickness/alpha scaling
        mag_ref = 0.0
        if (
            self.mean_pam_positive_by_species is not None
            and self.mean_pam_negative_by_species is not None
        ):
            for sym in self.species_list:
                mag_ref = max(
                    mag_ref,
                    float(np.max(self.mean_pam_positive_by_species[sym])),
                    float(np.max(self.mean_pam_negative_by_species[sym])),
                )
        mag_ref = mag_ref if mag_ref > 1e-12 else 1.0

        if axes is None:
            _, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

        lw_min, lw_max = lw_range
        species_rgb: dict[str, tuple[float, float, float]] = {}
        for idx, sym in enumerate(self.species_list):
            if sym in colors_map:
                species_rgb[sym] = tuple(float(c) for c in colors_map[sym][:3])
            else:
                species_rgb[sym] = tuple(float(c) for c in fallback_palette(idx % 10)[:3])

        for i, ax in enumerate(axes):
            if show_total:
                tot_pos = self.dos_positive[i]
                tot_neg = self.dos_negative[i]
                ax.fill_between(
                    freqs, 0.0, tot_pos, color="#b0b0b0", alpha=0.22, linewidth=0, zorder=1
                )
                ax.fill_between(
                    freqs, 0.0, -tot_neg, color="#b0b0b0", alpha=0.22, linewidth=0, zorder=1
                )
                ax.plot(
                    freqs, tot_pos, color="#666666", lw=0.8, ls="--", alpha=0.65, zorder=2
                )
                ax.plot(
                    freqs, -tot_neg, color="#666666", lw=0.8, ls="--", alpha=0.65, zorder=2
                )

            for s_idx, sym in enumerate(self.species_list):
                rgb = species_rgb[sym]
                pos_dos = self.dos_positive_by_species[sym][i]
                neg_dos = self.dos_negative_by_species[sym][i]

                if (
                    self.mean_pam_positive_by_species is not None
                    and self.mean_pam_negative_by_species is not None
                ):
                    mp = 0.5 * (
                        self.mean_pam_positive_by_species[sym][i][:-1]
                        + self.mean_pam_positive_by_species[sym][i][1:]
                    )
                    mn = 0.5 * (
                        self.mean_pam_negative_by_species[sym][i][:-1]
                        + self.mean_pam_negative_by_species[sym][i][1:]
                    )
                    frac_p = np.clip(mp / mag_ref, 0.0, 1.0)
                    frac_n = np.clip(mn / mag_ref, 0.0, 1.0)
                else:
                    frac_p = np.full(n_seg, 0.5, dtype="double")
                    frac_n = np.full(n_seg, 0.5, dtype="double")

                # Spatially varying translucent fill per species
                verts_p = np.zeros((n_seg, 4, 2), dtype="double")
                verts_p[:, 0, 0] = freqs[:-1]
                verts_p[:, 1, 0] = freqs[:-1]
                verts_p[:, 1, 1] = pos_dos[:-1]
                verts_p[:, 2, 0] = freqs[1:]
                verts_p[:, 2, 1] = pos_dos[1:]
                verts_p[:, 3, 0] = freqs[1:]
                rgba_p = np.empty((n_seg, 4), dtype="double")
                rgba_p[:, :3] = rgb
                rgba_p[:, 3] = 0.06 + 0.40 * frac_p
                ax.add_collection(
                    PolyCollection(
                        verts_p,
                        facecolors=rgba_p,
                        edgecolors="none",
                        antialiased=False,
                        zorder=3 + s_idx * 2,
                    )
                )

                verts_n = np.zeros((n_seg, 4, 2), dtype="double")
                verts_n[:, 0, 0] = freqs[:-1]
                verts_n[:, 1, 0] = freqs[:-1]
                verts_n[:, 1, 1] = -neg_dos[:-1]
                verts_n[:, 2, 0] = freqs[1:]
                verts_n[:, 2, 1] = -neg_dos[1:]
                verts_n[:, 3, 0] = freqs[1:]
                rgba_n = np.empty((n_seg, 4), dtype="double")
                rgba_n[:, :3] = rgb
                rgba_n[:, 3] = 0.06 + 0.40 * frac_n
                ax.add_collection(
                    PolyCollection(
                        verts_n,
                        facecolors=rgba_n,
                        edgecolors="none",
                        antialiased=False,
                        zorder=3 + s_idx * 2,
                    )
                )

                pts_p = np.column_stack([freqs, pos_dos]).reshape(-1, 1, 2)
                segs_p = np.concatenate([pts_p[:-1], pts_p[1:]], axis=1)
                lws_p = lw_min + (lw_max - lw_min) * frac_p
                nz_p = (pos_dos[:-1] > 1e-12) | (pos_dos[1:] > 1e-12)
                if np.any(nz_p):
                    ax.add_collection(
                        LineCollection(
                            segs_p[nz_p],
                            colors=[(*rgb, 0.92)] * int(np.sum(nz_p)),
                            linewidths=lws_p[nz_p],
                            capstyle="round",
                            joinstyle="round",
                            zorder=4 + s_idx * 2,
                        )
                    )

                pts_n = np.column_stack([freqs, -neg_dos]).reshape(-1, 1, 2)
                segs_n = np.concatenate([pts_n[:-1], pts_n[1:]], axis=1)
                lws_n = lw_min + (lw_max - lw_min) * frac_n
                nz_n = (neg_dos[:-1] > 1e-12) | (neg_dos[1:] > 1e-12)
                if np.any(nz_n):
                    ax.add_collection(
                        LineCollection(
                            segs_n[nz_n],
                            colors=[(*rgb, 0.92)] * int(np.sum(nz_n)),
                            linewidths=lws_n[nz_n],
                            capstyle="round",
                            joinstyle="round",
                            zorder=4 + s_idx * 2,
                        )
                    )

            ax.axhline(0.0, color="k", linewidth=0.8, zorder=20)
            ax.set_xlim(float(freqs.min()), float(freqs.max()))
            ax.set_ylim(-lim, lim)
            ax.set_ylabel(_ylabel)
            ax.set_title(
                rf"Species-Resolved PAM-DOS — $J_{pam_labels[i]}$ ($|l^{{(s)}}| > {self.threshold:g}$)"
            )
            if draw_grid:
                ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

        handles: list[Line2D] = []
        if show_total:
            handles.append(
                Line2D([0], [0], color="#666666", lw=1.2, ls="--", label="Total")
            )
        for sym in self.species_list:
            handles.append(
                Line2D([0], [0], color=species_rgb[sym], lw=2.4, label=sym)
            )
        axes[0].legend(handles=handles, loc="upper right", frameon=True, framealpha=0.88)
        axes[-1].set_xlabel(_xlabel)
        plt.sca(axes[-1])

    def write_pam_dos(
        self,
        filename: str | os.PathLike = "pam_dos.dat",
        species: str | None = None,
    ) -> None:
        """Write total or per-species PAM-resolved DOS to a text file."""
        if self.dos_positive is None or self.dos_negative is None:
            raise RuntimeError("Run PAM DOS calculation first.")

        if species is not None:
            if (
                self.dos_positive_by_species is None
                or self.dos_negative_by_species is None
                or species not in self.dos_positive_by_species
            ):
                raise ValueError(
                    f"Species '{species}' not available in PAMDos. "
                    f"Run with by_species=True. Available: {self.species_list}."
                )
            pos_arr = self.dos_positive_by_species[species]
            neg_arr = self.dos_negative_by_species[species]
        else:
            pos_arr = self.dos_positive
            neg_arr = self.dos_negative

        freq_header = (
            f"Frequency ({self._frequency_unit})"
            if self._frequency_unit
            else "Frequency"
        )
        with open(filename, "w") as fp:
            fp.write(f"# {freq_header}\tJx+\tJx-\tJy+\tJy-\tJz+\tJz-\n")
            if species is not None:
                fp.write(
                    f"# Species: {species}, Threshold: |l_alpha^({species})| > {self.threshold}, "
                    f"Temperature: {self.temperature} K\n"
                )
            else:
                fp.write(
                    f"# Threshold: |l_alpha| > {self.threshold}, Temperature: {self.temperature} K\n"
                )
            for i, freq in enumerate(self._frequency_points):
                line = f"{freq:.10f}"
                for axis in range(3):
                    line += (
                        f"\t{pos_arr[axis][i]:.10f}"
                        f"\t{neg_arr[axis][i]:.10f}"
                    )
                line += "\n"
                fp.write(line)

    def write_pam_dos_by_species(self, prefix: str = "pam_dos") -> list[str]:
        """Write one PAM-resolved partial DOS file per species."""
        if not self.species_list or self.dos_positive_by_species is None:
            raise RuntimeError(
                "Run PAM DOS calculation with by_species=True first."
            )
        written: list[str] = []
        for sym in self.species_list:
            fname = f"{prefix}_{sym}.dat"
            self.write_pam_dos(filename=fname, species=sym)
            written.append(fname)
        return written

