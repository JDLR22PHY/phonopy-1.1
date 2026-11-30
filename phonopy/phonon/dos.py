# SPDX-License-Identifier: BSD-3-Clause
"""Calculation of density of states."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

from phonopy.phonon.mesh import Mesh
from phonopy.phonon.pam import phonon_angular_momentum, resolve_frequency_unit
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
    """Calculate phonon DOS separated by positive and negative PAM per axis."""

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
        self.Jxyz: NDArray[np.double] | None = None
        self.dos_positive: NDArray[np.double] | None = None
        self.dos_negative: NDArray[np.double] | None = None
        self.axis_labels = ["x", "y", "z"]
        self.freq_min = freq_min
        self.freq_max = freq_max
        self.integrated_positive_dos: NDArray[np.double] | None = None
        self.integrated_negative_dos: NDArray[np.double] | None = None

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
                freq_ev = freq_subset * self._freq_to_THz * physical_units.THzToEv
                positive = freq_ev > 1e-12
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

    def run(self, int_pamdos: bool = False) -> None:
        """Calculate PAM-resolved DOS."""
        eigvecs = self._mesh_object.eigenvectors
        if eigvecs is None:
            raise ValueError("Mesh object does not have eigenvectors.")

        # Mesh.eigenvectors has shape (nqpts, 3*natoms, nbnds) from eigh;
        # transpose to (nqpts, nbnds, 3*natoms) expected by phonon_angular_momentum.
        eigvecs_qbn = eigvecs.transpose(0, 2, 1)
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
            f"Integrated Positive PAM DOS from {freq_min} to {freq_max}"
            f"{unit_suffix} at {self.temperature} K:"
        )
        print(self.integrated_positive_dos)
        print(
            f"Integrated Negative PAM DOS from {freq_min} to {freq_max}"
            f"{unit_suffix} at {self.temperature} K:"
        )
        print(self.integrated_negative_dos)
        print(
            f"Difference between Integrated Positive and Negative PAM DOS from "
            f"{freq_min} to {freq_max}{unit_suffix} at {self.temperature} K:"
        )
        print(diff)

        with open(filename, "w") as f:
            f.write(
                f"Integrated Positive PAM DOS: {self.integrated_positive_dos}\n"
            )
            f.write(
                f"Integrated Negative PAM DOS: {self.integrated_negative_dos}\n"
            )
            f.write(f"Difference: {diff}\n")
            f.write(f"Frequency range: {freq_min} - {freq_max}{unit_suffix}\n")
            f.write(f"Temperature: {self.temperature} K\n")
        print(f"Data saved successfully in {filename}")

    def _run_smearing_method(self) -> None:
        """Calculate PAM-resolved DOS using the smearing method."""
        assert self.Jxyz is not None
        num_axes = 3
        self.dos_positive = np.zeros(
            (num_axes, len(self._frequency_points)), dtype="double"
        )
        self.dos_negative = np.zeros(
            (num_axes, len(self._frequency_points)), dtype="double"
        )

        expanded_weights = self._weights[:, np.newaxis]
        broadcast_weights = np.repeat(
            expanded_weights, self._frequencies.shape[1], axis=1
        )

        for axis in range(num_axes):
            positive_mask = self.Jxyz[axis] > self.threshold
            positive_freqs = self._frequencies[positive_mask]
            positive_weights = broadcast_weights[positive_mask] * 1.0
            self.dos_positive[axis] = self._calculate_dos(
                positive_freqs, positive_weights
            )

            negative_mask = self.Jxyz[axis] < -self.threshold
            negative_freqs = self._frequencies[negative_mask]
            negative_weights = broadcast_weights[negative_mask] * 1.0
            self.dos_negative[axis] = self._calculate_dos(
                negative_freqs, negative_weights
            )

    def _run_tetrahedron_method_dos(self) -> None:
        """Calculate PAM-resolved DOS using the Phonopy v4 tetrahedron accumulator."""
        assert self.Jxyz is not None
        num_grid_points = int(np.prod(self._mesh_object.mesh_numbers))
        if not np.array_equal(
            self._mesh_object.ir_grid_points, np.arange(num_grid_points)
        ):
            raise RuntimeError("Mesh has to be run with is_mesh_symmetry=False.")

        # Build 6 projection channels [Jx+, Jy+, Jz+, Jx-, Jy-, Jz-]
        # with shape (1, n_grid, n_band, 6) for a single accumulator pass.
        pos_coefs = np.where(self.Jxyz > self.threshold, 1.0, 0.0)  # (3, n_q, n_b)
        neg_coefs = np.where(self.Jxyz < -self.threshold, 1.0, 0.0)  # (3, n_q, n_b)
        all_coefs = np.concatenate([pos_coefs, neg_coefs], axis=0)  # (6, n_q, n_b)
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
        # res.density shape: (1, n_sampling, 6) -> (6, n_sampling)
        densities = res.density[0].T
        self.dos_positive = np.ascontiguousarray(densities[:3], dtype="double")
        self.dos_negative = np.ascontiguousarray(densities[3:], dtype="double")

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

    def plot_pam_dos(
        self,
        axes=None,
        figsize: tuple[float, float] = (12, 9),
        xlabel: str | None = None,
        ylabel: str | None = None,
        draw_grid: bool = True,
    ) -> None:
        """Plot PAM-resolved DOS with three subplots (Jx, Jy, Jz)."""
        import matplotlib.pyplot as plt

        if self.dos_positive is None or self.dos_negative is None:
            raise RuntimeError("Run PAM DOS calculation first.")

        _xlabel = self._frequency_label if xlabel is None else xlabel
        _ylabel = "Density of States (DOS)" if ylabel is None else ylabel

        pam_labels = ["Jx", "Jy", "Jz"]
        colors = ["r", "g", "b"]

        max_dos = max(
            float(np.max(self.dos_positive)),
            float(np.max(self.dos_negative)),
        )
        lim = max_dos * 1.1 if max_dos > 1e-12 else 1.0
        if axes is None:
            _, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

        for i, ax in enumerate(axes):
            ax.plot(
                self._frequency_points,
                self.dos_positive[i],
                color=colors[i],
                linestyle="-",
                label=f"{pam_labels[i]} PAM > 0",
            )
            ax.plot(
                self._frequency_points,
                -self.dos_negative[i],
                color=colors[i],
                linestyle="--",
                label=f"{pam_labels[i]} PAM < 0",
            )
            ax.set_title(f"Phonon DOS with {pam_labels[i]} Angular Momentum")
            ax.set_ylabel(_ylabel)
            ax.set_ylim(-lim, lim)
            ax.legend(loc="upper right")
            if draw_grid:
                ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7)

        axes[-1].set_xlabel(_xlabel)

    def write_pam_dos(self, filename: str | os.PathLike = "pam_dos.dat") -> None:
        """Write PAM-resolved DOS to a text file."""
        if self.dos_positive is None or self.dos_negative is None:
            raise RuntimeError("Run PAM DOS calculation first.")

        freq_header = (
            f"Frequency ({self._frequency_unit})"
            if self._frequency_unit
            else "Frequency"
        )
        with open(filename, "w") as fp:
            fp.write(f"# {freq_header}\tJx+\tJx-\tJy+\tJy-\tJz+\tJz-\n")
            for i, freq in enumerate(self._frequency_points):
                line = f"{freq:.10f}"
                for axis in range(3):
                    line += (
                        f"\t{self.dos_positive[axis][i]:.10f}"
                        f"\t{self.dos_negative[axis][i]:.10f}"
                    )
                line += "\n"
                fp.write(line)

