#!/usr/bin/env python
import sys
import subprocess
import importlib.util
import logging
import os

def check_and_install_packages():
    """Check if required packages are installed and install them if needed."""
    logging.info("Checking required packages")
    required_packages = {
        'numpy': 'numpy',
        'matplotlib': 'matplotlib',
        'yaml': 'pyyaml'
    }
    
    missing_packages = []
    for module, package in required_packages.items():
        if importlib.util.find_spec(module) is None:
            missing_packages.append(package)
    
    if missing_packages:
        logging.info(f"Installing missing packages: {', '.join(missing_packages)}")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing_packages)
            logging.info("Packages installed successfully.")
        except subprocess.CalledProcessError:
            logging.error("Failed to install packages. Please install them manually.")
            print(f"pip install {' '.join(missing_packages)}")
            sys.exit(1)
    else:
        logging.info("All required packages are already installed")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    logging.info("Starting script execution")
    check_and_install_packages()

import argparse
from collections import defaultdict
import numpy as np
import yaml

# Physical unit conversion constants (matching phonopy.physical_units)
_THZ_TO_CM = 33.3564095198152
_THZ_TO_EV = 0.004135667696923859
_THZ_TO_MEV = _THZ_TO_EV * 1000.0
_VASP_TO_THZ = 15.633302300230191

_TARGET_UNITS = {
    "thz": ("THz", "Frequency (THz)", 1.0),
    "cm-1": ("cm⁻¹", r"Frequency (cm$^{-1}$)", _THZ_TO_CM),
    "cm^-1": ("cm⁻¹", r"Frequency (cm$^{-1}$)", _THZ_TO_CM),
    "cm⁻¹": ("cm⁻¹", r"Frequency (cm$^{-1}$)", _THZ_TO_CM),
    "mev": ("meV", "Frequency (meV)", _THZ_TO_MEV),
    "ev": ("eV", "Frequency (eV)", _THZ_TO_EV),
}


def resolve_frequency_conversion(
    band_data,
    factor=None,
    frequency_unit=None,
    ylabel=None,
):
    """Determine frequency scale factor and y-axis label from band.yaml metadata.

    Parameters
    ----------
    band_data : dict
        Parsed contents of ``band.yaml``.
    factor : float, optional
        Explicit multiplicative factor applied to frequencies stored in
        ``band.yaml`` (similar to ``phonopy-bandplot --factor``).
    frequency_unit : str, optional
        Target frequency unit (``"THz"``, ``"cm-1"``, ``"meV"``, or ``"eV"``).
        Mutually exclusive with ``factor``.
    ylabel : str, optional
        Explicit y-axis label override.

    Returns
    -------
    tuple[float, str, str]
        ``(scale_factor, unit_str, axis_label)`` where ``scale_factor``
        multiplies the raw frequencies in ``band.yaml``.

    """
    if factor is not None and frequency_unit is not None:
        raise ValueError("Cannot specify both --factor and --frequency-unit.")

    base_factor = None
    calculator = None
    if isinstance(band_data, dict):
        raw_base = band_data.get("frequency_unit_conversion_factor")
        if raw_base is not None:
            base_factor = float(raw_base)
        calculator = band_data.get("calculator")

    # Resolve using phonopy if available, otherwise fall back to local constants.
    def _resolve_from_scale(scale):
        try:
            from phonopy.phonon.pam import resolve_frequency_unit_from_scale

            return resolve_frequency_unit_from_scale(
                scale_factor=scale,
                base_unit_conversion_factor=base_factor,
                calculator=calculator,
            )
        except ImportError:
            eff_base = base_factor if base_factor is not None else _VASP_TO_THZ
            ratio = (eff_base * float(scale)) / _VASP_TO_THZ
            to_thz = _VASP_TO_THZ / (eff_base * float(scale))
            if np.isclose(ratio, 1.0, rtol=1e-3):
                return "THz", "Frequency (THz)", 1.0
            if np.isclose(ratio, _THZ_TO_CM, rtol=1e-3):
                return "cm⁻¹", r"Frequency (cm$^{-1}$)", 1.0 / _THZ_TO_CM
            if np.isclose(ratio, _THZ_TO_EV, rtol=1e-3):
                return "eV", "Frequency (eV)", 1.0 / _THZ_TO_EV
            if np.isclose(ratio, _THZ_TO_MEV, rtol=1e-3):
                return "meV", "Frequency (meV)", 1.0 / _THZ_TO_MEV
            return "", "Frequency", to_thz

    if frequency_unit is not None:
        key = frequency_unit.strip().lower()
        if key not in _TARGET_UNITS:
            valid = ", ".join(["THz", "cm-1", "meV", "eV"])
            raise ValueError(
                f"Unsupported frequency unit '{frequency_unit}'. Choose from: {valid}."
            )
        target_unit_str, target_label, thz_to_target = _TARGET_UNITS[key]
        _, _, base_to_thz = _resolve_from_scale(1.0)
        scale_factor = float(base_to_thz) * float(thz_to_target)
        unit_str = target_unit_str
        axis_label = ylabel if ylabel is not None else target_label
        return scale_factor, unit_str, axis_label

    scale_factor = 1.0 if factor is None else float(factor)
    unit_str, inferred_label, _ = _resolve_from_scale(scale_factor)
    axis_label = ylabel if ylabel is not None else inferred_label
    return scale_factor, unit_str, axis_label


def read_band_yaml(filename):
    """Read the band.yaml file and extract relevant data."""
    logging.info(f"Reading band.yaml file: {filename}")
    try:
        # Get file size to report progress
        file_size = os.path.getsize(filename)
        logging.info(f"YAML file size: {file_size / (1024*1024):.2f} MB")
        
        if file_size > 50 * 1024 * 1024:  # Larger than 50MB
            logging.warning("Large YAML file detected. Loading may take significant time and memory.")
            
        logging.info("Processing YAML file (this may take a while for large files)")
        
        # Try using LibYAML for faster parsing if available
        try:
            logging.info("Attempting to use faster C-based YAML loader")
            with open(filename, 'r') as f:
                data = yaml.load(f, Loader=yaml.CSafeLoader)
        except (AttributeError, ImportError):
            logging.info("Falling back to standard YAML loader")
            with open(filename, 'r') as f:
                data = yaml.safe_load(f)
                
        logging.info("Successfully loaded band.yaml file")
        return data
    except MemoryError:
        logging.error("Memory error when loading YAML file. Try using --max-qpoints to process a subset of data.")
        raise
    except Exception as e:
        logging.error(f"Error reading band.yaml file: {str(e)}")
        raise


def read_vesta_colors(filename):
    """Read the VESTA colors from the ini file."""
    logging.info(f"Reading VESTA colors file: {filename}")
    element_colors = {}
    try:
        with open(filename, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                if len(parts) >= 8:  # Format: Z Element ... R G B
                    element = parts[1]
                    r, g, b = float(parts[5]), float(parts[6]), float(parts[7])
                    element_colors[element] = (r, g, b)
        
        logging.info(f"Loaded colors for {len(element_colors)} elements")
        return element_colors
    except Exception as e:
        logging.error(f"Error reading VESTA colors file: {str(e)}")
        raise


def calculate_weights(eigenvectors, points):
    """Calculate the weights per element from eigenvectors."""
    natom = len(eigenvectors)
    
    # Group atoms by element type
    element_indices = defaultdict(list)
    for i, point in enumerate(points):
        element = point['symbol']
        element_indices[element].append(i)
    
    # Calculate magnitudes for each atom
    magnitudes = np.zeros(natom)
    for atom_idx in range(natom):
        # Each atom has x, y, z components; each component has real and imaginary parts
        # Sum squared magnitudes for all directions
        total_sq_mag = 0
        for direction in range(3):  # x, y, z
            real_part = eigenvectors[atom_idx][direction][0]
            imag_part = eigenvectors[atom_idx][direction][1]
            total_sq_mag += real_part**2 + imag_part**2
        
        magnitudes[atom_idx] = total_sq_mag
    
    # Normalize to ensure sum of squares equals 1
    if np.sum(magnitudes) > 0:
        magnitudes = magnitudes / np.sum(magnitudes)
    
    # Sum up weights by element
    element_weights = {}
    for element, indices in element_indices.items():
        element_weights[element] = np.sum(magnitudes[indices])
    
    return element_weights


def mix_colors(element_weights, element_colors):
    """Mix colors based on element weights using RGB method."""
    r, g, b = 0, 0, 0
    
    for element, weight in element_weights.items():
        if element in element_colors:
            r += element_colors[element][0] * weight
            g += element_colors[element][1] * weight
            b += element_colors[element][2] * weight
    
    # Ensure values are in range [0, 1]
    r = max(0, min(1, r))
    g = max(0, min(1, g))
    b = max(0, min(1, b))
    
    return (r, g, b)


def calculate_distances(band_data):
    """Calculate the cumulative distances for the q-points."""
    logging.info("Calculating q-point distances")
    return [phonon['distance'] for phonon in band_data['phonon']]


def get_band_structure(band_data, frequency_scale_factor=1.0):
    """Extract band structure data from the YAML file."""
    logging.info("Extracting band structure data")
    q_distances = calculate_distances(band_data)
    
    # Get number of bands (modes) per q-point
    n_bands = len(band_data['phonon'][0]['band'])
    logging.info(f"Found {n_bands} bands at each q-point")
    
    # Get frequencies for each band across all q-points
    n_qpoints = len(band_data['phonon'])
    logging.info(f"Processing data for {n_qpoints} q-points")
    frequencies = np.zeros((n_qpoints, n_bands))
    
    # Array to store element weights for each band at each q-point
    element_weights_data = []
    
    logging.info("Calculating element weights for each band and q-point (this may take a while)")
    for i, phonon in enumerate(band_data['phonon']):
        if i % 100 == 0 and i > 0:
            logging.info(f"Processed {i}/{n_qpoints} q-points")
            
        for j, band in enumerate(phonon['band']):
            frequencies[i, j] = band['frequency'] * float(frequency_scale_factor)
            
            # Calculate weights for each element based on eigenvectors
            element_weights = calculate_weights(band['eigenvector'], band_data['points'])
            element_weights_data.append((i, j, element_weights))
    
    logging.info("Finished calculating element weights")
    return q_distances, frequencies, element_weights_data


def plot_phonon_bands(
    q_distances,
    frequencies,
    element_weights_data,
    element_colors,
    method='mixed',
    band_data=None,
    figure_size=(10, 7),
    ylabel=None,
    frequency_scale_factor=1.0,
    fmin=None,
    fmax=None,
):
    """Plot phonon bands with element-projected colors."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Patch

    logging.info(f"Plotting phonon bands using {method} method")
    n_bands = frequencies.shape[1]
    
    fig, ax = plt.subplots(figsize=figure_size)
    
    # Build O(1) lookup table and collect unique elements for legend
    weights_lookup = {}
    unique_elements = set()
    for q_idx, b_idx, element_weights in element_weights_data:
        weights_lookup[(q_idx, b_idx)] = element_weights
        unique_elements.update(element_weights.keys())
    
    logging.info(f"Found elements in the structure: {', '.join(sorted(unique_elements))}")
    
    # Plot band by band
    if method == 'mixed':
        # Mixed RGB approach
        logging.info("Using mixed RGB coloring method")
        for band_idx in range(n_bands):
            if band_idx % 5 == 0:
                logging.info(f"Plotting band {band_idx+1}/{n_bands}")
                
            points = np.array([q_distances, frequencies[:, band_idx]]).T.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            
            colors = [
                mix_colors(weights_lookup[(i, band_idx)], element_colors)
                for i in range(len(segments))
                if (i, band_idx) in weights_lookup
            ]
            
            lc = LineCollection(segments, colors=colors, linewidths=2.5)
            ax.add_collection(lc)
            
    elif method == 'scatter':
        # Scatter plot approach with color intensity based on element weight
        logging.info("Using scatter point coloring method")
        for element in sorted(unique_elements):
            # Skip if element color not found
            if element not in element_colors:
                logging.warning(f"No color found for element {element}, skipping")
                continue
                
            element_color = element_colors[element]
            logging.info(f"Plotting points for element {element}")
            
            points_plotted = 0
            for q_idx, band_idx, element_weights in element_weights_data:
                weight = element_weights.get(element, 0)
                if weight > 0.01:  # Only plot points with significant contribution
                    ax.scatter(
                        q_distances[q_idx],
                        frequencies[q_idx, band_idx],
                        color=element_color,
                        s=weight * 20,
                        alpha=weight,
                        zorder=3,
                    )
                    points_plotted += 1
            
            logging.info(f"Plotted {points_plotted} points for element {element}")
    
    logging.info("Adding high-symmetry points and labels")
    # Plot high-symmetry points and labels
    special_points = []
    labels = []
    
    if band_data is not None and 'segment_nqpoint' in band_data:
        segment_nqpoints = band_data['segment_nqpoint']
        band_labels = band_data.get('labels')
        idx = 0
        for i, nqpoint in enumerate(segment_nqpoints):
            point_idx = min(idx, len(q_distances) - 1)
            special_points.append(q_distances[point_idx])
            if band_labels and i < len(band_labels):
                labels.append(band_labels[i][0])
            else:
                labels.append('')
            idx += nqpoint
            
        # Add the final point
        special_points.append(q_distances[-1])
        if band_labels:
            labels.append(band_labels[-1][1])
        else:
            labels.append('')
    else:
        # If band_data not provided, just use min and max q_distances
        special_points = [q_distances[0], q_distances[-1]]
        labels = ['', '']
    
    # Plot vertical lines at high-symmetry points
    for x in special_points:
        ax.axvline(x=x, color='k', linestyle='-', linewidth=0.5)
    
    # Set the x-axis ticks and labels
    ax.set_xticks(special_points)
    ax.set_xticklabels(labels)
    
    # Set plot limits and labels dynamically
    ax.set_xlim(q_distances[0], q_distances[-1])
    y_min = fmin if fmin is not None else min(0.0, float(np.min(frequencies)))
    if fmax is not None:
        y_max = fmax
    else:
        freq_max = float(np.max(frequencies))
        margin = 0.05 * (freq_max - y_min) if freq_max > y_min else 1.0
        y_max = freq_max + margin
    ax.set_ylim(y_min, y_max)

    if ylabel is None:
        _, _, resolved_ylabel = resolve_frequency_conversion(
            band_data=band_data,
            factor=frequency_scale_factor,
        )
        ylabel = resolved_ylabel
    ax.set_ylabel(ylabel)

    # Create legend for elements
    legend_elements = [
        Patch(facecolor=element_colors[element], label=element)
        for element in sorted(unique_elements)
        if element in element_colors
    ]
    if legend_elements:
        ax.legend(handles=legend_elements, loc='upper right')

    fig.tight_layout()
    logging.info("Finished creating plot")
    return fig


if __name__ == "__main__":
    logging.info("Parsing command line arguments")
    parser = argparse.ArgumentParser(description='Plot phonon dispersion with element-projected colors')
    parser.add_argument('--band', default='band.yaml', help='Path to band.yaml file')
    parser.add_argument('--colors', default='elements-VESTA.ini.txt', help='Path to VESTA colors file')
    parser.add_argument('--method', choices=['mixed', 'scatter'], default='mixed', 
                        help='Coloring method: mix RGB values or use scatter points')
    parser.add_argument('--output', default='phonon_dispersion_colored.png', help='Output filename')
    parser.add_argument('--factor', type=float, default=None,
                        help='Frequency scaling factor applied to band.yaml frequencies '
                             '(e.g., 33.35641 to convert THz to cm^-1)')
    parser.add_argument('--frequency-unit', type=str, default=None,
                        choices=['THz', 'cm-1', 'meV', 'eV'],
                        help='Target frequency unit for automatic conversion and y-axis label')
    parser.add_argument('--ylabel', type=str, default=None,
                        help='Custom y-axis label (overrides automatic frequency unit label)')
    parser.add_argument('--fmin', type=float, default=None,
                        help='Minimum frequency for y-axis')
    parser.add_argument('--fmax', type=float, default=None,
                        help='Maximum frequency for y-axis')
    parser.add_argument('--max-qpoints', type=int, default=None, 
                        help='Maximum number of q-points to process (for testing/debugging)')
    parser.add_argument('--downsample', type=int, default=1,
                        help='Downsample factor for q-points (e.g., 2 means use every 2nd point)')
    parser.add_argument('--no-display', action='store_true',
                        help='Do not display the plot window (useful for headless environments)')
    parser.add_argument('--dpi', type=int, default=300, 
                        help='DPI for the output figure (default: 300)')
    parser.add_argument('--figure-size', type=str, default='10,7',
                        help='Figure size in inches as width,height (default: 10,7)')
    args = parser.parse_args()
    
    logging.info(f"Arguments: band={args.band}, colors={args.colors}, method={args.method}, output={args.output}, "
                f"factor={args.factor}, frequency_unit={args.frequency_unit}, ylabel={args.ylabel}, "
                f"fmin={args.fmin}, fmax={args.fmax}, max_qpoints={args.max_qpoints}, "
                f"downsample={args.downsample}, no_display={args.no_display}, "
                f"dpi={args.dpi}, figure_size={args.figure_size}")
    
    # Parse figure size
    try:
        figure_width, figure_height = map(float, args.figure_size.split(','))
    except ValueError:
        logging.warning(f"Invalid figure size format: {args.figure_size}. Using default 10,7.")
        figure_width, figure_height = 10, 7
    
    # Set the backend to non-interactive BEFORE importing pyplot
    if args.no_display:
        logging.info("Using non-interactive Agg backend")
        import matplotlib
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    try:
        # Read the data
        band_data = read_band_yaml(args.band)

        # Resolve frequency conversion factor and dynamic y-axis label
        scale_factor, unit_str, axis_label = resolve_frequency_conversion(
            band_data=band_data,
            factor=args.factor,
            frequency_unit=args.frequency_unit,
            ylabel=args.ylabel,
        )
        logging.info(
            f"Frequency settings: scale_factor={scale_factor}, "
            f"unit={unit_str or 'custom'}, ylabel={axis_label}"
        )
        
        # Process data based on max_qpoints and downsample options
        if args.max_qpoints is not None and args.max_qpoints > 0:
            logging.info(f"Limiting to {args.max_qpoints} q-points")
            # Keep only a subset of q-points
            band_data['phonon'] = band_data['phonon'][:args.max_qpoints]
            # When limiting q-points, we need to disable high-symmetry point labels
            logging.info("Disabling high-symmetry point labels due to q-point limiting")
            band_data_for_plot = None
        elif args.downsample > 1:
            logging.info(f"Downsampling q-points by factor of {args.downsample}")
            
            # Store original segment info for later use
            original_segment_nqpoint = band_data['segment_nqpoint'].copy()
            original_n_qpoints = len(band_data['phonon'])
            
            # Keep every nth q-point, but ensure we keep special points
            downsampled_phonons = []
            special_indices = set()
            
            # Get all special point indices
            current_index = 0
            for nqpoint in original_segment_nqpoint:
                special_indices.add(current_index)  # Start of segment
                special_indices.add(current_index + nqpoint - 1)  # End of segment
                current_index += nqpoint
            
            # Downsample while preserving special points
            for i, phonon in enumerate(band_data['phonon']):
                if i % args.downsample == 0 or i in special_indices:
                    downsampled_phonons.append(phonon)
            
            band_data['phonon'] = downsampled_phonons
            
            # Calculate new segment_nqpoint values based on downsampling
            new_segment_nqpoint = []
            for i, nqpoint in enumerate(original_segment_nqpoint):
                points_before = sum(original_segment_nqpoint[:i])
                points_after = points_before + nqpoint - 1
                new_nqpoint = sum(
                    1
                    for j in range(points_before, points_after + 1)
                    if j % args.downsample == 0 or j in special_indices
                )
                new_nqpoint = max(2, new_nqpoint)
                new_segment_nqpoint.append(new_nqpoint)
            
            # Update segment info in band_data
            band_data['segment_nqpoint'] = new_segment_nqpoint
            
            # Since we preserved special points, we can use the band_data for plotting
            band_data_for_plot = band_data
            logging.info(
                f"Downsampled from {original_n_qpoints} to {len(downsampled_phonons)} "
                "points while preserving special points"
            )
        else:
            band_data_for_plot = band_data

        colors_path = args.colors
        if not os.path.exists(colors_path) and colors_path == 'elements-VESTA.ini.txt':
            script_dir_colors = os.path.join(
                os.path.dirname(os.path.abspath(__file__)), 'elements-VESTA.ini.txt'
            )
            if os.path.exists(script_dir_colors):
                colors_path = script_dir_colors
        element_colors = read_vesta_colors(colors_path)
        
        # Get band structure data
        q_distances, frequencies, element_weights_data = get_band_structure(
            band_data,
            frequency_scale_factor=scale_factor,
        )
        
        # Plot the phonon dispersion
        fig = plot_phonon_bands(
            q_distances,
            frequencies,
            element_weights_data,
            element_colors,
            method=args.method,
            band_data=band_data_for_plot,
            figure_size=(figure_width, figure_height),
            ylabel=axis_label,
            frequency_scale_factor=scale_factor,
            fmin=args.fmin,
            fmax=args.fmax,
        )
        
        # Save the figure with specified DPI
        logging.info(f"Saving figure to {args.output} with DPI={args.dpi}")
        fig.savefig(args.output, dpi=args.dpi, bbox_inches='tight')
        logging.info(f"Phonon dispersion plot saved as {args.output}")
        
        # Show the plot if display is enabled
        if not args.no_display:
            logging.info("Displaying plot")
            plt.show()
        
        logging.info("Script completed successfully")
    except Exception as e:
        logging.error(f"Error during script execution: {str(e)}", exc_info=True)
        sys.exit(1)