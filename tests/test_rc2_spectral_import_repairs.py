import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from modules import spectra_core as spectrum


class SpectralImportRepairs(unittest.TestCase):
    def test_msp_and_mixed_mona_peak_lists(self):
        msp = "Name: ethanol\nNum Peaks: 3\n31 5\n31 100\n45 20"
        self.assertEqual(spectrum.spectra_mona_parse_msp_peaks(msp).values.tolist(),
                         [[31., 100.], [45., 20.]])
        mona = "31:100\n45 20"
        self.assertEqual(spectrum.spectra_mona_parse_peak_string(mona).values.tolist(),
                         [[31., 100.], [45., 20.]])

    def test_jcamp_uncompressed_tables_and_metadata_boundaries(self):
        peaks = "##PEAK TABLE=(XY..XY)\n1e2,3e-1;105,2\n##END=\n200 9"
        self.assertEqual(spectrum.spectra_parse_simple_jcamp_xy(peaks)[0].values.tolist(),
                         [[100., .3], [105., 2.]])
        xydata = "##DELTAX=4\n##XYDATA=(X++(Y..Y))\n100 1 2 3\n##END="
        self.assertEqual(spectrum.spectra_parse_simple_jcamp_xy(xydata)[0].values.tolist(),
                         [[100., 1.], [104., 2.], [108., 3.]])
        with self.assertRaisesRegex(ValueError, "uncompressed"):
            spectrum.spectra_parse_simple_jcamp_xy("##XYDATA=(X++(Y..Y))\n100 A2")

    def test_decimal_comma_import(self):
        stream = io.StringIO("100,5;1,2\n101,5;3,4\n")
        self.assertEqual(spectrum.spectra_read_numeric_table_file(stream)[0].values.tolist(),
                         [[100.5, 1.2], [101.5, 3.4]])

    def test_processed_loader_preserves_conflicts_for_the_versioned_grid(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "spectrum.csv"
            path.write_text("wavenumber,intensity\n100,1\n100,9\n101,2\n", encoding="utf-8")
            with patch.object(spectrum, "spectral_resolve_processed_spectrum_path", return_value=path):
                corrected = spectrum.spectral_load_processed_spectrum(path)
                legacy = spectrum.spectral_load_processed_spectrum(path, legacy_boundaries=True)
        self.assertEqual(len(corrected), 3)
        self.assertEqual(len(legacy), 2)
        with self.assertRaisesRegex(ValueError, "Conflicting intensities"):
            spectrum.spectral_interpolate_to_grid(corrected, 100, 101, 1)

    def test_fractional_grid_names_and_duplicate_axes(self):
        points = [100., 100.25, 100.5]
        lookup = spectrum.spectral_make_grid_descriptors(points, [1, 2, 3])
        self.assertEqual(list(lookup), ["IR_GRID_100", "IR_GRID_100.25", "IR_GRID_100.5"])
        self.assertEqual(spectrum.spectral_make_grid_descriptors(
            points, [1, 2, 3], legacy_boundaries=True,
        ), {"IR_GRID_100": 3.})
        with self.assertRaisesRegex(ValueError, "same length"):
            spectrum.spectral_make_grid_descriptors(points, [1, 2])
        for y in ([1, 9, 2], [9, 1, 2]):
            frame = pd.DataFrame({"wavenumber": [100, 100, 101], "intensity": y})
            with self.assertRaisesRegex(ValueError, "Conflicting intensities"):
                spectrum.spectral_interpolate_to_grid(frame, 100, 101, 1)
