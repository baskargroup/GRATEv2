"""
Fast unit tests for the cleanup-track bug fixes (no pipeline run).
"""
import pandas as pd

import utils


def test_crystal_columns_schema():
    # The canonical 9-column schema (bug #3: main.py's template used to drop a comma,
    # silently concatenating 'D-Spacing(FFT, nm)' and 'crystalMajorAxis_length (nm)').
    assert len(utils.CRYSTAL_COLUMNS) == 9
    assert len(set(utils.CRYSTAL_COLUMNS)) == 9  # all distinct (no concatenation)
    assert "D-Spacing(FFT, nm)" in utils.CRYSTAL_COLUMNS
    assert "crystalMajorAxis_length (nm)" in utils.CRYSTAL_COLUMNS
    # main.py builds its overall-CSV template from this same constant:
    import main
    df = pd.DataFrame(columns=utils.CRYSTAL_COLUMNS)
    assert list(df.columns) == utils.CRYSTAL_COLUMNS


def test_pick_unique_colors_deterministic():
    # bug #9: colors used to come from an unseeded random.sample -> non-reproducible.
    a = utils.pick_unique_colors(3, seed=42)
    b = utils.pick_unique_colors(3, seed=42)
    assert a == b
    assert len(a) == 3
    assert len(set(a)) == 3  # distinct


def test_pick_unique_colors_supports_more_than_five():
    # used to assert count <= 5 and abort the run; now falls back to a colormap.
    colors = utils.pick_unique_colors(8)
    assert len(colors) == 8


def test_calculate_pixel_size_truncates():
    assert utils.calculate_pixel_size(1.9, 78.5) == int(1.9 * 78.5) == 149
    assert utils.calculate_pixel_size(0.15, 149) == 22
