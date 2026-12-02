"""
A dynamic footprint carries intensities, mapped to the model's bins by intensity_bin_dict.csv.

An intensity past the table takes the bin of the peril's largest intensity: the table's last row
stands for that much or more, not for no hazard. Intensity bin 0, which an intensity the table
leaves without a bin takes, is no damage, which damage bin 1 must then be.
"""
import numpy as np
import pandas as pd
import pytest

from oasislmf.pytools.getmodel.manager import encode_peril_id, get_intensity_bin_dict
from oasislmf.pytools.gulmc.common import haz_arr_type
from oasislmf.pytools.gulmc.manager import merge_dynamic_haz_records_per_bin
from oasislmf.utils.exceptions import OasisException
from tests.pytools.gulmc.test_blended_areaperil import A, B, BLENDED, blend_rows, gul_losses, make_dynamic, write_model
from tests.pytools.gulmc.test_rp_protection import SAMPLES, loses, loses_nothing


@pytest.fixture
def intensity_bins(tmp_path):
    """OSF up to intensity 5 (with a gap at 3), WTC only up to 2, so its row is padded."""
    pd.DataFrame([('OSF', 0, 1), ('OSF', 1, 2), ('OSF', 2, 3), ('OSF', 4, 4), ('OSF', 5, 5),
                  ('WTC', 0, 11), ('WTC', 1, 12), ('WTC', 2, 13)],
                 columns=['peril_id', 'intensity', 'intensity_bin']).to_csv(tmp_path / 'intensity_bin_dict.csv', index=False)
    return get_intensity_bin_dict(str(tmp_path))


def bins_of(intensity_bins, peril_id, intensities, intensity_adjustment=0):
    """The bin of each intensity, given one record at a time so that none is merged with another."""
    item = np.zeros(1, dtype=[('peril_id', np.int32)])[0]
    item['peril_id'] = encode_peril_id(peril_id)
    haz_pdf_record = np.zeros(1, dtype=haz_arr_type)
    n_bin_ids = intensity_bins[1].max() + 1
    bin_slot = np.full(n_bin_ids, -1, dtype=np.int64)
    haz_bin_id = np.empty(n_bin_ids, dtype=np.int32)
    haz_prob = np.empty(n_bin_ids, dtype=haz_pdf_record['probability'].dtype)
    bins = []
    for intensity in intensities:
        haz_pdf_record['intensity'] = intensity
        merge_dynamic_haz_records_per_bin(haz_pdf_record, 0, 1, item, intensity_adjustment, *intensity_bins,
                                          bin_slot, haz_bin_id, haz_prob)
        bins.append(int(haz_bin_id[0]))
    return bins


def test_an_intensity_past_the_table_takes_the_top_bin(intensity_bins):
    # 3 is a gap in the table and keeps the bin of intensity 0, as before
    assert bins_of(intensity_bins, 'OSF', [0, 1, 3, 5, 6, 1000]) == [1, 2, 1, 5, 5, 5]


def test_a_peril_with_a_shorter_table_takes_its_own_top_bin(intensity_bins):
    assert bins_of(intensity_bins, 'WTC', [0, 2, 3, 5, 1000]) == [11, 13, 13, 13, 13]


def test_a_negative_intensity_takes_the_bin_of_intensity_0(intensity_bins):
    # an adjustment for defences can take the intensity below 0
    assert bins_of(intensity_bins, 'OSF', [2, 4], intensity_adjustment=3) == [1, 2]


def without_a_bin_for_a(run_dir):
    """Leave the intensities make_dynamic's events reach A with (40 to 45) out of intensity_bin_dict.csv."""
    bin_dict_file = run_dir / 'static' / 'intensity_bin_dict.csv'
    bin_dict = pd.read_csv(bin_dict_file)
    bin_dict[~bin_dict['intensity'].between(40, 45)].to_csv(bin_dict_file, index=False)
    return run_dir


@pytest.mark.parametrize('sample_size', [0, SAMPLES])
def test_an_intensity_without_a_bin_loses_nothing(tmp_path, monkeypatch, sample_size):
    """An intensity the table leaves without a bin is no damage, samples and mean alike, whatever the
    vulnerability: every event reaches A only at such an intensity, and B at one with a bin."""
    run_dir = without_a_bin_for_a(make_dynamic(write_model(tmp_path / 'model', [(1, 1, A, 1, 1), (2, 2, B, 2, 1)]), 0))
    monkeypatch.chdir(run_dir)
    losses = gul_losses(run_dir, sample_size, dynamic_footprint=True).droplevel('event_id')

    assert loses_nothing(losses, 1)
    assert loses(losses, 2, sample_size)


@pytest.mark.parametrize('model', ['intensity-without-a-bin', 'blended'])
def test_no_damage_needs_damage_bin_1_to_be_zero(tmp_path, monkeypatch, model):
    """Where the model can give a loss of no damage, damage bin 1 must be the zero-damage bin [0, 0]."""
    if model == 'blended':
        run_dir = write_model(tmp_path / 'model', [(1, 1, BLENDED, 1, 1)], blend_rows([(1, A), (1, B)]))
    else:
        run_dir = without_a_bin_for_a(make_dynamic(write_model(tmp_path / 'model', [(1, 1, A, 1, 1)]), 0))
    damage_bins = pd.read_csv(run_dir / 'static' / 'damage_bin_dict.csv')
    damage_bins.loc[0, ['bin_to', 'interpolation']] = [0.05, 0.025]
    damage_bins.to_csv(run_dir / 'static' / 'damage_bin_dict.csv', index=False)
    (run_dir / 'static' / 'damage_bin_dict.bin').unlink()
    monkeypatch.chdir(run_dir)

    with pytest.raises(OasisException, match='damage bin 1 of the damage_bin_dict'):
        gul_losses(run_dir, dynamic_footprint=model != 'blended')
