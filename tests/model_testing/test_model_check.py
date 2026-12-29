import json
import os
import shutil
import zlib

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from oasis_data_manager.filestore.backends.local import LocalStorage
from ods_tools.oed.settings import Settings
from shapely.geometry import box

import oasislmf.computation.run.model as model_run
from oasislmf.cli.root import RootCmd
from oasislmf.pytools.converters.csvtobin.manager import csvtobin
from oasislmf.pytools.converters.data import TOOL_INFO
from oasislmf.pytools.getmodel.vulnerability import vulnerability_to_parquet
from oasislmf.computation.generate.losses import GenerateLossesDir
from oasislmf.computation.run.check import CheckModel
from oasislmf.lookup.builtin import write_sorted_lookup
from oasislmf.pytools.common.input_files import KEYS_DTYPE
from oasislmf.pytools.common.data import (correlations_dtype, damagebin_dtype, items_dtype, occurrence_dtype, oasis_float,
                                          vulnerability_dtype)
from oasislmf.pytools.getmodel.common import Event_dtype, EventIndexBin_dtype, EventIndexBinZ_dtype, FootprintHeader
from oasislmf.pytools.getmodel.manager import VulnerabilityIndex_dtype
from oasislmf.pytools.getmodel.structure import create_getmodel_structure
from oasislmf.pytools.gul.structure import create_gulpy_structure
from oasislmf.pytools.gulmc.structure import create_gulmc_structure
from oasislmf.utils.exceptions import OasisException
from oasislmf.validation.model_check import CheckReport, run_model_check
from oasislmf.validation.model_check.model_files import load_vulnerability, scan_footprint
from tests.computation.data.common import MIN_LOC

MODEL_SETTINGS = {
    'model_settings': {
        'event_set': {'name': 'Event Set', 'desc': 'Event set', 'default': 'p', 'options': [
            {'id': 'p', 'desc': 'Probabilistic', 'valid_occurrence_ids': ['lt']}]},
        'event_occurrence_id': {'name': 'Occurrence', 'desc': 'Occurrence', 'default': 'lt', 'options': [{'id': 'lt', 'desc': 'Long term'}]},
    },
    'lookup_settings': {'supported_perils': [{'id': 'WTC', 'desc': 'Wind'}]},
}
ANALYSIS_SETTINGS = {
    'model_settings': {'event_set': 'p', 'event_occurrence_id': 'lt'},
    'gul_output': True,
    'gul_summaries': [{'id': 1, 'ord_output': {'alt_period': True}}],
}


def default_model():
    return {
        'damage_bins': [(1, 0., 0., 0., 1), (2, 0., .5, .25, 1), (3, .5, 1., .75, 1)],
        'vulnerability': [(1, 1, 1, .8), (1, 1, 2, .2), (1, 2, 2, .5), (1, 2, 3, .5)],
        'num_damage_bins': 3,
        'num_intensity_bins': 2,
        'footprint': {1: [(10, 1, 1.)], 2: [(10, 2, .6), (10, 1, .4), (20, 2, 1.)]},
        'footprint_order': None,
        'events_p': [1, 2],
        'occurrence_lt': [(1, 1, 0), (2, 2, 0)],
        'no_of_periods': 2,
        'items': [(1, 1, 10, 1, 1), (2, 2, 20, 1, 2)],
        'coverages': [100., 200.],
        'keys': [(1, 'WTC', 1, 10, 1), (2, 'WTC', 1, 20, 1)],
    }


def write_run_dir(root, model):
    static, inputs = root / 'static', root / 'input'
    static.mkdir()
    inputs.mkdir()

    if model.get('damage_bins') is not None:
        np.array(model['damage_bins'], dtype=damagebin_dtype).tofile(static / 'damage_bin_dict.bin')
    write_vulnerability(static, model, model.get('vulnerability_format', 'bin'))

    index = []
    with open(static / 'footprint.bin', 'wb') as f:
        np.array([(model['num_intensity_bins'], 1)], dtype=FootprintHeader).tofile(f)
        offset = FootprintHeader.itemsize
        for event_id in model['footprint_order'] or sorted(model['footprint']):
            rows = np.array(model['footprint'][event_id], dtype=Event_dtype)
            rows.tofile(f)
            index.append((event_id, offset, rows.nbytes))
            offset += rows.nbytes
    np.array(index, dtype=EventIndexBin_dtype).tofile(static / 'footprint.idx')

    np.array(model['events_p'], dtype=np.int32).tofile(static / 'events_p.bin')
    with open(static / 'occurrence_lt.bin', 'wb') as f:
        np.array([0, model['no_of_periods']], dtype=np.int32).tofile(f)
        np.array(model['occurrence_lt'], dtype=occurrence_dtype).tofile(f)

    for name, file_type in [('aggregate_vulnerability', 'aggregatevulnerability'), ('weights', 'weights'), ('lossfactors', 'lossfactors'),
                            ('returnperiods', 'returnperiods'), ('periods', 'periods')]:
        if model.get(name) is not None:
            write_with_converter(root, static / f'{name}.bin', file_type, model[name])
    if model.get('amplifications') is not None:
        write_with_converter(root, inputs / 'amplifications.bin', 'amplifications', model['amplifications'])

    if model.get('items') is not None:
        np.array(model['items'], dtype=items_dtype).tofile(inputs / 'items.bin')
    np.array(model['coverages'], dtype=oasis_float).tofile(inputs / 'coverages.bin')
    pd.DataFrame(model['keys'], columns=['LocID', 'PerilID', 'CoverageTypeID', 'AreaPerilID', 'VulnerabilityID']).to_csv(
        inputs / 'keys.csv', index=False)
    if model.get('keys_errors') is not None:
        pd.DataFrame(model['keys_errors'], columns=['LocID', 'PerilID', 'CoverageTypeID', 'Status', 'Message']).to_csv(
            inputs / 'keys-errors.csv', index=False)
    for src, dst in model.get('rename_files', {}).items():
        os.rename(root / src, root / dst)
    for name, data in model.get('raw_files', {}).items():
        if data is None:
            os.remove(root / name)
        else:
            with open(root / name, 'ab' if name in model.get('append_files', ()) else 'wb') as f:
                f.write(data)
    return static


def write_with_converter(root, file_out, file_type, rows):
    csv_fp = root / f'{file_type}.csv'
    pd.DataFrame(rows, columns=list(TOOL_INFO[file_type]['dtype'].names)).to_csv(csv_fp, index=False)
    csvtobin(csv_fp, file_out, file_type)


def write_vulnerability(static, model, vulnerability_format):
    rows = np.array(model['vulnerability'], dtype=vulnerability_dtype)
    if vulnerability_format == 'csv':
        pd.DataFrame(rows).to_csv(static / 'vulnerability.csv', index=False)
        return
    if vulnerability_format == 'bin':
        with open(static / 'vulnerability.bin', 'wb') as f:
            np.array([model['num_damage_bins']], dtype=np.int32).tofile(f)
            rows.tofile(f)
        return
    csv_fp = static.parent / 'vulnerability_src.csv'
    pd.DataFrame(rows).to_csv(csv_fp, index=False)
    idx = static / 'vulnerability.idx' if vulnerability_format in ('idx', 'zip') else None
    csvtobin(csv_fp, static / 'vulnerability.bin', 'vulnerability', idx_file_out=idx, max_damage_bin_idx=model['num_damage_bins'],
             no_validation=True, suppress_int_bin_checks=True, zip_files=vulnerability_format == 'zip')
    if vulnerability_format == 'parquet':
        vulnerability_to_parquet(str(static))
        os.remove(static / 'vulnerability.bin')


def run_check(tmp_path, model=None, analysis_settings=None, model_settings=None, **kwargs):
    static = write_run_dir(tmp_path, model or default_model())
    analysis_settings = ANALYSIS_SETTINGS if analysis_settings is None else analysis_settings
    model_settings = MODEL_SETTINGS if model_settings is None else model_settings
    merged = merge_settings(analysis_settings, model_settings)
    return run_model_check(CheckReport(), str(tmp_path), LocalStorage(str(static)), analysis_settings, model_settings, merged, **kwargs)


def merge_settings(analysis_settings, model_settings):
    settings = Settings()
    settings.add_settings(analysis_settings, 'user')
    settings.add_settings(model_settings)
    return settings.get_settings()


def checks(report, level=None):
    return {f.check for f in report.findings if level is None or f.level == level}


def test_report_more_counts_the_example_values_left_out():
    report = CheckReport()
    report.warning('items', 'items on two areaperils', [30, 40], count=18, examples_total=2)
    report.warning('rows', 'rows', list(range(15)))
    items, rows = report.findings
    assert (items.count, items.more, rows.count, rows.more) == (18, 0, 15, 5)
    text = report.format()
    assert '    e.g. 30, 40\n' in text
    assert text.count('+5 more') == 1 and text.count('more') == 1


def test_clean_model_passes(tmp_path):
    report = run_check(tmp_path)
    assert not report.errors and not report.warnings, report.format()
    assert 'items.vulnerability_exists' in report.passed
    assert 'footprint.probability_sum' in report.passed


def test_item_vulnerability_missing_from_model(tmp_path):
    model = default_model()
    model['items'][1] = (2, 2, 20, 99, 2)
    report = run_check(tmp_path, model)
    finding = next(f for f in report.errors if f.check == 'items.vulnerability_exists')
    assert finding.examples == [99]


def test_item_vulnerability_in_conditional_vulnerability(tmp_path):
    model = default_model()
    model['items'][1] = (2, 2, 20, 99, 2)
    model['raw_files'] = {'static/conditional_vulnerability.csv': b'vulnerability_id,source_damage_bin,damage_bin,probability\n99,1,1,1\n'}
    report = run_check(tmp_path, model)
    assert 'items.vulnerability_exists' in report.passed, report.format()


def test_footprint_intensity_beyond_header(tmp_path):
    model = default_model()
    model['footprint'][1] = [(10, 3, 1.)]
    assert 'footprint.intensity_range' in checks(run_check(tmp_path, model), 'ERROR')


def test_footprint_non_contiguous_areaperil_and_bad_sum(tmp_path):
    model = default_model()
    model['footprint'][2] = [(10, 2, .6), (20, 2, 1.), (10, 1, .3)]
    errors = checks(run_check(tmp_path, model), 'ERROR')
    assert {'footprint.areaperil_contiguous', 'footprint.probability_sum'} <= errors


def test_unsorted_footprint_index(tmp_path):
    model = default_model()
    model['footprint_order'] = [2, 1]
    assert 'footprint.index_sorted' in checks(run_check(tmp_path, model), 'ERROR')


def test_vulnerability_damage_bins_and_probabilities(tmp_path):
    model = default_model()
    model['vulnerability'] = [(1, 1, 1, .8), (1, 1, 4, .1), (1, 2, 2, .5), (1, 2, 3, .5)]
    model['num_damage_bins'] = 4
    errors = checks(run_check(tmp_path, model), 'ERROR')
    assert {'vulnerability.damage_bin_dict', 'vulnerability.probability_sum'} <= errors


def test_damage_bins_out_of_order(tmp_path):
    model = default_model()
    model['damage_bins'] = [model['damage_bins'][0], model['damage_bins'][2], model['damage_bins'][1]]
    assert 'damage_bin_dict.contiguous' in checks(run_check(tmp_path, model), 'ERROR')


def test_occurrence_period_out_of_range(tmp_path):
    model = default_model()
    model['occurrence_lt'] = [(1, 1, 0), (2, 5, 0)]
    assert 'occurrence.period_range' in checks(run_check(tmp_path, model), 'ERROR')


def test_occurrence_event_not_in_event_set(tmp_path):
    model = default_model()
    model['occurrence_lt'] = model['occurrence_lt'] + [(99, 1, 0)]
    report = run_check(tmp_path, model)
    found = [f for f in report.findings if f.check == 'occurrence.events_in_event_set']
    assert len(found) == 1 and found[0].level == 'INFO' and found[0].examples == [99], report.format()


def test_event_set_file_missing(tmp_path):
    settings = {**ANALYSIS_SETTINGS, 'model_settings': {'event_set': 'h', 'event_occurrence_id': 'lt'}}
    errors = checks(run_check(tmp_path, analysis_settings=settings), 'ERROR')
    assert {'settings.run_inputs', 'settings.declared_options'} <= errors


def test_option_case_mismatch_is_warning(tmp_path):
    settings = {**ANALYSIS_SETTINGS, 'model_settings': {'event_set': 'P', 'event_occurrence_id': 'lt'}}
    report = run_check(tmp_path, analysis_settings=settings)
    assert 'settings.declared_options_case' in checks(report, 'WARNING')
    assert 'settings.run_inputs' not in checks(report, 'ERROR')


def test_items_not_hit_by_any_event(tmp_path):
    model = default_model()
    model['footprint'] = {1: [(10, 1, 1.)], 2: [(10, 2, 1.)]}
    finding = next(f for f in run_check(tmp_path, model).warnings if f.check == 'items.hit_by_events')
    assert finding.examples == [20]
    assert '66.7% of item TIV' in finding.message


def test_items_not_hit_list_their_areaperils(tmp_path):
    model = default_model()
    model['items'] = model['items'] + [(3, 3, 30, 1, 3), (4, 4, 30, 1, 4)]
    model['coverages'] = [100., 200., 300., 400.]
    report = run_check(tmp_path, model)
    finding = next(f for f in report.warnings if f.check == 'items.hit_by_events')
    assert (finding.count, finding.examples, finding.more) == (2, [30], 0)
    assert '... +' not in report.format()


def test_keys_peril_not_supported(tmp_path):
    model = default_model()
    model['keys'][0] = (1, 'ORF', 1, 10, 1)
    assert 'keys.supported_perils' in checks(run_check(tmp_path, model), 'WARNING')


@pytest.mark.parametrize('listed, errors', [('WW1', {'keys.supported_perils'}), ('WTC', set())])
def test_keys_perils_only_a_peril_group_covers_are_dropped_with_correlation_settings(tmp_path, listed, errors):
    """With correlation settings, get_gul_input_items keeps the items whose peril is a supported_perils id, without expanding groups."""
    model_settings = {**MODEL_SETTINGS, 'lookup_settings': {'supported_perils': [{'id': listed, 'desc': listed, 'peril_correlation_group': 1}]},
                      'model_settings': {**MODEL_SETTINGS['model_settings'], 'correlation_settings': [
                          {'peril_correlation_group': 1, 'damage_correlation_value': .5, 'hazard_correlation_value': 0.}]}}
    report = run_check(tmp_path, model_settings=model_settings)
    assert checks(report, 'ERROR') == errors, report.format()


def test_lookup_dict_vulnerability_missing(tmp_path):
    keys_dir = tmp_path / 'keys_data'
    keys_dir.mkdir()
    pd.DataFrame({'PERIL_ID': ['WTC', 'WTC'], 'CLASS': [1, 2], 'VULNERABILITY_ID': [1, 7]}).to_csv(keys_dir / 'vulnerability_dict.csv', index=False)
    lookup = {'keys_data_path': './', 'step_definition': {'vulnerability': {
        'type': 'merge', 'columns': ['peril_id', 'class'],
        'parameters': {'file_path': '%%KEYS_DATA_PATH%%/vulnerability_dict.csv', 'id_columns': ['vulnerability_id']}}}}
    with open(keys_dir / 'lookup.json', 'w') as f:
        json.dump(lookup, f)

    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    report = run_check(run_dir, lookup_config_json=str(keys_dir / 'lookup.json'))
    finding = next(f for f in report.warnings if f.check == 'lookup.vulnerability.vulnerability_id')
    assert finding.examples == [7]


@pytest.mark.parametrize('max_events', [None, 1])
def test_event_sampling(tmp_path, max_events):
    report = run_check(tmp_path, max_events=max_events)
    assert not report.errors


def write_settings(tmp_path):
    analysis_fp, model_fp = tmp_path / 'analysis_settings.json', tmp_path / 'model_settings.json'
    analysis_fp.write_text(json.dumps({**ANALYSIS_SETTINGS, 'model_name_id': 'test', 'model_supplier_id': 'test', 'number_of_samples': 1}))
    model_fp.write_text(json.dumps({**MODEL_SETTINGS, 'name': 'test', 'description': 'test'}))
    return str(analysis_fp), str(model_fp)


def test_check_model_step_on_existing_inputs(tmp_path):
    model = default_model()
    model['items'][1] = (2, 2, 20, 99, 2)
    write_run_dir(tmp_path, model)
    analysis_fp, model_fp = write_settings(tmp_path)
    step = CheckModel(model_data_dir=str(tmp_path / 'static'), check_inputs_dir=str(tmp_path / 'input'),
                      analysis_settings_json=analysis_fp, model_settings_json=model_fp, check_report_json=str(tmp_path / 'report.json'))
    with pytest.raises(OasisException, match='1 errors'):
        step.run()
    report = json.loads((tmp_path / 'report.json').read_text())
    assert [f['check'] for f in report['findings'] if f['level'] == 'ERROR'] == ['items.vulnerability_exists']
    assert sorted(os.listdir(tmp_path / 'input')) == ['coverages.bin', 'items.bin', 'keys.csv']


def test_check_model_does_not_write_through_to_existing_inputs(tmp_path):
    write_run_dir(tmp_path, default_model())
    np.array([1, 2], dtype=np.int32).tofile(tmp_path / 'input' / 'events.bin')
    (tmp_path / 'input' / 'events.csv').write_text('event_id\n1\n2\n')
    analysis_fp, model_fp = write_settings(tmp_path)
    analysis = json.loads(open(analysis_fp).read())
    open(analysis_fp, 'w').write(json.dumps({**analysis, 'event_ids': [2]}))
    CheckModel(model_data_dir=str(tmp_path / 'static'), check_inputs_dir=str(tmp_path / 'input'),
               analysis_settings_json=analysis_fp, model_settings_json=model_fp).run()
    assert np.fromfile(tmp_path / 'input' / 'events.bin', dtype=np.int32).tolist() == [1, 2]
    assert (tmp_path / 'input' / 'events.csv').read_text() == 'event_id\n1\n2\n'


@pytest.mark.parametrize('data_source', ['user_data_dir', 'model_storage_json'])
def test_check_model_uses_run_model_data_sources(tmp_path, data_source):
    write_run_dir(tmp_path, default_model())
    analysis_fp, model_fp = write_settings(tmp_path)
    kwargs = {'check_inputs_dir': str(tmp_path / 'input'), 'analysis_settings_json': analysis_fp, 'model_settings_json': model_fp}
    if data_source == 'user_data_dir':
        (tmp_path / 'user').mkdir()
        os.rename(tmp_path / 'static' / 'events_p.bin', tmp_path / 'user' / 'events_p.bin')
        with pytest.raises(OasisException):
            CheckModel(model_data_dir=str(tmp_path / 'static'), **kwargs).run()
        kwargs.update(model_data_dir=str(tmp_path / 'static'), user_data_dir=str(tmp_path / 'user'))
    else:
        storage_fp = tmp_path / 'model_storage.json'
        storage_fp.write_text(json.dumps({'storage_class': 'oasis_data_manager.filestore.backends.local.LocalStorage',
                                          'options': {'root_dir': str(tmp_path / 'static')}}))
        kwargs['model_storage_json'] = str(storage_fp)
    report = CheckModel(**kwargs).run()
    assert not report.errors, report.format()


@pytest.mark.parametrize('model_check, check_fails, expected', [
    (False, False, ['GenerateFiles', 'GenerateLosses']),
    (True, False, ['GenerateFiles', 'CheckModel', 'GenerateLosses']),
    (True, True, ['GenerateFiles', 'CheckModel']),
])
def test_run_model_check_option(tmp_path, monkeypatch, model_check, check_fails, expected):
    calls = []

    def fake_run(name, fail=False):
        def run(self):
            calls.append(name)
            if name == 'CheckModel':
                assert self.check_inputs_dir == os.path.join(str(tmp_path / 'run'), 'input')
            if fail:
                raise OasisException('Model check failed')
        return run

    monkeypatch.setattr(model_run, 'get_exposure_data', lambda *args, **kwargs: None)
    monkeypatch.setattr(model_run.GenerateFiles, 'run', fake_run('GenerateFiles'))
    monkeypatch.setattr(model_run.CheckModel, 'run', fake_run('CheckModel', check_fails))
    monkeypatch.setattr(model_run.GenerateLosses, 'run', fake_run('GenerateLosses'))
    (tmp_path / 'model_data').mkdir()
    analysis_fp, model_fp = write_settings(tmp_path)

    run = model_run.RunModel(model_run_dir=str(tmp_path / 'run'), model_data_dir=str(tmp_path / 'model_data'),
                             analysis_settings_json=analysis_fp, model_settings_json=model_fp, model_check=model_check)
    if check_fails:
        with pytest.raises(OasisException):
            run.run()
    else:
        run.run()
    assert calls == expected


def with_second_vulnerability(model):
    model['vulnerability'] = model['vulnerability'] + [(2, 1, 1, 1.), (2, 2, 3, 1.)]
    return model


@pytest.mark.parametrize('vulnerability_format', ['bin', 'csv', 'idx', 'parquet'])
@pytest.mark.parametrize('full_model', [False, True])
def test_vulnerability_formats(tmp_path, vulnerability_format, full_model):
    model = with_second_vulnerability(default_model())
    model['vulnerability_format'] = vulnerability_format
    report = run_check(tmp_path, model, full_model=full_model)
    assert not report.errors and not report.warnings, report.format()

    vuln = load_vulnerability(CheckReport(), LocalStorage(str(tmp_path / 'static')), None if full_model else [1])
    expected = [r for r in model['vulnerability'] if full_model or r[0] == 1]
    np.testing.assert_allclose(np.sort(vuln.rows).tolist(), sorted(expected), rtol=1e-6)
    assert vuln.available_ids.tolist() == [1, 2]
    assert vuln.num_damage_bins == 3


@pytest.mark.parametrize('raw_files, append_files, ids_known', [
    ({'static/vulnerability.bin': b'\x00\x00\x00'}, ('static/vulnerability.bin',), False),
    ({'static/vulnerability.idx': np.array([(1, 4, 64, 0)], dtype=VulnerabilityIndex_dtype).tobytes()}, (), True),
])
def test_vulnerability_file_corrupt(tmp_path, raw_files, append_files, ids_known):
    model = default_model()
    model['raw_files'], model['append_files'] = raw_files, append_files
    report = run_check(tmp_path, model)
    assert 'vulnerability.format' in checks(report, 'ERROR')
    assert ('items.vulnerability_exists' in report.passed) == ids_known
    assert 'vulnerability.probability_sum' not in report.passed


def test_vulnerability_idx_past_end_of_bin(tmp_path):
    model = default_model()
    model['vulnerability_format'] = 'idx'
    model['raw_files'] = {'static/vulnerability.idx': np.array([(1, 4 + 12 * 100, 24, 0)], dtype=VulnerabilityIndex_dtype).tobytes()}
    report = run_check(tmp_path, model)
    finding = next(f for f in report.errors if f.check == 'vulnerability.idx_range')
    assert finding.examples == [1]


@pytest.mark.parametrize('names', ['uncompressed', 'zipped'])
@pytest.mark.parametrize('full_model', [False, True])
def test_vulnerability_zipped_is_read_as_the_run_reads_it(tmp_path, names, full_model):
    model = default_model()
    model['vulnerability_format'] = 'zip'
    model['vulnerability'] = model['vulnerability'][:3] + [(1, 2, 3, .4)]
    if names == 'zipped':
        model['rename_files'] = {'static/vulnerability.bin': 'static/vulnerability.bin.z',
                                 'static/vulnerability.idx': 'static/vulnerability.idx.z'}
    report = run_check(tmp_path, model, full_model=full_model)
    assert checks(report, 'ERROR') == {'vulnerability.probability_sum'}, report.format()
    assert next(f for f in report.errors if f.check == 'vulnerability.probability_sum').examples == ['vuln 1 intensity 2: 0.900000']


def test_vulnerability_zipped_block_that_does_not_decompress(tmp_path):
    model = default_model()
    model['vulnerability_format'] = 'zip'
    static = write_run_dir(tmp_path, model)
    data = bytearray((static / 'vulnerability.bin').read_bytes())
    data[-4:] = b'\xff\xff\xff\xff'
    (static / 'vulnerability.bin').write_bytes(bytes(data))
    report = run_model_check(CheckReport(), str(tmp_path), LocalStorage(str(static)), ANALYSIS_SETTINGS, MODEL_SETTINGS,
                             merge_settings(ANALYSIS_SETTINGS, MODEL_SETTINGS))
    assert 'vulnerability.format' in checks(report, 'ERROR')


def test_vulnerability_lone_zipped_file_is_ignored(tmp_path):
    model = default_model()
    model['raw_files'] = {'static/vulnerability.bin.z': np.array([3], dtype=np.int32).tobytes()}
    report = run_check(tmp_path, model)
    assert 'vulnerability.zipped_pair' in checks(report, 'WARNING')
    assert not report.errors, report.format()


def test_vulnerability_missing(tmp_path):
    model = default_model()
    model['raw_files'] = {'static/vulnerability.bin': None}
    assert 'vulnerability.exists' in checks(run_check(tmp_path, model), 'ERROR')


def test_vulnerability_parquet_with_fewer_intensity_bins_than_the_footprint(tmp_path):
    model = default_model()
    model['vulnerability_format'] = 'parquet'
    model['num_intensity_bins'] = 3
    report = run_check(tmp_path, model)
    # get_vulns pads the missing intensity bin with zeros, which damage bin 1 = [0, 0] turns into zero loss
    assert not report.errors, report.format()
    assert 'vulnerability.intensity_coverage' in checks(report, 'INFO')


def test_vulnerability_row_errors(tmp_path):
    model = default_model()
    model['vulnerability'] = [(1, 1, 1, 1.5), (1, 1, 2, -.5), (1, 1, 0, 0.), (1, 1, 4, 0.),
                              (1, 2, 2, .5), (1, 2, 3, .5), (1, 2, 3, 0.), (1, 0, 1, 1.), (1, 3, 1, 1.)]
    report = run_check(tmp_path, model)
    assert {'vulnerability.damage_bin_min', 'vulnerability.damage_bin_header', 'vulnerability.damage_bin_dict',
            'vulnerability.intensity_bin_min', 'vulnerability.probability_range', 'vulnerability.duplicates'} <= checks(report, 'ERROR')
    assert 'vulnerability.intensity_bin_max' in checks(report, 'WARNING')


@pytest.mark.parametrize('first_bin, level', [((1, 0., 0., 0., 1), 'INFO'), ((1, 0., .1, .05, 1), 'ERROR')])
def test_vulnerability_undefined_intensity(tmp_path, first_bin, level):
    model = default_model()
    model['damage_bins'] = [first_bin, (2, model['damage_bins'][0][2] if level == 'INFO' else .1, .5, .3, 1), (3, .5, 1., .75, 1)]
    model['vulnerability'] = [(1, 1, 1, .8), (1, 1, 2, .2)]
    report = run_check(tmp_path, model)
    assert 'vulnerability.intensity_coverage' in checks(report, level)
    assert ('damage_bin_dict.zero_bin' in checks(report, 'WARNING')) == (level == 'ERROR')


@pytest.mark.parametrize('hit_bin_3, level', [(False, 'INFO'), (True, 'ERROR')])
def test_vulnerability_undefined_intensity_only_an_error_where_hit(tmp_path, hit_bin_3, level):
    model = default_model()
    model['damage_bins'] = [(1, 0., .1, .05, 1), (2, .1, .5, .3, 1), (3, .5, 1., .75, 1)]
    model['num_intensity_bins'] = 3  # the vulnerability defines bins 1 and 2
    if hit_bin_3:
        model['footprint'][1] = [(10, 3, 1.)]
    report = run_check(tmp_path, model)
    finding = next(f for f in report.findings if f.check == 'vulnerability.intensity_coverage')
    assert (finding.level, finding.examples) == (level, [1])
    assert ('vulnerability.intensity_coverage' in checks(report, 'ERROR')) == hit_bin_3


@pytest.mark.parametrize('max_events, level', [(None, 'INFO'), (1, 'WARNING')])
def test_vulnerability_undefined_intensity_no_sampled_event_hits_is_a_warning(tmp_path, max_events, level):
    """Events left out of the sample may hit an item on the bin its function leaves undefined."""
    model = default_model()
    model['damage_bins'] = [(1, 0., .1, .05, 1), (2, .1, .5, .3, 1), (3, .5, 1., .75, 1)]
    model['num_intensity_bins'] = 3  # the vulnerability defines bins 1 and 2, and no event hits bin 3
    report = run_check(tmp_path, model, max_events=max_events)
    finding = next(f for f in report.findings if f.check == 'vulnerability.intensity_coverage')
    assert (finding.level, finding.examples) == (level, [1])
    assert not report.errors, report.format()


@pytest.mark.parametrize('full_model, defined_bins, level', [
    (True, (2,), 'ERROR'),
    (True, (1, 2), 'INFO'),
    (False, (2,), None),
], ids=['full_model_hit', 'full_model_not_hit', 'portfolio_only'])
def test_vulnerability_undefined_intensity_of_unused_function_with_full_model_check(tmp_path, full_model, defined_bins, level):
    """With --full-model-check, a function no item uses is compared with the intensity bins any checked row hits."""
    model = default_model()
    model['damage_bins'] = [(1, 0., .1, .05, 1), (2, .1, .5, .3, 1), (3, .5, 1., .75, 1)]
    model['num_intensity_bins'] = 3  # the events hit bins 1 and 2, and no event hits bin 3
    model['footprint'] = {1: [(10, 1, 1.)], 2: [(10, 2, .6), (10, 1, .4), (20, 2, 1.)]}
    model['vulnerability'] = [(1, 1, 1, .8), (1, 1, 2, .2), (1, 2, 2, .5), (1, 2, 3, .5), (1, 3, 3, 1.)] + [
        (5, b, 2, 1.) for b in defined_bins]
    report = run_check(tmp_path, model, full_model=full_model)
    found = {f.level: f.examples for f in report.findings if f.check == 'vulnerability.intensity_coverage'}
    assert found == ({level: [5]} if level else {}), report.format()


@pytest.mark.parametrize('item_vulns, aggregate, unsafe', [
    ((1, 2), None, []),
    ((2, 1), None, [1, 2]),
    ((100, 2), [(100, 1), (100, 2)], [2]),
], ids=['each_on_its_own_bins', 'swapped', 'aggregate'])
def test_vulnerability_undefined_intensity_is_checked_per_function(tmp_path, item_vulns, aggregate, unsafe):
    """As in PiWindAbsoluteDamage: function 1 defines intensity bins 1-2, function 2 bins 3-4, and each is only used on
    areaperils the events hit at the bins it defines, so no item is ever on an undefined intensity."""
    model = default_model()
    model['damage_bins'] = [(1, 0., .1, .05, 1), (2, .1, .5, .3, 1), (3, .5, 1., .75, 1)]
    model['vulnerability'] = [(1, 1, 1, 1.), (1, 2, 2, 1.), (2, 3, 2, 1.), (2, 4, 3, 1.)]
    model['num_intensity_bins'] = 4
    model['footprint'] = {1: [(10, 1, .5), (10, 2, .5)], 2: [(20, 3, .5), (20, 4, .5)]}
    model['items'] = [(1, 1, 10, item_vulns[0], 1), (2, 2, 20, item_vulns[1], 2)]
    model['keys'] = [(1, 'WTC', 1, 10, item_vulns[0]), (2, 'WTC', 1, 20, item_vulns[1])]
    if aggregate:
        model['aggregate_vulnerability'], model['weights'] = aggregate, [(10, 1, .5), (10, 2, .5), (20, 1, .5), (20, 2, .5)]
    report = run_check(tmp_path, model)
    levels = {f.level: f.examples for f in report.findings if f.check == 'vulnerability.intensity_coverage'}
    assert levels.get('ERROR', []) == unsafe, report.format()
    assert sorted(levels.get('INFO', [])) == sorted(set([1, 2]) - set(unsafe))


def test_damage_bin_dict_missing(tmp_path):
    model = default_model()
    model['damage_bins'] = None
    assert 'damage_bin_dict.exists' in checks(run_check(tmp_path, model), 'ERROR')


@pytest.mark.parametrize('damage_bins, errors, warnings', [
    ([(1, 0., 0., 0., 1), (2, .6, .5, .55, 1), (3, .6, 1., .8, 1)], {'damage_bin_dict.from_to', 'damage_bin_dict.interpolation'}, set()),
    ([(1, 0., 0., 0., 1), (2, 0., .6, .3, 1), (3, .5, 1., .75, 1), (4, 1., 1., 1., 9)], set(),
     {'damage_bin_dict.overlap', 'damage_bin_dict.damage_type'}),
])
def test_damage_bin_dict_values(tmp_path, damage_bins, errors, warnings):
    model = default_model()
    model['damage_bins'] = damage_bins
    report = run_check(tmp_path, model)
    assert errors <= checks(report, 'ERROR') and warnings <= checks(report, 'WARNING')


def test_damage_bin_dict_mixed_damage_types(tmp_path):
    """Each damage_type block restarting at 0 (as in PiWindBI) is not an overlap."""
    model = default_model()
    model['damage_bins'] = [(1, 0., 0., 0., 1), (2, 0., .5, .25, 1), (3, .5, 1., .75, 1),
                            (4, 0., 0., 0., 2), (5, 0., 1000., 500., 2), (6, 1000., 2000., 1500., 2),
                            (7, 0., 0., 0., 3), (8, 0., 73., 36.5, 3), (9, 50., 146., 98., 3)]
    report = run_check(tmp_path, model)
    overlap = [f for f in report.findings if f.check == 'damage_bin_dict.overlap']
    assert len(overlap) == 1 and overlap[0].examples == [9], report.format()
    assert 'damage_bin_dict.zero_bin_per_type' not in checks(report)


def test_damage_bin_dict_type_block_without_zero_bin(tmp_path):
    model = default_model()
    model['damage_bins'] = model['damage_bins'] + [(4, 0., 1000., 500., 2), (5, 1000., 2000., 1500., 2)]
    report = run_check(tmp_path, model)
    assert 'damage_bin_dict.zero_bin_per_type' in checks(report, 'INFO')
    assert 'damage_bin_dict.zero_bin' not in checks(report)


def test_damage_bin_dict_unknown_damage_types_are_read_as_the_default(tmp_path):
    """PiWind's dictionary carries the legacy interval_type codes, which the run reads as damage_type 0."""
    model = default_model()
    model['damage_bins'] = [(1, 0., 0., 0., 1203), (2, 0., .5, .25, 1200), (3, .5, 1., .75, 1202), (4, 1., 1., 1., 1203)]
    report = run_check(tmp_path, model)
    damage_type = [f for f in report.findings if f.check == 'damage_bin_dict.damage_type']
    assert len(damage_type) == 1 and damage_type[0].level == 'WARNING' and damage_type[0].examples == [1, 2, 3, 4]
    assert 'reads it as 0' in damage_type[0].message
    assert not checks(report) & {'damage_bin_dict.overlap', 'damage_bin_dict.zero_bin_per_type'}, report.format()


@pytest.mark.parametrize('dynamic', [False, True])
def test_footprint_intensity_zero_is_an_error_for_a_static_footprint(tmp_path, dynamic):
    model = default_model()
    model['footprint'][1] = [(10, 0, 1.)]
    assert 'footprint.intensity_range' in checks(run_check(tmp_path, model, dynamic_footprint=dynamic), 'ERROR')


def write_dynamic_footprint(root, keys_format='csv'):
    """A stochastic dynamic footprint: event 1 affects the portfolio's section 1, event 2 only section 2."""
    static, inputs = root / 'static', root / 'input'
    static.mkdir()
    inputs.mkdir()
    (static / 'footprint_parquet_meta.json').write_text(json.dumps({'num_intensity_bins': 20, 'has_intensity_uncertainty': False}))
    pd.DataFrame({'event_id': [1, 2], 'section_id': [1, 2], 'rp_from': [10, 10], 'rp_to': [20, 20],
                  'interpolation': [.5, .5]}).to_parquet(static / 'event_definition.parquet')
    pd.DataFrame({'section_id': [1, 1, 1, 1, 2, 2], 'areaperil_id': [10, 10, 10, 10, 20, 20],
                  'return_period': [10, 10, 20, 20, 10, 20], 'intensity': [4, 6, 8, 12, 5, 9],
                  'probability': [.5, .5, .5, .5, 1., 1.]}).to_parquet(static / 'hazard_case.parquet')
    pd.DataFrame({'section_id': [1]}).to_csv(inputs / 'sections.csv', index=False)
    keys = pd.DataFrame({'AreaPerilID': [10]})
    keys.to_csv(inputs / 'keys.csv', index=False) if keys_format == 'csv' else keys.to_parquet(inputs / 'keys.parquet')
    return LocalStorage(str(static))


@pytest.mark.parametrize('dynamic', [True, False])
def test_dynamic_footprint_rows_are_checked_as_the_run_bins_them(tmp_path, dynamic):
    report = CheckReport()
    summary = scan_footprint(report, write_dynamic_footprint(tmp_path), str(tmp_path), [1, 2], dynamic=dynamic)
    assert not checks(report) & {'footprint.duplicates', 'footprint.intensity_range', 'footprint.events_present'}, report.format()
    assert next(f for f in report.findings if f.check == 'footprint.events_outside_portfolio').examples == [2]
    assert summary.events_checked == 1
    assert checks(report, 'ERROR') == (set() if dynamic else {'footprint.dynamic_option'}), report.format()


def test_dynamic_footprint_is_given_the_portfolio_areaperils(tmp_path):
    # generated keys are parquet by default, so input/keys.csv, which the footprint reads when not given them, is not there
    report = CheckReport()
    summary = scan_footprint(report, write_dynamic_footprint(tmp_path, keys_format='parquet'), str(tmp_path), [1, 2],
                             portfolio_areaperils=np.array([10]), dynamic=True)
    assert not report.errors, report.format()
    assert summary.events_checked == 1 and summary.hit_areaperils.tolist() == [10]


@pytest.mark.parametrize('event_ids, max_events, level', [([2], None, 'ERROR'), ([2, 1], 1, 'WARNING')])
def test_dynamic_footprint_no_event_affects_the_portfolio(tmp_path, event_ids, max_events, level):
    """Event 2 only affects section 2, which the portfolio does not have, so every loss is zero (if the sample is every event)."""
    report = CheckReport()
    summary = scan_footprint(report, write_dynamic_footprint(tmp_path), str(tmp_path), event_ids, portfolio_areaperils=np.array([10]),
                             dynamic=True, max_events=max_events)
    assert summary.events_checked == 0
    finding = next(f for f in report.findings if f.check == 'footprint.events_outside_portfolio')
    assert (finding.level, finding.examples) == (level, [2])


def test_dynamic_footprint_reads_inputs_from_run_dir(tmp_path, monkeypatch):
    static, inputs = tmp_path / 'static', tmp_path / 'input'
    static.mkdir()
    inputs.mkdir()
    (static / 'footprint_parquet_meta.json').write_text(json.dumps({'num_intensity_bins': 2, 'has_intensity_uncertainty': False}))
    pd.DataFrame({'event_id': [1], 'section_id': [1], 'rp_from': [10], 'rp_to': [20], 'interpolation': [.5]}).to_parquet(
        static / 'event_definition.parquet')
    pd.DataFrame({'section_id': [1, 1], 'areaperil_id': [10, 10], 'return_period': [10, 20], 'intensity': [4, 8]}).to_parquet(
        static / 'hazard_case.parquet')
    pd.DataFrame({'section_id': [1]}).to_csv(inputs / 'sections.csv', index=False)
    pd.DataFrame({'AreaPerilID': [10]}).to_csv(inputs / 'keys.csv', index=False)
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    report = CheckReport()
    summary = scan_footprint(report, LocalStorage(str(static)), str(tmp_path), [1], dynamic=True)
    assert not report.errors, report.format()
    assert summary.events_checked == 1
    assert os.getcwd() == str(elsewhere)


def write_zipped_footprint(static, footprint, order, num_intensity_bins):
    index = []
    with open(static / 'footprint.bin.z', 'wb') as f:
        np.array([(num_intensity_bins, 1)], dtype=FootprintHeader).tofile(f)
        offset = FootprintHeader.itemsize
        for event_id in order:
            data = zlib.compress(np.array(footprint[event_id], dtype=Event_dtype).tobytes())
            f.write(data)
            index.append((event_id, offset, len(data)))
            offset += len(data)
    np.array(index, dtype=EventIndexBin_dtype).tofile(static / 'footprint.idx.z')


def check_written_run_dir(tmp_path, **kwargs):
    return run_model_check(CheckReport(), str(tmp_path), LocalStorage(str(tmp_path / 'static')), ANALYSIS_SETTINGS, MODEL_SETTINGS,
                           merge_settings(ANALYSIS_SETTINGS, MODEL_SETTINGS), **kwargs)


@pytest.mark.parametrize('zipped_order, expected', [([1, 2], set()), ([2, 1], {'footprint.index_sorted'})])
def test_footprint_index_checked_is_the_one_the_run_reads(tmp_path, zipped_order, expected):
    model = default_model()
    model['footprint_order'] = [2, 1]  # footprint.idx is unsorted, but the run reads footprint.bin.z and footprint.idx.z
    static = write_run_dir(tmp_path, model)
    write_zipped_footprint(static, model['footprint'], zipped_order, model['num_intensity_bins'])
    report = check_written_run_dir(tmp_path)
    assert checks(report, 'ERROR') == expected, report.format()
    if expected:
        assert 'footprint.idx.z' in next(f for f in report.errors if f.check == 'footprint.index_sorted').message


def test_footprint_index_with_uncompressed_sizes(tmp_path):
    model = default_model()
    static = write_run_dir(tmp_path, model)
    header = np.fromfile(static / 'footprint.bin', dtype=FootprintHeader, count=1)
    header['has_intensity_uncertainty'] |= 2  # footprint.idx entries also carry the uncompressed size
    data = bytearray((static / 'footprint.bin').read_bytes())
    data[:FootprintHeader.itemsize] = header.tobytes()
    (static / 'footprint.bin').write_bytes(bytes(data))
    idx = np.fromfile(static / 'footprint.idx', dtype=EventIndexBin_dtype)
    idx_z = np.zeros(len(idx), dtype=EventIndexBinZ_dtype)
    for name in ('event_id', 'offset', 'size'):
        idx_z[name] = idx[name]
    idx_z['d_size'] = idx['size']
    idx_z.tofile(static / 'footprint.idx')
    report = check_written_run_dir(tmp_path)
    assert not report.errors, report.format()
    assert {'footprint.index_sorted', 'footprint.index_unique'} <= set(report.passed)


def test_footprint_index_is_checked_without_an_events_file(tmp_path):
    model = default_model()
    model['footprint_order'] = [2, 1]
    settings = {**ANALYSIS_SETTINGS, 'model_settings': {'event_set': 'h', 'event_occurrence_id': 'lt'}}  # no events_h.bin
    report = run_check(tmp_path, model, analysis_settings=settings)
    assert 'footprint.events' in checks(report, 'WARNING')
    assert {'settings.run_inputs', 'footprint.index_sorted'} <= checks(report, 'ERROR'), report.format()


def test_footprint_hit_bins_are_packed_per_areaperil(tmp_path):
    """One bit per areaperil and intensity bin: a bool per bin takes 1 GB for 10M areaperils and 100 bins."""
    model = default_model()
    model['num_intensity_bins'] = 20
    model['footprint'] = {1: [(10, 1, 1.)], 2: [(10, 9, .6), (10, 17, .4), (20, 20, 1.)]}
    static = write_run_dir(tmp_path, model)
    summary = scan_footprint(CheckReport(), LocalStorage(str(static)), str(tmp_path), [1, 2], portfolio_areaperils=np.array([10, 20, 30]))
    assert summary.areaperil_hit_bins.dtype == np.uint8 and summary.areaperil_hit_bins.shape == (3, 3)
    assert [np.flatnonzero(row).tolist() for row in np.unpackbits(summary.areaperil_hit_bins, axis=1)] == [[1, 9, 17], [20], []]


def write_parquet_footprint(static, footprint, num_intensity_bins):
    """A footprint.parquet with each event's rows in the order given (the bin to parquet converter sorts them by areaperil)."""
    for event_id, rows in footprint.items():
        event_dir = static / 'footprint.parquet' / f'event_id={event_id}'
        event_dir.mkdir(parents=True)
        pd.DataFrame(np.array(rows, dtype=Event_dtype)).to_parquet(event_dir / 'part-0.parquet', index=False)
    (static / 'footprint_parquet_meta.json').write_text(json.dumps({'num_intensity_bins': num_intensity_bins, 'has_intensity_uncertainty': True}))


@pytest.mark.parametrize('full_model', [False, True])
def test_parquet_footprint_rows_outside_the_portfolio_are_dropped_as_the_run_drops_them(tmp_path, full_model):
    """gulmc opens a parquet footprint with the portfolio's areaperils, so it never sees areaperil 30 splitting the rows of 20."""
    model = default_model()
    model['footprint'] = {1: [(10, 1, 1.)], 2: [(20, 1, .5), (30, 2, 1.), (20, 2, .5)]}
    static = write_run_dir(tmp_path, model)
    write_parquet_footprint(static, model['footprint'], model['num_intensity_bins'])
    report = check_written_run_dir(tmp_path, full_model=full_model)
    expected = {'footprint.areaperil_contiguous', 'footprint.probability_sum'} if full_model else set()
    assert checks(report, 'ERROR') == expected, report.format()
    assert 'items.hit_by_events' in report.passed


def test_footprint_row_problems(tmp_path):
    model = default_model()
    model['footprint'] = {1: [(0, 1, 1.), (10, 1, 1.)], 2: [(10, 2, .5), (10, 2, .5), (20, 2, 1.)]}
    model['footprint_order'] = [1, 1, 2]
    model['events_p'] = [1, 2, 3]
    report = run_check(tmp_path, model, full_model=True)
    assert {'footprint.duplicates', 'footprint.index_unique'} <= checks(report, 'ERROR')
    assert {'footprint.areaperil_zero', 'footprint.events_present', 'occurrence.events_covered'} <= checks(report, 'WARNING')
    events_present = next(f for f in report.findings if f.check == 'footprint.events_present')
    assert events_present.message.startswith('1 of the 3 checked events') and events_present.examples == [3]


@pytest.mark.parametrize('full_model', [False, True])
def test_footprint_rows_checked_are_the_portfolio_areaperils(tmp_path, full_model):
    model = default_model()
    # areaperil 30, which no item uses, has every row problem, and splits the rows of 20, which an item uses
    model['footprint'] = {1: [(10, 1, .5), (10, 2, .5), (30, 1, .5), (30, 1, .2), (30, 5, .1)], 2: [(20, 1, 1.), (30, 2, 1.), (20, 2, 1.)]}
    report = run_check(tmp_path, model, full_model=full_model)
    expected = {'footprint.areaperil_contiguous'}
    if full_model:
        expected |= {'footprint.intensity_range', 'footprint.probability_sum', 'footprint.duplicates'}
    assert checks(report, 'ERROR') == expected, report.format()


def test_footprint_cannot_load(tmp_path):
    model = default_model()
    model['raw_files'] = {'static/footprint.bin': None, 'static/footprint.idx': None}
    report = run_check(tmp_path, model)
    assert 'footprint.load' in checks(report, 'ERROR')
    assert 'items.hit_by_events' not in checks(report) | set(report.passed)


def test_no_item_hit_by_any_event(tmp_path):
    model = default_model()
    model['footprint'] = {1: [(30, 1, 1.)], 2: [(30, 2, 1.)]}
    assert 'items.hit_by_events' in checks(run_check(tmp_path, model), 'ERROR')


def test_no_item_hit_by_sampled_events_is_warning(tmp_path):
    model = default_model()
    model['footprint'] = {1: [(30, 1, 1.)], 2: [(10, 1, 1.)]}
    report = run_check(tmp_path, model, max_events=1)
    assert 'items.hit_by_events' in checks(report, 'WARNING')
    assert not report.errors


@pytest.mark.parametrize('events, errors', [
    ([1, 2, 2, -1], {'events.duplicates', 'events.positive'}),
    ([], {'events.empty'}),
])
def test_events_file_problems(tmp_path, events, errors):
    model = default_model()
    model['events_p'] = events
    assert errors <= checks(run_check(tmp_path, model), 'ERROR')


def test_occurrence_header_truncated(tmp_path):
    model = default_model()
    model['raw_files'] = {'static/occurrence_lt.bin': np.array([0], dtype=np.int32).tobytes()}
    assert 'occurrence.format' in checks(run_check(tmp_path, model), 'ERROR')


@pytest.mark.parametrize('periods, level, check', [
    ([(1, .5), (2, .25)], 'WARNING', 'periods.weights_sum'),
    ([(1, .25), (2, .25), (3, .5)], 'ERROR', 'periods.format'),
])
def test_periods(tmp_path, periods, level, check):
    model = default_model()
    model['periods'] = periods
    assert check in checks(run_check(tmp_path, model), level)


@pytest.mark.parametrize('return_periods, valid', [([100, 10], True), ([10, 100], False)])
def test_return_periods(tmp_path, return_periods, valid):
    model = default_model()
    model['raw_files'] = {'static/returnperiods.bin': np.array(return_periods, dtype=np.int32).tobytes()}
    settings = {**ANALYSIS_SETTINGS, 'gul_summaries': [{'id': 1, 'ord_output': {'ept_full_uncertainty_aep': True}}]}
    report = run_check(tmp_path, model, analysis_settings=settings)
    assert ('returnperiods.format' in report.passed) == valid
    assert ('returnperiods.format' in checks(report, 'ERROR')) != valid


@pytest.mark.parametrize('aggregate, weights, errors, warnings', [
    ([(100, 1), (100, 2)], [(10, 1, .5), (10, 2, .5), (20, 1, 1.)], set(), set()),
    ([(100, 1), (100, 5)], [(10, 1, 1.)], {'aggregate_vulnerability.sub_ids'}, set()),
    ([(100, 1), (100, 2)], None, {'aggregate_vulnerability.weights'}, set()),
    ([(1, 2)], [(10, 2, 1.)], set(), {'aggregate_vulnerability.id_collision'}),
])
def test_aggregate_vulnerability(tmp_path, aggregate, weights, errors, warnings):
    model = with_second_vulnerability(default_model())
    model['aggregate_vulnerability'], model['weights'] = aggregate, weights
    agg_id = aggregate[0][0]
    model['items'] = [(1, 1, 10, agg_id, 1), (2, 2, 20, 1, 2)]
    report = run_check(tmp_path, model)
    assert checks(report, 'ERROR') == errors, report.format()
    assert warnings <= checks(report, 'WARNING')
    assert 'items.vulnerability_exists' in report.passed


@pytest.mark.parametrize('lossfactors, amplifications, expected', [
    ([(1, 1, 1.1), (2, 1, 1.2)], [(1, 1), (2, 2)], ('WARNING', 'amplifications.lossfactors')),
    ([(1, 1, 1.1)], None, ('ERROR', 'amplifications.exists')),
    (None, [(1, 1), (2, 1)], ('ERROR', 'amplifications.lossfactors')),
    ([(1, 1, 1.1)], 'non-contiguous', ('ERROR', 'amplifications.format')),
])
def test_amplifications(tmp_path, lossfactors, amplifications, expected):
    model = default_model()
    model['lossfactors'] = lossfactors
    if amplifications == 'non-contiguous':
        model['raw_files'] = {'input/amplifications.bin': np.array([0, 1, 1, 3, 1], dtype=np.int32).tobytes()}
    else:
        model['amplifications'] = amplifications
    level, check = expected
    assert check in checks(run_check(tmp_path, model, analysis_settings={**ANALYSIS_SETTINGS, 'pla': True}), level)


def test_amplifications_not_used_with_a_uniform_pla_factor(tmp_path):
    report = run_check(tmp_path, analysis_settings={**ANALYSIS_SETTINGS, 'pla': True, 'pla_uniform_factor': 1.1})
    assert not report.errors, report.format()
    assert 'amplifications.uniform_factor' in checks(report, 'INFO')


def test_amplifications_ignored_without_pla(tmp_path):
    model = default_model()
    model['amplifications'] = [(1, 1), (2, 2)]
    report = run_check(tmp_path, model)
    assert not report.errors and not report.warnings


def test_portfolio_input_problems(tmp_path):
    model = default_model()
    model['items'] = [(1, 1, 0, 1, 1), (2, 3, 20, 1, 2)]
    model['coverages'] = [0., 200.]
    model['keys'] = [(1, 'WTC', 1, 0, 1), (2, 'ORF', 1, 20, 0)]
    model['keys_errors'] = [(3, 'WTC', 1, 'fail', 'no areaperil'), (4, 'WTC', 1, 'nomatch', 'no areaperil')]
    model_settings = {**MODEL_SETTINGS, 'model_settings': {**MODEL_SETTINGS['model_settings'], 'correlation_settings': [
        {'peril_correlation_group': 1, 'damage_correlation_value': .5, 'hazard_correlation_value': 0.}]}}
    report = run_check(tmp_path, model, model_settings=model_settings)
    assert {'items.coverage_range', 'items.areaperil_zero', 'keys.areaperil_range', 'keys.vulnerability_range',
            'keys.supported_perils'} <= checks(report, 'ERROR')
    assert {'coverages.tiv', 'keys.lookup_failures'} <= checks(report, 'WARNING')
    lookup_failures = next(f for f in report.findings if f.check == 'keys.lookup_failures')
    assert lookup_failures.count == 2 and '"no areaperil": 2' in lookup_failures.examples


def test_keys_not_modelled_rows_are_not_lookup_failures(tmp_path):
    model = default_model()
    model['keys_errors'] = [(3, None, 1, 'notmodelled', 'QEQ;WSS not modelled'), (4, None, 1, 'notmodelled', 'QEQ;WSS not modelled'),
                            (5, 'WTC', 1, 'notatrisk', 'outside the model domain'), (6, 'WTC', 1, 'fail', 'no areaperil')]
    report = run_check(tmp_path, model)
    failures = next(f for f in report.warnings if f.check == 'keys.lookup_failures')
    assert (failures.count, failures.examples, failures.more) == (1, ['WTC fail: 1', '"no areaperil": 1'], 0)
    not_modelled = next(f for f in report.findings if f.check == 'keys.not_modelled')
    assert (not_modelled.level, not_modelled.count, not_modelled.more) == ('INFO', 3, 0)
    assert {'no peril notmodelled: 2', 'WTC notatrisk: 1', '"QEQ;WSS not modelled": 2'} <= set(not_modelled.examples)


def test_keys_only_not_modelled_rows_pass_the_lookup_failures_check(tmp_path):
    model = default_model()
    model['keys_errors'] = [(3, None, 1, 'notmodelled', 'QEQ;WSS not modelled')]
    report = run_check(tmp_path, model)
    assert 'keys.lookup_failures' in report.passed
    assert not report.errors and not report.warnings


def test_items_file_missing(tmp_path):
    model = default_model()
    model['items'] = None
    report = run_check(tmp_path, model)
    assert 'inputs.exists' in checks(report, 'ERROR')
    assert 'vulnerability.probability_sum' in report.passed


def test_coverages_file_missing(tmp_path):
    model = default_model()
    model['raw_files'] = {'input/coverages.bin': None}
    report = run_check(tmp_path, model)
    assert 'inputs.exists' in checks(report, 'ERROR')


def test_complex_model_keys_are_not_range_checked(tmp_path):
    model = default_model()
    model['raw_files'] = {'input/keys.csv': b'LocID,PerilID,CoverageTypeID,ModelData\n1,WTC,1,"{}"\n'}
    report = run_check(tmp_path, model)
    assert not checks(report) & {'keys.areaperil_range', 'keys.vulnerability_range'}
    assert not report.errors


def test_keys_parquet_is_read(tmp_path):
    model = default_model()
    model['keys'][0] = (1, 'ORF', 1, 10, 1)
    model['rename_files'] = {'input/keys.csv': 'keys_src.csv'}
    write_run_dir(tmp_path, model)
    pd.read_csv(tmp_path / 'keys_src.csv').to_parquet(tmp_path / 'input' / 'keys.parquet')
    report = run_model_check(CheckReport(), str(tmp_path), LocalStorage(str(tmp_path / 'static')), ANALYSIS_SETTINGS, MODEL_SETTINGS,
                             merge_settings(ANALYSIS_SETTINGS, MODEL_SETTINGS))
    assert 'keys.supported_perils' in checks(report, 'WARNING')


def test_lookup_dict_problems(tmp_path):
    keys_dir = tmp_path / 'keys_data'
    keys_dir.mkdir()
    pd.DataFrame({'AREA_PERIL_ID': [1, 2 ** 32], 'LAT': [0., 1.]}).to_csv(keys_dir / 'areaperil_dict.csv', index=False)
    pd.DataFrame({'PERIL_ID': ['WTC'], 'CLASS': [1]}).to_csv(keys_dir / 'no_id.csv', index=False)
    pd.DataFrame({'PERIL_ID': ['WTC', 'WTC'], 'AMPLIFICATION_ID': [1, 7]}).to_parquet(keys_dir / 'amplification_dict.parquet')
    lookup = {'keys_data_path': './', 'step_definition': {
        'peril': {'type': 'rtree', 'parameters': {'file_path': '%%KEYS_DATA_PATH%%/areaperil_dict.csv', 'id_columns': ['area_peril_id']}},
        'vulnerability': {'type': 'merge', 'parameters': {'file_path': '%%KEYS_DATA_PATH%%/no_id.csv', 'id_columns': ['vulnerability_id']}},
        'missing': {'type': 'merge', 'parameters': {'file_path': str(keys_dir / 'missing.csv'), 'id_columns': ['vulnerability_id']}},
        'amplification': {'type': 'merge', 'parameters': {'file_path': 'amplification_dict.parquet', 'file_type': 'parquet',
                                                          'id_columns': ['amplification_id']}},
        'class': {'type': 'merge', 'parameters': {'file_path': 'no_id.csv', 'id_columns': ['class']}},
        'split': {'type': 'split_loc_perils_covered', 'parameters': {}},
    }}
    with open(keys_dir / 'lookup.json', 'w') as f:
        json.dump(lookup, f)

    model = default_model()
    model['lossfactors'] = [(1, 1, 1.1)]
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    report = run_check(run_dir, model, lookup_config_json=str(keys_dir / 'lookup.json'))
    assert {'lookup.peril.areaperil_range', 'lookup.vulnerability.vulnerability_id', 'lookup.missing.exists'} <= checks(report, 'ERROR')
    assert next(f for f in report.warnings if f.check == 'lookup.amplification.amplification_id').examples == [7]
    assert not any(f.check.startswith(('lookup.class', 'lookup.split')) for f in report.findings)


def run_lookup_check(tmp_path, step_definition, model=None, model_settings=None, keys_data_path='./'):
    keys_dir = tmp_path / 'keys_data'
    with open(keys_dir / 'lookup.json', 'w') as f:
        json.dump({'keys_data_path': keys_data_path, 'step_definition': step_definition}, f)
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    return run_check(run_dir, model, model_settings=model_settings, lookup_config_json=str(keys_dir / 'lookup.json'))


def test_lookup_files_read_like_their_step(tmp_path):
    keys_dir = tmp_path / 'keys_data'
    keys_dir.mkdir()
    gpd.GeoDataFrame({'area_peril_id': [1, 2 ** 32]}, geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], crs='EPSG:4326').to_file(keys_dir / 'ap.gpkg')
    (keys_dir / 'vuln.csv').write_text('peril_id;vulnerability_id\nWTC;1\nWTC;7\n')
    (keys_dir / 'not_parquet.parquet').write_text('a,b\n1,2\n')
    report = run_lookup_check(tmp_path, {
        'peril': {'type': 'rtree', 'parameters': {'file_path': 'ap.gpkg', 'file_type': 'file', 'id_columns': ['area_peril_id']}},
        'vulnerability': {'type': 'merge', 'parameters': {'file_path': 'vuln.csv', 'id_columns': ['vulnerability_id'], 'sep': ';'}},
        'broken': {'type': 'merge', 'parameters': {'file_path': 'not_parquet.parquet', 'file_type': 'parquet',
                                                   'id_columns': ['vulnerability_id']}},
    })
    assert {'lookup.peril.areaperil_range', 'lookup.broken.read'} <= checks(report, 'ERROR')
    assert next(f for f in report.warnings if f.check == 'lookup.vulnerability.vulnerability_id').examples == [7]


def test_lookup_merge_step_parameters_are_not_passed_to_the_reader(tmp_path):
    keys_dir = tmp_path / 'keys_data'
    keys_dir.mkdir()
    pd.DataFrame({'postcode': ['A1', 'B2', 'C3'], 'area_peril_id': [10, 2 ** 32, 0]}).to_parquet(keys_dir / 'postcodes.parquet')
    report = run_lookup_check(tmp_path, {
        'postcode': {'type': 'merge', 'parameters': {'file_path': 'postcodes.parquet', 'file_type': 'parquet',
                                                     'id_columns': ['area_peril_id'], 'join_columns': ['postcode']}},
        'no_file_type': {'type': 'merge', 'parameters': {'file_path': 'postcodes.parquet', 'id_columns': ['area_peril_id']}},
    })
    assert 'lookup.postcode.read' not in checks(report), report.format()
    assert next(f for f in report.errors if f.check == 'lookup.postcode.areaperil_range').examples == [2 ** 32]
    # build_merge reads a file without file_type as csv, so this step fails at run time
    assert 'lookup.no_file_type.read' in checks(report, 'ERROR')


def test_lookup_sorted_lookup_step_is_read_from_its_directory(tmp_path):
    keys_dir = tmp_path / 'keys_data'
    keys_dir.mkdir()
    write_sorted_lookup(pd.DataFrame({'cell_id': [1, 2, 3], 'area_peril_id': [10, 2 ** 32, 0]}), str(keys_dir / 'cells'), 'cell_id')
    report = run_lookup_check(tmp_path, {'cells': {'type': 'sorted_lookup', 'parameters': {
        'file_path': 'cells', 'id_columns': 'area_peril_id'}}})
    assert 'lookup.cells.read' not in checks(report), report.format()
    assert next(f for f in report.errors if f.check == 'lookup.cells.areaperil_range').examples == [2 ** 32]


def test_lookup_ids_the_lookup_fails_are_not_checked(tmp_path):
    keys_dir = tmp_path / 'keys_data'
    keys_dir.mkdir()
    (keys_dir / 'dict.csv').write_text('peril_id,area_peril_id,vulnerability_id\nWTC,10,1\nWTC,0,0\nWTC,-1,-1\n')
    report = run_lookup_check(tmp_path, {'dict': {'type': 'merge', 'parameters': {
        'file_path': 'dict.csv', 'id_columns': ['area_peril_id', 'vulnerability_id']}}})
    assert not report.errors and not report.warnings, report.format()


def test_lookup_ids_that_are_not_whole_numbers(tmp_path):
    """Lookup.set_id_columns casts id columns to Int64, which takes '12' but raises on 'abc' or 1.5."""
    keys_dir = tmp_path / 'keys_data'
    keys_dir.mkdir()
    (keys_dir / 'dict.csv').write_text('peril_id,area_peril_id,vulnerability_id\nWTC,10,1\nWTC,abc,1.5\nWTC,12,7\n')
    report = run_lookup_check(tmp_path, {'dict': {'type': 'merge', 'parameters': {
        'file_path': 'dict.csv', 'id_columns': ['area_peril_id', 'vulnerability_id']}}})
    examples = {f.check: f.examples for f in report.warnings}
    assert examples == {'lookup.dict.area_peril_id_integer': ['abc'], 'lookup.dict.vulnerability_id_integer': ['1.5'],
                        'lookup.dict.vulnerability_id': [7]}, report.format()
    assert not report.errors, report.format()


def test_lookup_relative_file_path_uses_keys_data_path(tmp_path):
    data_dir = tmp_path / 'keys_data' / 'data'
    data_dir.mkdir(parents=True)
    (data_dir / 'vuln.csv').write_text('peril_id,vulnerability_id\nWTC,7\n')
    report = run_lookup_check(tmp_path, {
        'vulnerability': {'type': 'merge', 'parameters': {'file_path': 'vuln.csv', 'id_columns': ['vulnerability_id']}},
    }, keys_data_path='data')
    assert 'lookup.vulnerability.exists' not in checks(report)
    assert 'lookup.vulnerability.vulnerability_id' in checks(report, 'WARNING')


@pytest.mark.parametrize('sorted_array, in_file, examples', [
    ([0., 10., 5., 20.], False, ['position 2: 10.0 > 5.0']),
    ([0., 10., 5., 20.], True, ['position 2: 10.0 > 5.0']),
    ([0., 5., 5., 20.], True, None),
])
def test_lookup_interval_to_index_sorted(tmp_path, sorted_array, in_file, examples):
    keys_dir = tmp_path / 'keys_data'
    keys_dir.mkdir()
    if in_file:
        (keys_dir / 'intervals.csv').write_text('\n'.join(str(v) for v in sorted_array) + '\n')
    report = run_lookup_check(tmp_path, {'interval': {'type': 'interval_to_index', 'parameters': {
        'value_column_name': 'height', 'sorted_array': 'intervals.csv' if in_file else sorted_array}}})
    found = [f for f in report.findings if f.check == 'lookup.interval.sorted_array']
    if examples is None:
        assert not found and 'lookup.interval.sorted_array' in report.passed
    else:
        assert len(found) == 1 and found[0].level == 'ERROR' and found[0].examples == examples


def test_lookup_split_loc_perils_covered_vs_supported_perils(tmp_path):
    (tmp_path / 'keys_data').mkdir()
    model_settings = {**MODEL_SETTINGS, 'lookup_settings': {'supported_perils': [{'id': 'WTC'}, {'id': 'WSS'}]}}
    report = run_lookup_check(tmp_path, {'split': {'type': 'split_loc_perils_covered',
                                                   'parameters': {'model_perils_covered': ['WTC', 'ORF']}}},
                              model_settings=model_settings)
    found = {f.check: f.examples for f in report.warnings}
    assert found['lookup.split.supported_perils'] == ['ORF']
    assert found['lookup.split.perils_covered'] == ['WSS']


@pytest.mark.parametrize('supported, covered, not_supported, dropped', [
    (['WSS', 'WTC', 'WW1', 'WW2'], ['WTC', 'WSS'], [], []),
    (['WW1'], ['WTC', 'WSS'], [], []),
    (['WW1', 'OO1'], ['WTC'], [], ['OO1']),
    (['WW2'], ['WTC', 'WSS'], ['WSS'], []),
], ids=['piwind', 'perils_of_a_group', 'group_with_no_peril_covered', 'peril_outside_the_group'])
def test_lookup_split_loc_perils_covered_expands_supported_peril_groups(tmp_path, supported, covered, not_supported, dropped):
    """The step expands a location's peril groups into their perils, so supported_perils may list groups (PiWind: WW1, WW2)."""
    (tmp_path / 'keys_data').mkdir()
    model_settings = {**MODEL_SETTINGS, 'lookup_settings': {'supported_perils': [{'id': p} for p in supported]}}
    report = run_lookup_check(tmp_path, {'split': {'type': 'split_loc_perils_covered', 'parameters': {'model_perils_covered': covered}}},
                              model_settings=model_settings)
    found = {f.check: sorted(f.examples) for f in report.warnings}
    assert found.get('lookup.split.supported_perils', []) == not_supported
    assert found.get('lookup.split.perils_covered', []) == dropped


def test_no_analysis_settings(tmp_path):
    report = run_check(tmp_path, analysis_settings={})
    assert 'settings.analysis' in checks(report, 'WARNING')
    assert not report.errors, report.format()


@pytest.mark.parametrize('analysis_filter, run_filter', [(['wtc'], None), (None, ['WTC'])])
def test_peril_filter_drops_items_as_the_run_does(tmp_path, analysis_filter, run_filter):
    model = default_model()
    model['items'] = model['items'] + [(3, 1, 30, 9, 3)]
    model['keys'] = model['keys'] + [(3, 'ORF', 1, 30, 9)]
    settings = {**ANALYSIS_SETTINGS, 'peril_filter': analysis_filter} if analysis_filter else ANALYSIS_SETTINGS
    report = run_check(tmp_path, model, analysis_settings=settings, peril_filter=run_filter)
    assert not report.errors, report.format()
    assert 'items.peril_filter' in checks(report, 'INFO')
    assert 'settings.peril_filter' in report.passed


def test_items_outside_no_peril_filter_are_checked(tmp_path):
    model = default_model()
    model['items'] = model['items'] + [(3, 1, 30, 9, 3)]
    model['keys'] = model['keys'] + [(3, 'ORF', 1, 30, 9)]
    assert 'items.vulnerability_exists' in checks(run_check(tmp_path, model), 'ERROR')


def test_peril_filter_that_keeps_no_item_is_an_error(tmp_path):
    model_settings = json.loads(json.dumps(MODEL_SETTINGS))
    model_settings['lookup_settings']['supported_perils'].append({'id': 'ORF', 'desc': 'Flood'})
    report = run_check(tmp_path, model_settings=model_settings, peril_filter=['ORF'])
    assert checks(report, 'ERROR') == {'items.peril_filter'}, report.format()


@pytest.mark.parametrize('run', ['parquet_keys', 'custom_gulcalc'])
def test_peril_filter_the_run_ignores_keeps_every_item(tmp_path, run):
    """gulmc ignores the filter with parquet keys (issue #2393), and the run does not pass it to a custom gulcalc."""
    model = default_model()
    model['items'] = model['items'] + [(3, 1, 30, 9, 3)]
    model['keys'] = model['keys'] + [(3, 'ORF', 1, 30, 9)]
    write_run_dir(tmp_path, model)
    if run == 'parquet_keys':
        pd.read_csv(tmp_path / 'input' / 'keys.csv').to_parquet(tmp_path / 'input' / 'keys.parquet')
        os.remove(tmp_path / 'input' / 'keys.csv')
        report = check_written_run_dir(tmp_path, peril_filter=['WTC'])
        assert 'items.peril_filter' in checks(report, 'WARNING')
        assert 'items.vulnerability_exists' in checks(report, 'ERROR')  # item 3, on ORF, is run
    else:
        report = check_written_run_dir(tmp_path, peril_filter=['WTC'], custom_gulcalc='supplier_model_gulcalc')
        finding = next(f for f in report.findings if f.check == 'items.peril_filter')
        assert finding.level == 'INFO' and 'every item is checked' in finding.message


def test_peril_filter_with_binary_keys_is_applied_as_gulmc_applies_it(tmp_path):
    model = default_model()
    model['items'] = model['items'] + [(3, 1, 30, 9, 3)]
    model['keys'] = model['keys'] + [(3, 'ORF', 1, 30, 9)]
    write_run_dir(tmp_path, model)
    np.array(model['keys'], dtype=KEYS_DTYPE).tofile(tmp_path / 'input' / 'keys.bin')
    os.remove(tmp_path / 'input' / 'keys.csv')
    report = check_written_run_dir(tmp_path, peril_filter=['WTC'])
    assert not report.errors, report.format()  # item 3, on ORF, is not run, so its missing vulnerability is not checked
    assert 'keeps 2 of 3 items' in next(f for f in report.findings if f.check == 'items.peril_filter').message


@pytest.mark.parametrize('supported, errors', [('WW1', set()), ('WTC', set()), ('ORF', {'settings.peril_filter'})])
def test_supported_peril_groups_cover_their_perils(tmp_path, supported, errors):
    """PiWind lists the groups WW1 and WW2 as supported perils, while keys and peril_filter name single perils such as WTC."""
    model_settings = {**MODEL_SETTINGS, 'lookup_settings': {'supported_perils': [{'id': supported, 'desc': supported}]}}
    report = run_check(tmp_path, analysis_settings={**ANALYSIS_SETTINGS, 'peril_filter': ['WTC']}, model_settings=model_settings)
    assert checks(report, 'ERROR') == errors, report.format()
    assert ('keys.supported_perils' in checks(report, 'WARNING')) == bool(errors)


NO_MODEL_FILES = {'static/footprint.bin': None, 'static/footprint.idx': None, 'static/vulnerability.bin': None,
                  'static/damage_bin_dict.bin': None}


def test_custom_gulcalc_model_data_is_not_checked(tmp_path):
    model = {**default_model(), 'raw_files': NO_MODEL_FILES}
    report = run_check(tmp_path, model, custom_gulcalc='supplier_model_gulcalc')
    assert not report.errors and not report.warnings, report.format()
    assert 'model.custom_gulcalc' in checks(report, 'INFO')


def write_loss_run_inputs(root, model):
    """The rest of the generated files the loss run reads from ``input/``, for the items of ``model``."""
    correlations = np.zeros(len(model['items']), dtype=correlations_dtype)
    correlations['item_id'] = [item[0] for item in model['items']]
    correlations.tofile(root / 'input' / 'correlations.bin')
    pd.DataFrame([{'loc_id': 1, 'loc_idx': 0, 'item_id': item[0], 'coverage_id': item[1], 'coverage_type_id': 1, 'peril_id': 'WTC',
                   'building_id': 1, 'agg_id': item[0], 'tiv': 100.} for item in model['items']]).to_csv(
        root / 'input' / 'gul_summary_map.csv', index=False)
    (root / 'input' / 'location.csv').write_text(MIN_LOC)


@pytest.mark.parametrize('gulmc', [True, False], ids=['gulmc', 'gulpy'])
@pytest.mark.parametrize('model_files', [True, False], ids=['model_files', 'no_model_files'])
@pytest.mark.parametrize('gulcalc', [None, 'test_test_gulcalc', 'supplier_model_runner.py', 'model_custom_gulcalc'])
def test_check_agrees_with_the_loss_run_on_opening_the_model_data(tmp_path, monkeypatch, gulcalc, model_files, gulmc):
    """The loss run opens the model data unless model_custom_gulcalc is set, even if it then runs a binary of the model's own."""
    model = default_model()
    if not model_files:
        model['raw_files'] = NO_MODEL_FILES
    write_run_dir(tmp_path, model)
    write_loss_run_inputs(tmp_path, model)
    analysis_fp, model_fp = write_settings(tmp_path)
    options = {'model_data_dir': str(tmp_path / 'static'), 'analysis_settings_json': analysis_fp, 'model_settings_json': model_fp, 'gulmc': gulmc}
    package_dir = tmp_path / 'model_execution_worker'
    package_dir.mkdir()
    if gulcalc == 'supplier_model_runner.py':
        (package_dir / gulcalc).write_text('')
        options['model_package_dir'] = str(package_dir)
    elif gulcalc:
        binary = package_dir / ('test_test_gulcalc' if gulcalc == 'test_test_gulcalc' else 'other_gulcalc')
        binary.write_text('#!/bin/sh\n')
        binary.chmod(0o755)
        monkeypatch.setenv('PATH', str(package_dir), prepend=os.pathsep)
        if gulcalc == 'model_custom_gulcalc':
            options['model_custom_gulcalc'] = 'other_gulcalc'

    check = CheckModel(**options, check_inputs_dir=str(tmp_path / 'input'), check_report_json=str(tmp_path / 'report.json'))
    losses = GenerateLossesDir(**options, oasis_files_dir=str(tmp_path / 'input'), model_run_dir=str(tmp_path / 'run'), check_oed=False)
    if model_files or gulcalc == 'model_custom_gulcalc':
        check.run()
        losses.run()
    else:
        with pytest.raises(OasisException, match='3 errors'):
            check.run()
        with pytest.raises(Exception, match='no valid footprint found|damage_bin_dict file not found'):
            losses.run()

    findings = json.loads((tmp_path / 'report.json').read_text())['findings']
    errors = [f for f in findings if f['level'] == 'ERROR']
    assert all(('set model_custom_gulcalc to it' in f['message']) == bool(gulcalc) for f in errors)
    custom = [f['message'] for f in findings if f['check'] == 'model.custom_gulcalc']
    assert len(custom) == bool(gulcalc)
    if gulcalc and gulcalc != 'model_custom_gulcalc':
        assert gulcalc in custom[0] and 'model_custom_gulcalc is not set' in custom[0]


def model_with(raw_files=None, **changes):
    return {**default_model(), **changes, 'raw_files': raw_files or {}}


def items_on_vulnerability(vulnerability_id):
    return [(1, 1, 10, 1, 1), (2, 2, 20, vulnerability_id, 2)]


def vulnerability_with_row(*row):
    return default_model()['vulnerability'] + [row]


# model, the errors that stop the gulmc structure build, the errors that stop the modelpy and gulpy ones, and the problems that stop
# neither build, so are warnings
STRUCTURE_BUILDS = {
    'no_damage_bins': (model_with(damage_bins=None), {'damage_bin_dict.exists'}, {'damage_bin_dict.exists'}, set()),
    'empty_footprint': (model_with({'static/footprint.bin': b''}), {'footprint.load'}, {'footprint.load'}, set()),
    'no_vulnerability': (model_with({'static/vulnerability.bin': None}), {'vulnerability.exists'}, {'vulnerability.exists'}, set()),
    'vulnerability_part_row': (model_with({'static/vulnerability.bin': b'abc'}, append_files=('static/vulnerability.bin',)),
                               {'vulnerability.format'}, {'vulnerability.format'}, set()),
    'vulnerability_idx_past_end': (
        model_with({'static/vulnerability.idx': np.array([(1, 4 + 12 * 3, 24, 0)], VulnerabilityIndex_dtype).tobytes()}, vulnerability_format='idx'),
        {'vulnerability.idx_range'}, {'vulnerability.idx_range'}, set()),
    'damage_bin_0': (model_with(vulnerability=vulnerability_with_row(1, 1, 0, .1)),
                     {'vulnerability.damage_bin_min'}, {'vulnerability.damage_bin_min'}, {'vulnerability.probability_sum'}),
    'damage_bin_above_header': (model_with(vulnerability=vulnerability_with_row(1, 1, 4, .1)),
                                {'vulnerability.damage_bin_header'}, {'vulnerability.damage_bin_header'}, {'vulnerability.damage_bin_dict'}),
    'intensity_bin_0': (model_with(vulnerability=vulnerability_with_row(1, 0, 1, .1)),
                        {'vulnerability.intensity_bin_min'}, {'vulnerability.intensity_bin_min'}, {'vulnerability.probability_sum'}),
    'item_vulnerability_missing': (model_with(items=items_on_vulnerability(99)),
                                   {'items.vulnerability_exists'}, {'items.vulnerability_exists'}, set()),
    'placeholder_item_parquet': (model_with(items=items_on_vulnerability(-1), vulnerability_format='parquet'),
                                 {'items.vulnerability_exists'}, {'items.vulnerability_exists'}, set()),
    'aggregate_without_weights': (model_with(aggregate_vulnerability=[(5, 1)]), {'aggregate_vulnerability.weights'}, set(), set()),
    'aggregate_sub_id_missing': (model_with(aggregate_vulnerability=[(5, 7)], weights=[(20, 7, 1)], items=items_on_vulnerability(5)),
                                 {'aggregate_vulnerability.sub_ids'}, {'items.vulnerability_exists'}, set()),
    'aggregate': (model_with(aggregate_vulnerability=[(5, 1)], weights=[(20, 1, 1)], items=items_on_vulnerability(5)),
                  set(), {'items.vulnerability_exists'}, set()),
    'conditional_vulnerability': (
        model_with({'static/conditional_vulnerability.csv': b'vulnerability_id,source_damage_bin,damage_bin,probability\n99,1,1,1\n'},
                   items=items_on_vulnerability(99)), set(), {'items.vulnerability_exists'}, set()),
    'placeholder_item': (model_with(items=items_on_vulnerability(-1)), set(), set(), {'items.vulnerability_placeholder'}),
    'damage_bins_out_of_order': (model_with(damage_bins=[default_model()['damage_bins'][i] for i in (0, 2, 1)]),
                                 set(), set(), {'damage_bin_dict.contiguous'}),
    'damage_bin_above_dict': (model_with(vulnerability=vulnerability_with_row(1, 1, 4, 1.5), num_damage_bins=4), set(), set(),
                              {'vulnerability.damage_bin_dict', 'vulnerability.probability_range', 'vulnerability.probability_sum'}),
    'footprint_rows': (model_with(footprint={1: [(10, 1, 1.)], 2: [(10, 2, .6), (20, 5, 1.), (10, 1, .3)]}), set(), set(),
                       {'footprint.areaperil_contiguous', 'footprint.intensity_range', 'footprint.probability_sum'}),
    'footprint_event_part_row': (model_with(
        {'static/footprint.idx': np.array([(3, FootprintHeader.itemsize, 5)], EventIndexBin_dtype).tobytes()},
        append_files=('static/footprint.idx',), events_p=[1, 2, 3]), set(), set(), {'footprint.event_read'}),
}


@pytest.mark.parametrize('gulmc', [True, False], ids=['gulmc', 'gulpy'])
@pytest.mark.parametrize('case', STRUCTURE_BUILDS)
def test_undeclared_gulcalc_errors_are_those_that_stop_the_structure_build(tmp_path, case, gulmc):
    model, gulmc_errors, gulpy_errors, warnings = STRUCTURE_BUILDS[case]
    errors = gulmc_errors if gulmc else gulpy_errors
    write_run_dir(tmp_path, model)
    write_loss_run_inputs(tmp_path, model)
    report = check_written_run_dir(tmp_path, undeclared_gulcalc='test_test_gulcalc', gulmc=gulmc)
    assert checks(report, 'ERROR') == errors and warnings <= checks(report, 'WARNING'), report.format()

    def build_structures():
        if gulmc:
            create_gulmc_structure(str(tmp_path), set(), [], False, 'oasis_data_manager.df_reader.reader.OasisPandasReader')
        else:
            create_getmodel_structure(str(tmp_path), set(), [])
            create_gulpy_structure(str(tmp_path), set(), [])

    if errors:
        with pytest.raises(Exception):
            build_structures()
    else:
        build_structures()


def test_dynamic_footprint_is_an_error_with_gulmc_off(tmp_path):
    """modelpy refuses it while building its structures, before opening the footprint (test_dynamic_footprint_sparse.py)."""
    report = CheckReport()
    scan_footprint(report, write_dynamic_footprint(tmp_path), str(tmp_path), [1, 2], dynamic=True, gulmc=False)
    assert checks(report) == {'footprint.dynamic_engine'}, report.format()


def test_undeclared_gulcalc_model_data_errors_are_warnings(tmp_path):
    model = default_model()
    model['vulnerability'] = model['vulnerability'] + [(1, 2, 3, .5)]  # probabilities sum to 1.5
    model['items'] = model['items'] + [(3, 3, 20, 1, 3)]  # coverage 3 does not exist
    model['keys'] = model['keys'] + [(3, 'WTC', 1, 20, 1)]
    report = run_check(tmp_path, model, undeclared_gulcalc='model/supplier_model_runner.py')
    assert checks(report, 'ERROR') == {'items.coverage_range'}, report.format()
    found = {f.check: f.message for f in report.warnings}
    for check in ('vulnerability.duplicates', 'vulnerability.probability_sum'):
        assert found[check].endswith('an error if the losses are computed by gulmc')


@pytest.mark.parametrize('peril, level', [('WTC', 'INFO'), ('ORF', 'WARNING')], ids=['keeps_some_items', 'keeps_no_item'])
def test_peril_filter_with_undeclared_gulcalc(tmp_path, peril, level):
    """The structure build applies the filter, so item 3's missing vulnerability does not stop it, but a custom binary is not passed it."""
    model = default_model()
    model['items'] = model['items'] + [(3, 1, 30, 9, 3)]
    model['keys'] = model['keys'] + [(3, 'WSS', 1, 30, 9)]
    model_settings = {**MODEL_SETTINGS, 'lookup_settings': {'supported_perils': [{'id': p, 'desc': p} for p in ('WTC', 'WSS', 'ORF')]}}
    report = run_check(tmp_path, model, model_settings=model_settings, peril_filter=[peril], undeclared_gulcalc='test_test_gulcalc')
    assert not report.errors, report.format()
    finding = next(f for f in report.findings if f.check == 'items.peril_filter')
    assert finding.level == level and 'unless test_test_gulcalc runs a ground-up binary of its own' in finding.message
    write_loss_run_inputs(tmp_path, model)
    create_gulmc_structure(str(tmp_path), set(), [peril], False, 'oasis_data_manager.df_reader.reader.OasisPandasReader')


def test_custom_gulcalc_not_on_path_is_the_only_error(tmp_path):
    write_run_dir(tmp_path, {**default_model(), 'raw_files': NO_MODEL_FILES})
    analysis_fp, model_fp = write_settings(tmp_path)
    with pytest.raises(OasisException):
        CheckModel(model_data_dir=str(tmp_path / 'static'), check_inputs_dir=str(tmp_path / 'input'), analysis_settings_json=analysis_fp,
                   model_settings_json=model_fp, model_custom_gulcalc='not_a_real_gulcalc', check_report_json=str(tmp_path / 'report.json')).run()
    findings = json.loads((tmp_path / 'report.json').read_text())['findings']
    assert [f['check'] for f in findings if f['level'] == 'ERROR'] == ['model.custom_gulcalc']


def test_event_occurrence_pair_and_peril_filter(tmp_path):
    model_settings = json.loads(json.dumps(MODEL_SETTINGS))
    model_settings['model_settings']['event_occurrence_id']['options'].append({'id': 'st', 'desc': 'Short term'})
    settings = {**ANALYSIS_SETTINGS, 'model_settings': {'event_set': 'p', 'event_occurrence_id': 'st'}, 'peril_filter': ['ORF']}
    errors = checks(run_check(tmp_path, analysis_settings=settings, model_settings=model_settings), 'ERROR')
    assert {'settings.event_occurrence_pair', 'settings.peril_filter'} <= errors
    assert 'settings.declared_options' not in errors


@pytest.mark.parametrize('rename, valid', [
    ({'static/footprint.bin': 'static/footprint_alt.bin', 'static/footprint.idx': 'static/footprint_alt.idx'}, True),
    ({}, False),
])
def test_footprint_set(tmp_path, rename, valid):
    model = default_model()
    model['rename_files'] = rename
    settings = {**ANALYSIS_SETTINGS, 'model_settings': {**ANALYSIS_SETTINGS['model_settings'], 'footprint_set': 'alt'}}
    report = run_check(tmp_path, model, analysis_settings=settings)
    assert ('settings.footprint_set' in report.passed) == valid
    assert ('settings.footprint_set' in checks(report, 'ERROR')) != valid
    if valid:
        assert not report.errors, report.format()


def test_footprint_set_alongside_default_footprint(tmp_path):
    model = default_model()
    write_run_dir(tmp_path, model)
    for ext in ('bin', 'idx'):
        (tmp_path / 'static' / f'footprint_alt.{ext}').write_bytes((tmp_path / 'static' / f'footprint.{ext}').read_bytes())
    settings = {**ANALYSIS_SETTINGS, 'model_settings': {**ANALYSIS_SETTINGS['model_settings'], 'footprint_set': 'alt'}}
    report = run_model_check(CheckReport(), str(tmp_path), LocalStorage(str(tmp_path / 'static')), settings, MODEL_SETTINGS,
                             merge_settings(settings, MODEL_SETTINGS))
    finding = next(f for f in report.errors if f.check == 'settings.footprint_set')
    assert 'FileExistsError' in finding.message


def check_model_step(tmp_path, monkeypatch, generate, **kwargs):
    fixture_dir = tmp_path / 'fixture'
    fixture_dir.mkdir()
    write_run_dir(fixture_dir, kwargs.pop('model', None) or default_model())
    analysis_fp, model_fp = write_settings(tmp_path)
    loc_fp = tmp_path / 'location.csv'
    loc_fp.write_text(MIN_LOC)

    def fake_generate(self):
        if generate is not True:
            raise generate
        assert self.kwargs['exposure_data'].location.dataframe['LocNumber'].tolist() == ['10002082046']
        for name in os.listdir(fixture_dir / 'input'):
            shutil.copy(fixture_dir / 'input' / name, self.oasis_files_dir)

    monkeypatch.setattr('oasislmf.computation.run.check.GenerateFiles.run', fake_generate)
    return CheckModel(model_data_dir=str(fixture_dir / 'static'), analysis_settings_json=analysis_fp, model_settings_json=model_fp,
                      oed_location_csv=str(loc_fp), check_oed=False, **kwargs)


def test_check_model_generates_inputs(tmp_path, monkeypatch):
    check_dir = tmp_path / 'check'
    report = check_model_step(tmp_path, monkeypatch, True, check_dir=str(check_dir)).run()
    assert not report.errors, report.format()
    assert {'inputs.generate', 'items.vulnerability_exists'} <= set(report.passed)
    assert sorted(os.listdir(check_dir)) == ['input', 'static']
    assert 'items.bin' in os.listdir(check_dir / 'input')


def test_check_model_generation_failure_skips_portfolio_checks(tmp_path, monkeypatch):
    step = check_model_step(tmp_path, monkeypatch, RuntimeError('lookup exploded'), check_report_json=str(tmp_path / 'report.json'))
    with pytest.raises(OasisException, match='1 errors'):
        step.run()
    report = json.loads((tmp_path / 'report.json').read_text())
    [error] = [f for f in report['findings'] if f['level'] == 'ERROR']
    assert error['check'] == 'inputs.generate' and 'lookup exploded' in error['message']
    assert 'vulnerability.probability_sum' in report['passed']
    assert not any(c.startswith(('items.', 'keys.', 'inputs.exists')) for c in report['passed'])


def test_check_model_warnings_as_errors(tmp_path, monkeypatch):
    model = default_model()
    model['coverages'] = [0., 200.]
    step = check_model_step(tmp_path, monkeypatch, True, model=model, check_warnings_as_errors=True)
    with pytest.raises(OasisException, match='0 errors, 1 warnings'):
        step.run()


def test_check_model_takes_the_peril_filter_option(tmp_path):
    """`oasislmf model check --peril-filter` and a peril_filter in oasislmf.json reach the check, as for `model run`."""
    args = RootCmd().arg_parser.parse_args(['model', 'check', '--peril-filter', 'wtc'])
    model = default_model()
    model['items'] = model['items'] + [(3, 1, 30, 9, 3)]
    model['keys'] = model['keys'] + [(3, 'ORF', 1, 30, 9)]
    write_run_dir(tmp_path, model)
    analysis_fp, model_fp = write_settings(tmp_path)
    report = CheckModel(model_data_dir=str(tmp_path / 'static'), check_inputs_dir=str(tmp_path / 'input'), analysis_settings_json=analysis_fp,
                        model_settings_json=model_fp, peril_filter=args.peril_filter).run()
    assert not report.errors, report.format()
    assert 'items.peril_filter' in checks(report, 'INFO')


def test_check_model_rejects_used_check_dir(tmp_path, monkeypatch):
    (tmp_path / 'check' / 'input').mkdir(parents=True)
    step = check_model_step(tmp_path, monkeypatch, True, check_dir=str(tmp_path / 'check'))
    with pytest.raises(OasisException, match='already contains'):
        step.run()
