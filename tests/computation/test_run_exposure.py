import io
import json
import os
import re
from contextlib import redirect_stdout
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import pandas as pd

from oasislmf.computation.generate import losses as losses_module
from oasislmf.computation.run.exposure import RunExposure
from oasislmf.manager import OasisManager
from oasislmf.utils.defaults import KERNEL_ALLOC_FM_MAX
from oasislmf.utils.exceptions import OasisException

from .test_computation import ComputationChecker

ASSETS_DIR = os.path.join(os.path.dirname(__file__), '..', 'assets', 'test_exposure_run')
LOCATION = os.path.join(ASSETS_DIR, 'location.csv')
ACCOUNTS = os.path.join(ASSETS_DIR, 'account.csv')
RI_INFO = os.path.join(ASSETS_DIR, 'ri_info.csv')
RI_SCOPE = os.path.join(ASSETS_DIR, 'ri_scope.csv')
LOCATION_INVALID = os.path.join(ASSETS_DIR, 'location_invalid.csv')
CURRENCY_CONFIG = os.path.join(ASSETS_DIR, 'currency_config.json')
EXPECTED_ACC_LOC = os.path.join(ASSETS_DIR, 'expected_output_acc_loc.csv')
EXPECTED_ACC_LOC_USD = os.path.join(ASSETS_DIR, 'expected_output_acc_loc_usd.csv')
EXPECTED_ALL = os.path.join(ASSETS_DIR, 'expected_output_all.csv')
EXPECTED_ALL_USD = os.path.join(ASSETS_DIR, 'expected_output_all_usd.csv')
EXPECTED_LOSS_HALF = os.path.join(ASSETS_DIR, 'expected_loss_factor_half.csv')
EXPECTED_LOSS_FACTOR_MULTIPLE = os.path.join(ASSETS_DIR, 'expected_loss_factor_multiple_loss_factors.csv')

BASE_PARAMS = dict(
    model_perils_covered=['WW1'],
    keys_format='oasis',
    print_summary=False,
)


def _make_step(**kwargs):
    """Construct a RunExposure without providing src_dir (None skips pre_exist)."""
    return RunExposure(**kwargs)


def _step_with_oasis_files_dir(tmp_dir_path, **kwargs):
    """Construct a step and set oasis_files_dir as run() would."""
    step = _make_step(**kwargs)
    step.oasis_files_dir = tmp_dir_path
    return step


class TestGetExposureDataConfigResolution(ComputationChecker):
    def setUp(self):
        self.tmp = self.tmp_dir()

    def test_no_overrides_uses_find_exposure_fp_for_all_files(self):
        step = _step_with_oasis_files_dir(self.tmp.name)
        with patch('oasislmf.computation.run.exposure.find_exposure_fp') as mock_fp:
            mock_fp.side_effect = lambda d, k, **kw: f'/fallback/{k}.csv'
            config = step.get_exposure_data_config()

        assert config['location'] == '/fallback/loc.csv'
        assert config['account'] == '/fallback/acc.csv'
        assert config['ri_info'] == '/fallback/info.csv'
        assert config['ri_scope'] == '/fallback/scope.csv'

    def test_no_overrides_passes_oasis_files_dir_to_find_exposure_fp(self):
        step = _step_with_oasis_files_dir(self.tmp.name)
        with patch('oasislmf.computation.run.exposure.find_exposure_fp') as mock_fp:
            mock_fp.return_value = None
            step.get_exposure_data_config()

        dirs_used = {call.args[0] for call in mock_fp.call_args_list}
        self.assertEqual(dirs_used, {self.tmp.name})

    def test_oed_location_csv_bypasses_fallback_for_location_only(self):
        with NamedTemporaryFile(suffix='.csv') as loc_file:
            step = _step_with_oasis_files_dir(self.tmp.name, oed_location_csv=loc_file.name)
            with patch('oasislmf.computation.run.exposure.find_exposure_fp') as mock_fp:
                mock_fp.return_value = '/fallback.csv'
                config = step.get_exposure_data_config()

        self.assertEqual(config['location'], loc_file.name)
        self.assertEqual(config['account'], '/fallback.csv')
        self.assertEqual(config['ri_info'], '/fallback.csv')
        self.assertEqual(config['ri_scope'], '/fallback.csv')

    def test_all_overrides_bypass_find_exposure_fp_entirely(self):
        with (
            NamedTemporaryFile(suffix='.csv') as loc_file,
            NamedTemporaryFile(suffix='.csv') as acc_file,
            NamedTemporaryFile(suffix='.csv') as info_file,
            NamedTemporaryFile(suffix='.csv') as scope_file,
        ):
            step = _step_with_oasis_files_dir(
                self.tmp.name,
                oed_location_csv=loc_file.name,
                oed_accounts_csv=acc_file.name,
                oed_info_csv=info_file.name,
                oed_scope_csv=scope_file.name,
            )
            with patch('oasislmf.computation.run.exposure.find_exposure_fp') as mock_fp:
                config = step.get_exposure_data_config()

        mock_fp.assert_not_called()
        self.assertEqual(config['location'], loc_file.name)
        self.assertEqual(config['account'], acc_file.name)
        self.assertEqual(config['ri_info'], info_file.name)
        self.assertEqual(config['ri_scope'], scope_file.name)

    def test_account_and_oed_info_csvs_only(self):
        with (
            NamedTemporaryFile(suffix='.csv') as acc_file,
            NamedTemporaryFile(suffix='.csv') as info_file,
        ):
            step = _step_with_oasis_files_dir(
                self.tmp.name,
                oed_accounts_csv=acc_file.name,
                oed_info_csv=info_file.name,
            )
            with patch('oasislmf.computation.run.exposure.find_exposure_fp') as mock_fp:
                mock_fp.return_value = '/fallback.csv'
                config = step.get_exposure_data_config()

        self.assertEqual(config['location'], '/fallback.csv')
        self.assertEqual(config['account'], acc_file.name)
        self.assertEqual(config['ri_info'], info_file.name)
        self.assertEqual(config['ri_scope'], '/fallback.csv')


class TestGetExposureDataConfigSettings(ComputationChecker):
    def setUp(self):
        self.tmp = self.tmp_dir()

    def _config(self, **kwargs):
        step = _step_with_oasis_files_dir(self.tmp.name, **kwargs)
        with patch('oasislmf.computation.run.exposure.find_exposure_fp', return_value=None):
            return step.get_exposure_data_config()

    def test_check_oed_true_is_passed_through(self):
        self.assertTrue(self._config(check_oed=True)['check_oed'])

    def test_check_oed_false_is_passed_through(self):
        self.assertFalse(self._config(check_oed=False)['check_oed'])

    def test_reporting_currency_is_passed_through(self):
        config = self._config(reporting_currency='USD')
        self.assertEqual(config['reporting_currency'], 'USD')

    def test_backend_dtype_is_passed_through(self):
        config = self._config(oed_backend_dtype='pa_dtype')
        self.assertEqual(config['backend_dtype'], 'pa_dtype')

    def test_oed_schema_info_is_passed_through_when_set(self):
        config = self._config(oed_schema_info='v3.0.0')
        self.assertEqual(config['oed_schema_info'], 'v3.0.0')

    def test_oed_schema_info_falls_back_to_settings_oed_version(self):
        step = _step_with_oasis_files_dir(self.tmp.name)
        step.settings = {'oed_version': 'v4.0.0'}
        with patch('oasislmf.computation.run.exposure.find_exposure_fp', return_value=None):
            config = step.get_exposure_data_config()
        self.assertEqual(config['oed_schema_info'], 'v4.0.0')

    def test_oed_schema_info_none_when_neither_set(self):
        config = self._config()
        self.assertIsNone(config['oed_schema_info'])

    def test_use_field_always_true(self):
        self.assertTrue(self._config()['use_field'])

    def test_config_contains_all_expected_keys(self):
        expected = {'location', 'account', 'ri_info', 'ri_scope',
                    'oed_schema_info', 'currency_conversion', 'check_oed',
                    'use_field', 'location_numbers', 'portfolio_numbers', 'account_numbers',
                    'base_df_engine', 'exposure_df_engine', 'reporting_currency', 'backend_dtype'}
        self.assertEqual(set(self._config().keys()), expected)

    def test_exposure_filters_are_passed_through(self):
        config = self._config(location=['L1'], portfolio=['P1'], account=['A1'])
        self.assertEqual(config['location_numbers'], ['L1'])
        self.assertEqual(config['portfolio_numbers'], ['P1'])
        self.assertEqual(config['account_numbers'], ['A1'])


class TestOverrideParamPreExist(ComputationChecker):

    def test_oed_location_csv_with_nonexistent_file_raises_at_init(self):
        with self.assertRaises(OasisException):
            RunExposure(oed_location_csv='/nonexistent/path/location.csv')

    def test_oed_accounts_csv_with_nonexistent_file_raises_at_init(self):
        with self.assertRaises(OasisException):
            RunExposure(oed_accounts_csv='/nonexistent/path/account.csv')

    def test_oed_info_csv_with_nonexistent_file_raises_at_init(self):
        with self.assertRaises(OasisException):
            RunExposure(oed_info_csv='/nonexistent/path/ri_info.csv')

    def test_oed_scope_csv_with_nonexistent_file_raises_at_init(self):
        with self.assertRaises(OasisException):
            RunExposure(oed_scope_csv='/nonexistent/path/ri_scope.csv')

    def test_existing_oed_location_csv_does_not_raise(self):
        with NamedTemporaryFile(suffix='.csv') as f:
            step = RunExposure(oed_location_csv=f.name)
            self.assertEqual(step.oed_location_csv, f.name)

    def test_all_overrides_with_existing_files_do_not_raise(self):
        with (
            NamedTemporaryFile(suffix='.csv') as loc,
            NamedTemporaryFile(suffix='.csv') as acc,
            NamedTemporaryFile(suffix='.csv') as info,
            NamedTemporaryFile(suffix='.csv') as scope,
        ):
            step = RunExposure(
                oed_location_csv=loc.name,
                oed_accounts_csv=acc.name,
                oed_info_csv=info.name,
                oed_scope_csv=scope.name,
            )
            self.assertEqual(step.oed_location_csv, loc.name)
            self.assertEqual(step.oed_accounts_csv, acc.name)
            self.assertEqual(step.oed_info_csv, info.name)
            self.assertEqual(step.oed_scope_csv, scope.name)


class TestCheckAllocRules(ComputationChecker):

    def test_default_alloc_rules_do_not_raise(self):
        step = _make_step()
        step._check_alloc_rules()  # should not raise

    def test_il_rule_above_max_raises(self):
        step = _make_step(kernel_alloc_rule_il=KERNEL_ALLOC_FM_MAX + 1)
        with self.assertRaises(OasisException):
            step._check_alloc_rules()

    def test_il_rule_below_zero_raises(self):
        step = _make_step(kernel_alloc_rule_il=-1)
        with self.assertRaises(OasisException):
            step._check_alloc_rules()

    def test_ri_rule_above_max_raises(self):
        step = _make_step(kernel_alloc_rule_ri=KERNEL_ALLOC_FM_MAX + 1)
        with self.assertRaises(OasisException):
            step._check_alloc_rules()

    def test_ri_rule_below_zero_raises(self):
        step = _make_step(kernel_alloc_rule_ri=-1)
        with self.assertRaises(OasisException):
            step._check_alloc_rules()

    def test_il_rule_at_max_boundary_does_not_raise(self):
        step = _make_step(kernel_alloc_rule_il=KERNEL_ALLOC_FM_MAX)
        step._check_alloc_rules()

    def test_il_rule_at_zero_boundary_does_not_raise(self):
        step = _make_step(kernel_alloc_rule_il=0)
        step._check_alloc_rules()

    def test_ri_rule_at_max_boundary_does_not_raise(self):
        step = _make_step(kernel_alloc_rule_ri=KERNEL_ALLOC_FM_MAX)
        step._check_alloc_rules()


def _assert_output_matches(actual_path, expected_path):
    expected = pd.read_csv(expected_path)
    actual = pd.read_csv(actual_path)
    cols = [c for c in expected.columns if c != 'acc_idx']
    pd.testing.assert_frame_equal(
        expected[cols],
        actual[cols],
        check_exact=False,
        rtol=1e-4,
        check_dtype=False,
    )


def _run_exposure(output_file, **kwargs):
    return RunExposure(
        **BASE_PARAMS,
        output_file=output_file,
        **kwargs,
    ).run()


class _RunExposureIntegrationBase(ComputationChecker):
    """Base class for RunExposure integration tests.

    Subclasses set ``extra_kwargs`` to vary parameters (e.g. intermediary_csv)
    without duplicating test logic.
    """
    extra_kwargs = {}

    def setUp(self):
        self.tmp = self.tmp_dir()

    def _output_file(self):
        return os.path.join(self.tmp.name, 'output.csv')

    def _run(self, output_file, **kwargs):
        return _run_exposure(output_file, **self.extra_kwargs, **kwargs)

    def _run_capturing_summary(self, output_file, **kwargs):
        params = {**BASE_PARAMS, **self.extra_kwargs, **kwargs, 'print_summary': True}
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            RunExposure(output_file=output_file, **params).run()
        return buffer.getvalue()

    def test_acc_loc_run_returns_il_true_ril_false(self):
        il, ril = self._run(
            self._output_file(),
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
        )
        self.assertTrue(il)
        self.assertFalse(ril)

    def test_all_files_run_returns_il_true_ril_true(self):
        il, ril = self._run(
            self._output_file(),
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
            oed_info_csv=RI_INFO,
            oed_scope_csv=RI_SCOPE,
        )
        self.assertTrue(il)
        self.assertTrue(ril)

    def test_invalid_location_file_raises(self):
        with self.assertRaises(Exception):
            self._run(
                self._output_file(),
                oed_location_csv=LOCATION_INVALID,
                oed_accounts_csv=ACCOUNTS,
            )

    def test_acc_loc_output_matches_expected(self):
        out = self._output_file()
        self._run(
            out,
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
        )
        _assert_output_matches(out, EXPECTED_ACC_LOC)

    def test_location_filter_keeps_only_that_location(self):
        """Ground-up loss is per location, so the filtered run must match that location's rows of the full run."""
        out = self._output_file()
        self._run(
            out,
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
            location=['10002082047'],
        )
        actual = pd.read_csv(out)
        expected = pd.read_csv(EXPECTED_ACC_LOC)
        expected = expected[expected['LocNumber'] == 10002082047]
        self.assertEqual(actual['LocNumber'].unique().tolist(), [10002082047])
        cols = ['PortNumber', 'AccNumber', 'LocNumber', 'PolNumber', 'coverage_type_id', 'loss_gul']
        pd.testing.assert_frame_equal(
            expected[cols].reset_index(drop=True),
            actual[cols].reset_index(drop=True),
            check_exact=False,
            rtol=1e-4,
            check_dtype=False,
        )

    def test_extra_summary_col_already_in_the_level_matches_the_plain_run(self):
        """An extra_summary_cols entry the level already has is dropped rather than repeated.

        extra_summary_cols comes straight from the CLI and is never checked against the level's
        own columns. A repeat gives groupby a grouper that is not 1-dimensional, and on the gul
        only path it gives the frame wide astype(str) a duplicate key.
        """
        out = self._output_file()
        self._run(
            out,
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
            extra_summary_cols=['PortNumber'],
        )
        _assert_output_matches(out, EXPECTED_ACC_LOC)

    def test_acc_loc_usd_output_matches_expected(self):
        out = self._output_file()
        self._run(
            out,
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
            currency_conversion_json=CURRENCY_CONFIG,
            reporting_currency='USD',
        )
        _assert_output_matches(out, EXPECTED_ACC_LOC_USD)

    def test_all_files_output_matches_expected(self):
        out = self._output_file()
        self._run(
            out,
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
            oed_info_csv=RI_INFO,
            oed_scope_csv=RI_SCOPE,
        )
        _assert_output_matches(out, EXPECTED_ALL)

    def test_multiple_loss_factors_output_matches_expected(self):
        out = self._output_file()
        self._run(
            out,
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
            oed_info_csv=RI_INFO,
            oed_scope_csv=RI_SCOPE,
            loss_factor=[0.5, 1.0],
        )
        _assert_output_matches(out, EXPECTED_LOSS_FACTOR_MULTIPLE)

    def test_src_dir_discovers_files_and_output_matches_expected(self):
        import shutil
        src_tmp = self.tmp_dir()
        for f in (LOCATION, ACCOUNTS, RI_INFO, RI_SCOPE):
            shutil.copy(f, src_tmp.name)
        out = self._output_file()
        self._run(out, src_dir=src_tmp.name)
        _assert_output_matches(out, EXPECTED_ALL)

    def test_all_files_usd_output_matches_expected(self):
        out = self._output_file()
        self._run(
            out,
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
            oed_info_csv=RI_INFO,
            oed_scope_csv=RI_SCOPE,
            currency_conversion_json=CURRENCY_CONFIG,
            reporting_currency='USD',
        )
        _assert_output_matches(out, EXPECTED_ALL_USD)

    def test_loss_factor_half_output_matches_expected(self):
        out = self._output_file()
        self._run(
            out,
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
            oed_info_csv=RI_INFO,
            oed_scope_csv=RI_SCOPE,
            loss_factor=[0.5],
        )
        _assert_output_matches(out, EXPECTED_LOSS_HALF)

    def test_multiple_loss_factors_gul_totals_match_output(self):
        out = self._output_file()
        summary = self._run_capturing_summary(
            out,
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
            loss_factor=[0.5, 1.0],
        )
        printed = [float(t.replace(',', '')) for t in re.findall(r'total gul=([\d,]+)', summary)]
        expected = pd.read_csv(out).groupby('loss_factor_idx')['loss_gul'].sum()

        self.assertEqual(len(printed), 2)
        for idx, total in enumerate(printed):
            self.assertAlmostEqual(total, expected[idx], delta=1)


class TestRunExposureIntegration(_RunExposureIntegrationBase):
    """Integration tests using default (non-intermediary) mode."""
    extra_kwargs = {}


class TestRunExposureIntegrationIntermediaryCsv(_RunExposureIntegrationBase):
    """Integration tests with intermediary_csv=True."""
    extra_kwargs = {'intermediary_csv': True}


class TestRunExposureDisaggregation(ComputationChecker):
    """How a deterministic run represents a location's buildings. Not on the integration base,
    whose subclasses vary output options this does not depend on."""

    extra_kwargs = {}

    def setUp(self):
        self.tmp = self.tmp_dir()

    def _run(self, output_file, **kwargs):
        return _run_exposure(output_file, **kwargs)

    def _multi_building_location(self, n_buildings=3, is_aggregate=0):
        """The stock fixture has no NumberOfBuildings, so 'samples' would be a no-op on it."""
        loc_df = pd.read_csv(LOCATION)
        loc_df['NumberOfBuildings'] = n_buildings
        loc_df['IsAggregate'] = is_aggregate
        path = os.path.join(self.tmp.name, 'location_multi_building.csv')
        loc_df.to_csv(path, index=False)
        return path

    def _losses_by_mode(self, location, disaggregation):
        out = os.path.join(self.tmp.name, f'output_{disaggregation}.csv')
        self._run(out, disaggregation=disaggregation,
                  oed_location_csv=location, oed_accounts_csv=ACCOUNTS)
        df = pd.read_csv(out)
        return df['loss_gul'].sum(), df['loss_il'].sum()

    def test_sample_disaggregation_matches_whole_location_when_buildings_are_summed(self):
        """A non-aggregate location's buildings are summed at source, so 'samples' changes nothing.

        Generation divides the location's TIV by NumberOfBuildings for packing. With IsAggregate=0
        nothing downstream can tell the buildings apart, so the deterministic generator writes the
        item as a single block carrying all N of them -- which has to come back to the location's
        own TIV. Getting this wrong shows up as every loss at 1/N.

        The fixture needs NumberOfBuildings > 1 or the two modes are trivially equal and this
        asserts nothing.

        Only approximately equal: dividing the TIV by N and summing N shares back is not exact in
        float, and the same round trip happens in a real packed run.
        """
        location = self._multi_building_location(n_buildings=3, is_aggregate=0)
        packed = self._losses_by_mode(location, 'samples')
        whole_location = self._losses_by_mode(location, 'none')
        self.assertAlmostEqual(packed[0], whole_location[0], delta=0.1)
        self.assertAlmostEqual(packed[1], whole_location[1], delta=0.1)

    def test_disaggregation_defaults_to_none(self):
        """A deterministic run reports the location's own TIV unless asked to split it.

        Generation defaults to 'samples'; this step does not, because splitting a location's TIV
        across buildings moves the numbers for reasons that have nothing to do with the terms the
        run exists to exercise.
        """
        location = self._multi_building_location(n_buildings=3, is_aggregate=1)
        default = self._losses_by_mode(location, None)
        self.assertEqual(default, self._losses_by_mode(location, 'none'))
        # and that the default is not simply the same number every mode gives
        self.assertNotEqual(default, self._losses_by_mode(location, 'items'))

    def test_the_platform_worker_call_honours_do_disaggregation(self):
        """The platform's worker takes every default, then sets only the deprecated boolean.

        That is how a platform exposure run asks for its buildings to be split, so the boolean has
        to win over a disaggregation that was filled in as a default rather than asked for.
        """
        location = self._multi_building_location(n_buildings=3, is_aggregate=1)
        for do_disaggregation, mode in ((True, 'items'), (False, 'none')):
            with self.subTest(do_disaggregation=do_disaggregation):
                out = os.path.join(self.tmp.name, f'output_platform_{mode}.csv')
                params = OasisManager()._params_run_exposure()
                params.update(BASE_PARAMS, **self.extra_kwargs, output_file=out, oed_location_csv=location,
                              oed_accounts_csv=ACCOUNTS, do_disaggregation=do_disaggregation)
                with self.assertWarns(FutureWarning):
                    OasisManager().run_exposure(**params)
                df = pd.read_csv(out)
                self.assertEqual((df['loss_gul'].sum(), df['loss_il'].sum()), self._losses_by_mode(location, mode))


class TestRunExposureRiLayer(ComputationChecker):
    """RI layer execution inside GenerateLossesDeterministic."""

    def setUp(self):
        self.tmp = self.tmp_dir()

    def _run_with_ri(self, **kwargs):
        return _run_exposure(
            os.path.join(self.tmp.name, 'output.csv'),
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
            oed_info_csv=RI_INFO,
            oed_scope_csv=RI_SCOPE,
            **kwargs,
        )

    @staticmethod
    def _wrap_fmpy_run(on_call):
        real_fmpy_run = losses_module.fmpy_run

        def wrapper(*args, **kwargs):
            on_call(kwargs)
            return real_fmpy_run(*args, **kwargs)

        return patch('oasislmf.computation.generate.losses.fmpy_run', side_effect=wrapper)

    def test_ri_layer_failure_is_wrapped_with_the_layer_number(self):
        def fail_on_ri(kwargs):
            if os.path.basename(kwargs['files_out'][0]).startswith('ri'):
                raise RuntimeError('fmpy failed')

        with self._wrap_fmpy_run(fail_on_ri):
            with self.assertRaises(OasisException) as ctx:
                self._run_with_ri()

        self.assertIn("Exception raised in 'generate_deterministic_losses'", str(ctx.exception))
        self.assertIn('reinsurance layer 1', str(ctx.exception))

    def test_ri_layer_one_consumes_the_il_output(self):
        calls = []
        with self._wrap_fmpy_run(calls.append):
            self._run_with_ri(loss_factor=[0.5, 1.0])

        ri_calls = [c for c in calls if os.path.basename(c['files_out'][0]) == 'ri1.bin']
        self.assertEqual(len(ri_calls), 1)
        self.assertEqual([os.path.basename(f) for f in ri_calls[0]['files_in']], ['ils.bin'])

    def test_ri_losses_cover_every_loss_factor(self):
        out = os.path.join(self.tmp.name, 'output.csv')
        self._run_with_ri(loss_factor=[0.5, 1.0])

        df = pd.read_csv(out)
        ri_rows = df[df['loss_ri'].notna()]
        self.assertEqual(sorted(ri_rows['loss_factor_idx'].unique()), [0, 1])
        totals = ri_rows.groupby('loss_factor_idx')['loss_ri'].sum()
        self.assertLess(totals[0], totals[1])


class TestRunExposureFiltersWithRi(ComputationChecker):
    """Exposure filters on a portfolio with reinsurance must match a location file cut by hand.

    Two locations with the same TIV, one in account A11111 and one in A2, each with an insured loss of 87,000.
    """
    LOC_A1 = '10002082047'
    LOC_A2 = '10002082046'
    FILE_PARAMS = {
        'location': 'oed_location_csv',
        'account': 'oed_accounts_csv',
        'ri_info': 'oed_info_csv',
        'ri_scope': 'oed_scope_csv',
    }

    def setUp(self):
        self.tmp = self.tmp_dir()
        location = self._read(LOCATION)
        location = location[location['LocNumber'].isin([self.LOC_A1, self.LOC_A2])].assign(BuildingTIV='790000')
        self.location = location.assign(AccNumber=location['LocNumber'].map({self.LOC_A1: 'A11111', self.LOC_A2: 'A2'}))
        account = self._read(ACCOUNTS)
        self.account = pd.concat([account, account.assign(AccNumber='A2')])
        self.ri_info = self._quota_share()

    @staticmethod
    def _read(path):
        return pd.read_csv(path, dtype=str, keep_default_na=False)

    def _quota_share(self, **values):
        """A quota share ceding half of each account's loss."""
        return self._read(RI_INFO).assign(ReinsType='QS', RiskLevel='ACC', CededPercent='0.5', **values)

    def _scope(self, *rows):
        """Scope rows of the quota share, blank in every field not given."""
        blank = dict.fromkeys(self._read(RI_SCOPE).columns, '')
        return pd.DataFrame([{**blank, 'ReinsNumber': '1', 'PortNumber': '1', 'OEDVersion': '4.0.0', **row} for row in rows])

    def _run(self, name, ri_scope, location_df=None, ri_info=None, **filters):
        """Run in its own directory and return the (loss_il, loss_ri) of each location."""
        run_dir = os.path.join(self.tmp.name, name)
        os.makedirs(run_dir)
        files = {
            'location': self.location if location_df is None else location_df,
            'account': self.account,
            'ri_info': self.ri_info if ri_info is None else ri_info,
            'ri_scope': ri_scope,
        }
        params = {}
        for file_name, df in files.items():
            params[self.FILE_PARAMS[file_name]] = os.path.join(run_dir, f'{file_name}.csv')
            df.to_csv(params[self.FILE_PARAMS[file_name]], index=False)
        output_file = os.path.join(run_dir, 'output.csv')
        _run_exposure(output_file, run_dir=os.path.join(run_dir, 'run'), **params, **filters)
        losses = pd.read_csv(output_file, dtype={'LocNumber': str}).groupby('LocNumber')[['loss_il', 'loss_ri']].sum()
        return {loc_number: tuple(row.round(2)) for loc_number, row in losses.iterrows()}

    def _assert_filter_matches_cut_file(self, ri_scope, kept, expected, **filters):
        cut_file = self._run('cut', ri_scope, location_df=self.location[self.location['LocNumber'].isin(kept)])
        self.assertEqual(cut_file, expected)
        self.assertEqual(self._run('filtered', ri_scope, **filters), expected)

    def test_location_no_treaty_covers_has_no_recovery(self):
        self._assert_filter_matches_cut_file(
            self._scope({'AccNumber': 'A2', 'LocNumber': self.LOC_A2}),
            kept=[self.LOC_A1], expected={self.LOC_A1: (87000, 87000)}, location=[self.LOC_A1])

    def test_account_filter_with_treaty_on_another_account_has_no_recovery(self):
        self._assert_filter_matches_cut_file(
            self._scope({'AccNumber': 'A2'}),
            kept=[self.LOC_A1], expected={self.LOC_A1: (87000, 87000)}, account=['A11111'])

    def test_location_filter_keeps_account_level_treaty(self):
        self._assert_filter_matches_cut_file(
            self._scope({'AccNumber': 'A11111'}),
            kept=[self.LOC_A1], expected={self.LOC_A1: (87000, 43500)}, location=[self.LOC_A1])

    def test_account_filter_keeps_portfolio_level_treaty(self):
        self.ri_info = self._quota_share().assign(RiskLevel='SEL')
        self._assert_filter_matches_cut_file(
            self._scope({}),
            kept=[self.LOC_A1], expected={self.LOC_A1: (87000, 43500)}, account=['A11111'])

    def test_filter_listing_every_location_changes_nothing(self):
        """The scope mixes an account level row with a location level one, so dropping only the first is silent."""
        self._assert_filter_matches_cut_file(
            self._scope({'AccNumber': 'A11111'}, {'AccNumber': 'A2', 'LocNumber': self.LOC_A2}),
            kept=[self.LOC_A1, self.LOC_A2],
            expected={self.LOC_A1: (87000, 43500), self.LOC_A2: (87000, 43500)},
            location=[self.LOC_A1, self.LOC_A2])

    def test_treaties_without_scope_give_no_recovery(self):
        """An inuring priority with no scope still gets its RI level, whether or not another priority has one."""
        ri_info = pd.concat([self._quota_share(), self._quota_share(ReinsNumber='2', InuringPriority='2')])
        for name, reins_number, expected_net in (('one_priority', '2', 43500), ('no_priority', '3', 87000)):
            with self.subTest(name):
                losses = self._run(name, self._scope({'AccNumber': 'A11111', 'ReinsNumber': reins_number}), ri_info=ri_info)
                self.assertEqual(losses, {self.LOC_A1: (87000, expected_net), self.LOC_A2: (87000, 87000)})
                with open(os.path.join(self.tmp.name, name, 'run', 'ri_layers.json')) as f:
                    self.assertEqual([layer['inuring_priority'] for layer in json.load(f).values()], [1, 2])


def _write_tiv_multiplier_module(module_path):
    with open(module_path, 'w') as f:
        f.write('''
class ExposurePreAnalysis:
    def __init__(self, exposure_data, exposure_pre_analysis_setting, **kwargs):
        self.exposure_data = exposure_data
        self.multiplier = exposure_pre_analysis_setting['BuildingTIV_multiplier']

    def run(self):
        loc_df = self.exposure_data.location.dataframe
        loc_df['BuildingTIV'] = loc_df['BuildingTIV'] * self.multiplier
''')


def _write_setting_json(setting_path, multiplier):
    with open(setting_path, 'w') as f:
        json.dump({'BuildingTIV_multiplier': multiplier}, f)


class TestRunExposurePreAnalysisHook(ComputationChecker):
    """Regression tests for GH #2115: 'exposure run' must run a model's
    exposure_pre_analysis_module, the same as 'model run' / 'generate-oasis-files'.
    """

    def setUp(self):
        self.tmp = self.tmp_dir()

    def _run_with_hook(self, out, multiplier):
        module_path = os.path.join(self.tmp.name, 'epa.py')
        setting_path = os.path.join(self.tmp.name, 'epa_setting.json')
        _write_tiv_multiplier_module(module_path)
        _write_setting_json(setting_path, multiplier)
        return _run_exposure(
            out,
            oed_location_csv=LOCATION,
            oed_accounts_csv=ACCOUNTS,
            exposure_pre_analysis_module=module_path,
            exposure_pre_analysis_setting_json=setting_path,
        )

    def test_pre_analysis_hook_modifies_exposure_before_keys_and_losses(self):
        baseline_out = os.path.join(self.tmp.name, 'baseline.csv')
        _run_exposure(baseline_out, oed_location_csv=LOCATION, oed_accounts_csv=ACCOUNTS)

        doubled_out = os.path.join(self.tmp.name, 'doubled.csv')
        self._run_with_hook(doubled_out, multiplier=2)

        baseline = pd.read_csv(baseline_out)
        doubled = pd.read_csv(doubled_out)
        pd.testing.assert_series_equal(
            doubled['loss_gul'],
            baseline['loss_gul'] * 2,
            check_names=False,
            rtol=1e-4,
        )

    def test_without_pre_analysis_module_output_is_unaffected(self):
        """Regression guard: adding the hook chain must not change behaviour
        for callers who never set exposure_pre_analysis_module."""
        out = os.path.join(self.tmp.name, 'output.csv')
        _run_exposure(out, oed_location_csv=LOCATION, oed_accounts_csv=ACCOUNTS)
        _assert_output_matches(out, EXPECTED_ACC_LOC)
