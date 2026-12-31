import json
import pathlib
import os
import io
import logging
import re
import numpy as np
import pandas as pd
import responses

from unittest.mock import patch

from ods_tools.oed.common import OdsException, ClassOfBusiness
from ods_tools.oed.exposure import OedExposure
from oasislmf.computation.generate.files import GenerateFiles
from oasislmf.pytools.common.data import items_dtype
from oasislmf.pytools.common.input_files import read_correlations
from oasislmf.utils.exceptions import OasisException, OasisExceptionNoKeys
from oasislmf.utils.defaults import DAMAGE_GROUP_ID_COLS, HAZARD_GROUP_ID_COLS
from oasislmf.utils.path import setcwd
from oasislmf.manager import OasisManager
from .data.common import (
    MIN_MODEL_SETTINGS, MIN_RUN_SETTINGS, MIN_LOC, N2_LOC, MIN_ACC, MIN_INF, MIN_SCP, MIN_KEYS, MIN_KEYS_ERR,
    FAKE_IL_ITEMS_RETURN, GROUP_FIELDS_MODEL_SETTINGS, OLD_GROUP_FIELDS_MODEL_SETTINGS, CORRELATIONS_MODEL_SETTINGS,
    MIN_RUN_CORRELATIONS_SETTINGS, EXPECTED_CORRELATION_CSV,
)
from .test_computation import ComputationChecker


TEST_DIR = pathlib.Path(os.path.realpath(__file__)).parent.parent
LOOKUP_CONFIG = TEST_DIR.joinpath('model_preparation').joinpath('meta_data').joinpath('lookup_config.json')
ISSUE_1989_DATA = pathlib.Path(os.path.realpath(__file__)).parent.joinpath('data', 'issue_1989')
CYBER_RI_DATA = pathlib.Path(os.path.realpath(__file__)).parent.joinpath('data', 'cyber_ri')


class TestGenFiles(ComputationChecker):

    @classmethod
    def setUpClass(cls):
        cls.manager = OasisManager()
        cls.default_args = cls.manager._params_generate_files()

    def setUp(self):
        # Tempfiles
        self.tmp_dirs = self.create_tmp_dirs([a for a in self.default_args.keys() if 'dir' in a])
        self.tmp_files = self.create_tmp_files(
            [a for a in self.default_args.keys() if 'csv' in a] +
            [a for a in self.default_args.keys() if 'path' in a] +
            [a for a in self.default_args.keys() if 'json' in a] +
            ['oed_location_csv__2r']
        )

        self.min_args = {
            'lookup_config_json': LOOKUP_CONFIG,
            'oed_location_csv': self.tmp_files['oed_location_csv'].name,
        }
        self.il_args = {
            **self.min_args,
            'oed_accounts_csv': self.tmp_files['oed_accounts_csv'].name,
        }
        self.ri_args = {
            **self.il_args,
            'oed_info_csv': self.tmp_files['oed_info_csv'].name,
            'oed_scope_csv': self.tmp_files['oed_scope_csv'].name,
        }

        self.write_json(self.tmp_files.get('lookup_complex_config_json'), MIN_RUN_SETTINGS)
        self.write_json(self.tmp_files.get('model_settings_json'), MIN_MODEL_SETTINGS)
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.write_str(self.tmp_files.get('oed_location_csv'), MIN_LOC)
        self.write_str(self.tmp_files.get('oed_location_csv__2r'), N2_LOC)
        self.write_str(self.tmp_files.get('oed_accounts_csv'), MIN_ACC)
        self.write_str(self.tmp_files.get('oed_info_csv'), MIN_INF)
        self.write_str(self.tmp_files.get('oed_scope_csv'), MIN_SCP)
        self.write_str(self.tmp_files.get('keys_data_path'), MIN_KEYS)
        self.write_str(self.tmp_files.get('keys_errors_path'), MIN_KEYS_ERR)

    def test_files__no_input__exception_raised(self):
        with self.assertRaises(OasisException) as context:
            self.manager.generate_files()
        expected_err_msg = 'No pre-generated keys file provided, and no lookup assets provided to generate a keys file'
        self.assertIn(expected_err_msg, str(context.exception))

    @patch('oasislmf.computation.generate.files.GenerateFiles._get_output_dir')
    def test_files__check_return__min_args(self, mock_output_dir):
        with self.tmp_dir() as t_dir:
            expected_run_dir = os.path.join(t_dir, 'runs', 'files-TIMESTAMP')
            mock_output_dir.return_value = expected_run_dir
            file_gen_return = self.manager.generate_files(**{**self.min_args, 'oasis_files_dir': t_dir})

            expected_return = {
                'items': f'{expected_run_dir}/items.bin',
                'coverages': f'{expected_run_dir}/coverages.bin',
                'amplifications': f'{expected_run_dir}/amplifications.bin'
            }
            self.assertEqual(file_gen_return, expected_return)
            for _, filepath in expected_return.items():
                self.assertTrue(os.path.isfile(filepath))
                self.assertTrue(os.path.getsize(filepath) > 0)

    @patch('oasislmf.computation.generate.files.GenerateFiles._get_output_dir')
    def test_files__check_return__il_args(self, mock_output_dir):
        with self.tmp_dir() as t_dir:
            expected_run_dir = os.path.join(t_dir, 'runs', 'files-TIMESTAMP')
            mock_output_dir.return_value = expected_run_dir
            file_gen_return = self.manager.generate_files(**{**self.il_args, 'oasis_files_dir': t_dir})

            expected_return = {
                'items': f'{expected_run_dir}/items.bin',
                'coverages': f'{expected_run_dir}/coverages.bin',
                'amplifications': f'{expected_run_dir}/amplifications.bin',
                'fm_policytc': f'{expected_run_dir}/fm_policytc.bin',
                'fm_profile': f'{expected_run_dir}/fm_profile.bin',
                'fm_programme': f'{expected_run_dir}/fm_programme.bin',
                'fm_xref': f'{expected_run_dir}/fm_xref.bin'
            }
            self.assertEqual(file_gen_return, expected_return)
            for _, filepath in expected_return.items():
                self.assertTrue(os.path.isfile(filepath))
                self.assertTrue(os.path.getsize(filepath) > 0)

    @patch('oasislmf.computation.generate.files.validate_account_location_references')
    def test_files__cyber_class_of_business__no_location_file__does_not_raise(self, mock_validate):
        # Regression test: for classes of business such as Cyber/Liability, no location
        # file is required so exposure_data.location can legitimately be None. GenerateFiles.run()
        # must not crash trying to access .dataframe on it - it should pass None through instead.
        account_df = pd.read_csv(io.StringIO(MIN_ACC))
        exposure_data = OedExposure(
            location=None,
            account=account_df,
            class_of_business=ClassOfBusiness.cyb,
            use_field=True,
        )

        with self.tmp_dir() as t_dir:
            try:
                self.manager.generate_files(
                    exposure_data=exposure_data,
                    lookup_config_json=LOOKUP_CONFIG,
                    oasis_files_dir=t_dir,
                )
            except AttributeError as e:
                self.fail(f"generate_files() raised AttributeError instead of handling a None location: {e}")
            except Exception:
                # Downstream keys lookup/GUL processing isn't exercised by this minimal
                # account-only fixture - only the location=None handling is under test here.
                pass

            mock_validate.assert_called_once()
            self.assertIsNone(mock_validate.call_args[0][0])

    def test_files__cyber_class_of_business__no_location_file__ri_files_generated(self):
        # Regression test: reinsurance on an account only portfolio (e.g. cyber, no location
        # file) crashed reading exposure_data.location, and then on the missing LocNumber column.
        with self.tmp_dir() as t_dir:
            file_gen_return = self.manager.generate_files(
                oed_accounts_csv=str(CYBER_RI_DATA.joinpath('account.csv')),
                oed_info_csv=str(CYBER_RI_DATA.joinpath('ri_info.csv')),
                oed_scope_csv=str(CYBER_RI_DATA.joinpath('ri_scope.csv')),
                keys_data_path=str(CYBER_RI_DATA.joinpath('keys.csv')),
                keys_errors_path=str(CYBER_RI_DATA.joinpath('keys-errors.csv')),
                oasis_files_dir=t_dir,
            )

            self.assertTrue(os.path.isdir(file_gen_return['RI_1']))
            with open(file_gen_return['ri_layers']) as f:
                ri_layers = json.load(f)
            self.assertEqual(list(ri_layers), ['1'])
            self.assertEqual(ri_layers['1']['risk_level'], 'ACC')
            for fname in ('fm_programme.bin', 'fm_profile.bin', 'fm_policytc.bin', 'fm_xref.bin'):
                self.assertTrue(os.path.getsize(os.path.join(file_gen_return['RI_1'], fname)) > 0)

    def test_files__cyber_class_of_business__no_location_file__multi_layer_account__ri_programme_not_duplicated(self):
        # Without a location file loc_id is per account, so a second layer on account 1
        # repeats its loc_id. The RI xref must not repeat items, or fmpy counts their loss twice.
        from oasislmf.pytools.common.data import fm_programme_dtype
        with self.tmp_dir() as t_dir:
            file_gen_return = self.manager.generate_files(
                oed_accounts_csv=str(CYBER_RI_DATA.joinpath('account_layers.csv')),
                oed_info_csv=str(CYBER_RI_DATA.joinpath('ri_info.csv')),
                oed_scope_csv=str(CYBER_RI_DATA.joinpath('ri_scope.csv')),
                keys_data_path=str(CYBER_RI_DATA.joinpath('keys.csv')),
                keys_errors_path=str(CYBER_RI_DATA.joinpath('keys-errors.csv')),
                oasis_files_dir=t_dir,
            )

            programme = pd.DataFrame(np.fromfile(os.path.join(file_gen_return['RI_1'], 'fm_programme.bin'), dtype=fm_programme_dtype))
            self.assertFalse(programme.duplicated().any(), programme[programme.duplicated(keep=False)])

    def test_files__check_return__ri_args__given_output_dir(self):
        with self.tmp_dir() as t_dir:
            expected_run_dir = t_dir
            file_gen_return = self.manager.generate_files(**{**self.ri_args, 'oasis_files_dir': t_dir})
            expected_return = {
                'items': f'{expected_run_dir}/items.bin',
                'coverages': f'{expected_run_dir}/coverages.bin',
                'amplifications': f'{expected_run_dir}/amplifications.bin',
                'fm_policytc': f'{expected_run_dir}/fm_policytc.bin',
                'fm_profile': f'{expected_run_dir}/fm_profile.bin',
                'fm_programme': f'{expected_run_dir}/fm_programme.bin',
                'fm_xref': f'{expected_run_dir}/fm_xref.bin',
                'ri_layers': f'{expected_run_dir}/ri_layers.json',
                'ri_inuring_priority_output_levels': f'{expected_run_dir}/ri_inuring_priority_output_levels.json',
                'RI_1': f'{expected_run_dir}/RI_1'
            }
            self.assertEqual(file_gen_return, expected_return)
            for _, filepath in expected_return.items():
                if filepath.endswith('RI_1'):
                    self.assertTrue(os.path.isdir(filepath))
                else:
                    self.assertTrue(os.path.isfile(filepath))
                    self.assertTrue(os.path.getsize(filepath) > 0)

    @patch('oasislmf.computation.generate.files.get_il_input_items')
    def test_files__fm_aggregation__str_to_int_called(self, mock_get_il_items):
        mock_get_il_items.return_value = (FAKE_IL_ITEMS_RETURN, {})
        with self.tmp_dir() as t_dir:
            with setcwd(t_dir):
                expected_fm_agg_profile = self.default_args['profile_fm_agg']
                celery_mangled_fm_agg = {str(key): val for key, val in expected_fm_agg_profile.items()}

                call_args = {**self.il_args, 'profile_fm_agg': celery_mangled_fm_agg}
                file_gen_return = self.manager.generate_files(**call_args)

                mock_get_il_items.assert_called_once()
                called_fm_agg = mock_get_il_items.call_args.kwargs['fm_aggregation_profile']
                self.assertEqual(called_fm_agg, expected_fm_agg_profile)

    @responses.activate
    @patch('oasislmf.computation.generate.files.get_il_input_items')
    def test_files__reporting_currency__is_set_valid(self, mock_get_il_items):
        currency_config = {
            "currency_conversion_type": "FxCurrencyRates",
            "datetime": "2018-10-10"
        }

        responses.add(
            responses.GET,
            re.compile(r'https://(theforexapi|theratesapi)\.com/api/.*'),
            json={'rates': {"JPY": 180.4}},
            status=200
        )
        mock_get_il_items.return_value = (FAKE_IL_ITEMS_RETURN, {})
        currency_config_file = self.tmp_files.get('currency_conversion_json')
        self.write_json(currency_config_file, currency_config)
        CURRENCY = 'JPY'

        with self.tmp_dir() as t_dir:
            with setcwd(t_dir):
                call_args = {
                    **self.il_args,
                    'reporting_currency': CURRENCY,
                    'currency_conversion_json': currency_config_file.name
                }
                self.manager.generate_files(**call_args)
                loc_df = mock_get_il_items.call_args.kwargs['exposure_data'].location.dataframe
                acc_df = mock_get_il_items.call_args.kwargs['exposure_data'].account.dataframe
                self.assertEqual(loc_df['LocCurrency'].unique().astype("string[pyarrow]").tolist(), [CURRENCY])
                self.assertEqual(acc_df['AccCurrency'].unique().astype("string[pyarrow]").tolist(), [CURRENCY])

    def test_files__reporting_currency__is_set_invalid(self):
        CURRENCY = 'JPY'
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OdsException) as context:
                call_args = {**self.ri_args, 'oasis_files_dir': t_dir, 'reporting_currency': CURRENCY}
                file_gen_return = self.manager.generate_files(**call_args)
            expected_err_msg = f'Currency Convertion needs to be specified in order to convert term to reporting currency {CURRENCY}'
            self.assertIn(expected_err_msg, str(context.exception))

    def test_files__model_settings_given__group_fields_are_missing__warning_logged(self):
        model_settings_file = self.tmp_files.get('model_settings_json').name
        with self.tmp_dir() as t_dir:
            with self._caplog.at_level(logging.WARN):
                call_args = {**self.ri_args, 'oasis_files_dir': t_dir, 'model_settings_json': model_settings_file}
                file_gen_return = self.manager.generate_files(**call_args)
                self.assertIn('WARNING: Failed to load "damage_group_fields"', self._caplog.messages[0])
                self.assertIn('WARNING: Failed to load "hazard_group_fields"', self._caplog.messages[1])

    def test_files__model_settings_given__group_fields_are_set(self):
        model_settings_file = self.tmp_files.get('model_settings_json')
        self.write_json(model_settings_file, GROUP_FIELDS_MODEL_SETTINGS)
        with self.tmp_dir() as t_dir:
            call_args = {**self.ri_args, 'oasis_files_dir': t_dir, 'model_settings_json': model_settings_file.name}
            file_gen_return = self.manager.generate_files(**call_args)

    def test_files__model_settings_given__old_group_fields_are_valid(self):
        model_settings_file = self.tmp_files.get('model_settings_json')
        self.write_json(model_settings_file, OLD_GROUP_FIELDS_MODEL_SETTINGS)
        with self.tmp_dir() as t_dir:
            call_args = {**self.ri_args, 'oasis_files_dir': t_dir, 'model_settings_json': model_settings_file.name}
            file_gen_return = self.manager.generate_files(**call_args)

    @patch('oasislmf.computation.generate.files.GenerateFiles._get_output_dir')
    def test_files__group_id_cols_and_the_model_settings(self, mock_output_dir):
        """The model settings' group fields apply unless the parameter is set to something else.

        Two ways this broke: a guard read self.kwargs['group_id_cols'], which is not a parameter,
        so -G could never beat the model settings; and once fixed to test for the parameter's
        presence, the model settings could never apply on the platform, whose worker passes
        every parameter with its default filled in. Passing the default explicitly is that
        platform call.

        Asserted through the group ids a run writes -- group_id on items.bin, hazard_group_id on
        correlations.bin -- for a 3-building location under 'items', so each building is its own
        item: building-level columns give three groups per peril correlation group, location-level
        columns give one. The location's two perils sit in different correlation groups, which the
        hash includes, so the counts are 6 and 2.
        """
        location_cols = ['PortNumber', 'AccNumber', 'LocNumber']
        building_cols = location_cols + ['building_id']

        loc_df = pd.read_csv(io.StringIO(MIN_LOC))
        loc_df['NumberOfBuildings'] = 3
        self.write_str(self.tmp_files.get('oed_location_csv'), loc_df.to_csv(index=False))
        model_settings_file = self.tmp_files.get('model_settings_json')

        def groups(model_fields, **cols):
            self.write_json(model_settings_file, {
                **CORRELATIONS_MODEL_SETTINGS,
                "model_settings": {"correlation_settings": [
                    {"peril_correlation_group": 1, "damage_correlation_value": "0.7", "hazard_correlation_value": "0.4"},
                    {"peril_correlation_group": 2, "damage_correlation_value": "0.5", "hazard_correlation_value": "0.2"}]},
                "data_settings": {"damage_group_fields": model_fields, "hazard_group_fields": model_fields}})
            with self.tmp_dir() as t_dir:
                run_dir = os.path.join(t_dir, 'runs', 'files-TIMESTAMP')
                mock_output_dir.return_value = run_dir
                self.manager.generate_files(**{
                    **self.min_args, 'oasis_files_dir': t_dir,
                    'model_settings_json': model_settings_file.name,
                    'disaggregation': 'items', **cols})
                items = np.fromfile(os.path.join(run_dir, 'items.bin'), dtype=items_dtype)
                hazard_group_ids = set(read_correlations(run_dir)['hazard_group_id'].tolist())
            return len(set(items['group_id'].tolist())), len(hazard_group_ids)

        defaults = {'damage_group_id_cols': DAMAGE_GROUP_ID_COLS, 'hazard_group_id_cols': HAZARD_GROUP_ID_COLS}
        overrides = {'damage_group_id_cols': building_cols, 'hazard_group_id_cols': building_cols}
        for case, model_fields, cols, expected in (
                ('location-level model settings', location_cols, {}, (2, 2)),
                ('building-level model settings', building_cols, {}, (6, 6)),
                ('the platform passes the defaults', building_cols, defaults, (6, 6)),
                ('the parameters override the model', location_cols, overrides, (6, 6)),
        ):
            with self.subTest(case):
                self.assertEqual(groups(model_fields, **cols), expected, '(damage groups, hazard groups)')

    @patch('oasislmf.computation.generate.files.GenerateFiles._get_output_dir')
    def test_files__model_group_fields_missing_from_the_location_file__issue_2384(self, mock_output_dir):
        """Group fields missing from the location file are dropped, and the model settings are left unchanged.

        Two locations, each with WSS and WTC, which sit in different peril correlation groups, so
        grouping by location gives 4 damage and 4 hazard groups with correlations on and 2 with them
        off. A missing field used to be removed from the model settings' list, and with correlations
        on peril_correlation_group was appended to it. Two missing fields next to each other used to
        leave the second one in, and hashing group_id failed with a KeyError. When every field is
        missing the default fields apply; with correlations on, peril_correlation_group used to be
        left on its own, which gave 2 groups across the whole portfolio.
        """
        keys_file = self.tmp_files.get('keys_data_path')
        self.write_str(keys_file, "LocID,PerilID,CoverageTypeID,AreaPerilID,VulnerabilityID\n" + "".join(
            f"{loc_id},{peril},1,{areaperil_id},{vulnerability_id}\n"
            for loc_id in (1, 2) for peril, areaperil_id, vulnerability_id in (('WSS', 154, 8), ('WTC', 54, 2))))
        model_settings_file = self.tmp_files.get('model_settings_json')
        correlation_settings = [
            {"peril_correlation_group": 1, "damage_correlation_value": "0.7", "hazard_correlation_value": "0.4"},
            {"peril_correlation_group": 2, "damage_correlation_value": "0.5", "hazard_correlation_value": "0.2"}]
        one_missing = ['PortNumber', 'GeogName1', 'LocNumber']
        adjacent_missing = ['PortNumber', 'GeogName1', 'GeogName2', 'LocNumber']
        every_one_missing = ['GeogName1', 'GeogName2']

        for case, fields, correlations, expected in (
                ('one field missing, correlations on', one_missing, True, (4, 4)),
                ('adjacent fields missing, correlations off', adjacent_missing, False, (2, 2)),
                ('adjacent fields missing, correlations on', adjacent_missing, True, (4, 4)),
                ('every field missing, correlations off', every_one_missing, False, (2, 2)),
                ('every field missing, correlations on', every_one_missing, True, (4, 4)),
        ):
            with self.subTest(case), self.tmp_dir() as t_dir:
                self.write_json(model_settings_file, {
                    **CORRELATIONS_MODEL_SETTINGS,
                    "model_settings": {"correlation_settings": correlation_settings} if correlations else {},
                    "data_settings": {"damage_group_fields": list(fields), "hazard_group_fields": list(fields)}})
                run_dir = os.path.join(t_dir, 'runs', 'files-TIMESTAMP')
                mock_output_dir.return_value = run_dir
                step = GenerateFiles(**{
                    **self.min_args,
                    'oed_location_csv': self.tmp_files.get('oed_location_csv__2r').name,
                    'oasis_files_dir': t_dir,
                    'keys_data_path': keys_file.name,
                    'keys_errors_path': self.tmp_files.get('keys_errors_path').name,
                    'model_settings_json': model_settings_file.name})
                step.run()
                items = np.fromfile(os.path.join(run_dir, 'items.bin'), dtype=items_dtype)
                hazard_group_ids = set(read_correlations(run_dir)['hazard_group_id'].tolist())

                self.assertEqual((len(set(items['group_id'].tolist())), len(hazard_group_ids)), expected,
                                 '(damage groups, hazard groups)')
                self.assertEqual(step.settings['data_settings']['damage_group_fields'], fields)
                self.assertEqual(step.settings['data_settings']['hazard_group_fields'], fields)

    @patch('oasislmf.computation.generate.files.GenerateFiles._get_output_dir')
    def test_files__cyber_class_of_business__no_location_file__missing_group_fields_use_the_account(self, mock_output_dir):
        """Without a location file, the fallback group fields leave out LocNumber, which an account file doesn't have.

        Four accounts with one peril each, so grouping by account gives 4 damage and 4 hazard
        groups. Falling back to all the default fields failed with a KeyError on LocNumber.
        """
        model_settings_file = self.tmp_files.get('model_settings_json')
        correlation_settings = [
            {"peril_correlation_group": 1, "damage_correlation_value": "0.7", "hazard_correlation_value": "0.4"}]

        for fields in ({'hazard_group_fields': ['areaperil_id']},
                       {'damage_group_fields': ['LocNumber'], 'hazard_group_fields': ['LocNumber']}):
            for correlations in (False, True):
                with self.subTest(fields=fields, correlations=correlations), self.tmp_dir() as t_dir:
                    self.write_json(model_settings_file, {
                        "version": "3",
                        "model_settings": {"correlation_settings": correlation_settings} if correlations else {},
                        "lookup_settings": {"supported_perils": [
                            {"id": "CSB", "desc": "Cyber Security Data and Privacy Breach", "peril_correlation_group": 1}]},
                        "model_default_samples": 10,
                        "data_settings": fields})
                    run_dir = os.path.join(t_dir, 'runs', 'files-TIMESTAMP')
                    mock_output_dir.return_value = run_dir
                    self.manager.generate_files(
                        oed_accounts_csv=str(CYBER_RI_DATA.joinpath('account.csv')),
                        keys_data_path=str(CYBER_RI_DATA.joinpath('keys.csv')),
                        keys_errors_path=str(CYBER_RI_DATA.joinpath('keys-errors.csv')),
                        model_settings_json=model_settings_file.name,
                        oasis_files_dir=t_dir,
                    )
                    items = np.fromfile(os.path.join(run_dir, 'items.bin'), dtype=items_dtype)
                    hazard_group_ids = set(read_correlations(run_dir)['hazard_group_id'].tolist())

                    self.assertEqual((len(set(items['group_id'].tolist())), len(hazard_group_ids)), (4, 4),
                                     '(damage groups, hazard groups)')

    @patch('oasislmf.computation.generate.files.GenerateFiles._get_output_dir')
    def test_files__the_deprecated_do_disaggregation_is_honoured_on_every_route(self, mock_output_dir):
        """do_disaggregation given on its own still chooses the mode; given with disaggregation, it loses.

        It once could not: disaggregation defaulted to 'samples', and every route into this step
        fills unset parameters with their defaults, so an explicit do_disaggregation=False was
        overridden and the location's TIV split across packed buildings -- a change in losses whose
        only signal was a deprecation warning.

        The routes are the keyword call (CLI and MDK config arrive this way), the platform worker's
        call (every default filled in by _params_generate_oasis_files), and computation_settings in
        the analysis settings, which only that call merges in.

        The mode is read from what generation writes for a 3-building location: 'items' writes three
        times the items of 'none', and 'samples' writes as many items as 'none' but records the three
        buildings in coverage_buildings.
        """
        import numpy as np
        from oasislmf.pytools.common.data import items_dtype
        from oasislmf.pytools.common.input_files import read_coverage_buildings

        loc_df = pd.read_csv(io.StringIO(MIN_LOC))
        loc_df['NumberOfBuildings'] = 3
        self.write_str(self.tmp_files.get('oed_location_csv'), loc_df.to_csv(index=False))
        analysis_settings_file = self.tmp_files.get('analysis_settings_json')

        def written_mode(route, computation_settings=None, **given):
            self.write_json(analysis_settings_file, {**MIN_RUN_SETTINGS, 'computation_settings': computation_settings or {}})
            with self.tmp_dir() as t_dir:
                run_dir = os.path.join(t_dir, 'runs', 'files-TIMESTAMP')
                mock_output_dir.return_value = run_dir
                kwargs = {**self.min_args, 'oasis_files_dir': t_dir,
                          'analysis_settings_json': analysis_settings_file.name, **given}
                if route == 'platform':
                    kwargs = self.manager._params_generate_oasis_files(**kwargs)
                self.manager.generate_files(**kwargs)
                n_items = len(np.fromfile(os.path.join(run_dir, 'items.bin'), dtype=items_dtype))
                # absent unless some coverage has more than one building
                n_buildings = int(np.abs(read_coverage_buildings(run_dir)['n_building']).max(initial=1))
            return n_items, n_buildings

        n_none, _ = written_mode('keyword', disaggregation='none')
        signature = {'none': (n_none, 1), 'items': (3 * n_none, 1), 'samples': (n_none, 3)}

        for route, given, expected in (
                ('keyword', {}, 'samples'),
                ('platform', {}, 'samples'),
                ('keyword', {'do_disaggregation': False}, 'none'),
                ('keyword', {'do_disaggregation': True}, 'items'),
                ('platform', {'do_disaggregation': False}, 'none'),
                ('platform', {'do_disaggregation': True}, 'items'),
                ('platform', {'computation_settings': {'do_disaggregation': False}}, 'none'),
                ('keyword', {'disaggregation': 'samples', 'do_disaggregation': False}, 'samples'),
                ('platform', {'disaggregation': 'none', 'do_disaggregation': True}, 'none'),
        ):
            with self.subTest(route=route, **given):
                self.assertEqual(written_mode(route, **given), signature[expected], '(items, buildings per coverage)')

    def test_files__keys_csv__is_given(self):

        keys_file = self.tmp_files.get('keys_data_path').name
        keys_err_file = self.tmp_files.get('keys_errors_path').name
        with self.tmp_dir() as t_dir:
            call_args = {**self.ri_args,
                         'oasis_files_dir': t_dir,
                         'keys_data_path': keys_file,
                         'keys_errors_path': keys_err_file}
            file_gen_return = self.manager.generate_files(**call_args)

    def test_files__level_with_no_matching_terms__acc_idx_populated__issue_1989(self):
        # Regression test for issue #1989: check that file generation succeeds
        # when an FM level has policy terms defined but none of them apply to the
        # perils returned by the keys lookup.
        with self.tmp_dir() as t_dir:
            call_args = {
                'oed_location_csv': str(ISSUE_1989_DATA.joinpath('location.csv')),
                'oed_accounts_csv': str(ISSUE_1989_DATA.joinpath('account.csv')),
                'keys_data_path': str(ISSUE_1989_DATA.joinpath('keys.csv')),
                'keys_errors_path': str(ISSUE_1989_DATA.joinpath('keys-errors.csv')),
                'oasis_files_dir': t_dir,
                'check_oed': False,
            }
            # must not raise ValueError: cannot convert NA to integer
            self.manager.generate_files(**call_args)

            # intermediate files default to binary / parquet, without csv copies
            self.assertFalse(os.path.exists(os.path.join(t_dir, 'correlations.csv')))
            self.assertFalse(os.path.exists(os.path.join(t_dir, 'fm_summary_map.csv')))
            self.assertFalse(os.path.exists(os.path.join(t_dir, 'gul_summary_map.csv')))
            self.assertTrue(os.path.exists(os.path.join(t_dir, 'gul_summary_map.parquet')))
            self.assertTrue(os.path.exists(os.path.join(t_dir, 'gul_errors_map.parquet')))

            fm_summary_map = pd.read_parquet(os.path.join(t_dir, 'fm_summary_map.parquet'))
            # acc_idx must be fully populated (the single item maps to account index 0)
            self.assertFalse(fm_summary_map['acc_idx'].isna().any())
            self.assertEqual(fm_summary_map['acc_idx'].tolist(), [0])
            self.assertEqual(fm_summary_map['layer_id'].tolist(), [1])

    def generate_with_section_keys(self, t_dir, section_ids):
        """Generate files from keys giving each of N2_LOC's two locations one row per section_id."""
        keys_file = self.tmp_files.get('keys_data_path').name
        self.write_str(self.tmp_files.get('keys_data_path'), "LocID,PerilID,CoverageTypeID,AreaPerilID,VulnerabilityID,section_id\n" + "".join(
            f"{loc_id},WTC,1,54,2,{section}\n" for loc_id, sections in ((1, section_ids[0]), (2, section_ids[1])) for section in sections))
        return self.manager.generate_files(**{
            **self.min_args,
            'oed_location_csv': self.tmp_files.get('oed_location_csv__2r').name,
            'oasis_files_dir': t_dir,
            'keys_data_path': keys_file,
            'keys_errors_path': self.tmp_files.get('keys_errors_path').name,
        })

    def test_files__keys_csv__section_ids_are_read_as_written(self):
        # one row per section, a value listing two, and a float id from a key server that writes them
        with self.tmp_dir() as t_dir:
            self.generate_with_section_keys(t_dir, [['3', '5'], ['1;2', '3.0']])
            sections = pd.read_csv(os.path.join(t_dir, 'sections.csv'))
        self.assertEqual(sorted(sections['section_id']), [1, 2, 3, 5])

    def test_files__keys_csv__blank_section_id__error_is_raised(self):
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OasisException) as context:
                self.generate_with_section_keys(t_dir, [['3'], ['']])
        self.assertIn('section_id value(s) are missing or not whole numbers, e.g. loc_id 2 peril WTC', str(context.exception))

    def test_files__keys_csv__missing_loc_id__error_is_raised(self):
        keys_file = self.tmp_files.get('keys_data_path').name
        keys_err_file = self.tmp_files.get('keys_errors_path').name
        loc_file = self.tmp_files.get('oed_location_csv__2r').name
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OasisException) as context:
                call_args = {**self.ri_args,
                             'oasis_files_dir': t_dir,
                             'oed_location_csv': loc_file,
                             'keys_data_path': keys_file,
                             'keys_errors_path': keys_err_file}
                file_gen_return = self.manager.generate_files(**call_args)
        expected_err_msg = 'Lookup error: missing "loc_id" values from keys return: [2]'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_files__error_file_not_given__missing_loc_id__error_is_raised(self):
        keys_file = self.tmp_files.get('keys_data_path').name
        keys_err_file = self.tmp_files.get('keys_errors_path').name
        loc_file = self.tmp_files.get('oed_location_csv__2r').name
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OasisException) as context:
                call_args = {**self.ri_args,
                             'oasis_files_dir': t_dir,
                             'oed_location_csv': loc_file,
                             'keys_data_path': keys_file}
                file_gen_return = self.manager.generate_files(**call_args)
        expected_err_msg = 'Lookup error: missing "loc_id" values from keys return: [2]'
        self.assertIn(expected_err_msg, str(context.exception))

    @patch('oasislmf.computation.generate.files.establish_correlations')
    def test_files__model_settings_given__analysis_settings_replace_correlations(self, establish_correlations):
        model_settings_file = self.tmp_files.get('model_settings_json')
        self.write_json(model_settings_file, CORRELATIONS_MODEL_SETTINGS)
        analysis_settings_file = self.tmp_files.get('analysis_settings_json')
        self.write_json(analysis_settings_file, MIN_RUN_CORRELATIONS_SETTINGS)
        with self.tmp_dir() as t_dir:
            call_args = {
                **self.ri_args,
                'oasis_files_dir': t_dir,
                'model_settings_json': model_settings_file.name,
                'analysis_settings_json': analysis_settings_file.name
            }
            self.manager.generate_files(**call_args)
            establish_correlations.assert_called_once()
            used_correlations = establish_correlations.call_args.kwargs['model_settings']
            self.assertEqual(used_correlations['model_settings']['correlation_settings'],
                             MIN_RUN_CORRELATIONS_SETTINGS['model_settings']['correlation_settings'])

    @patch('oasislmf.computation.generate.files.GenerateFiles._get_output_dir')
    def test_files__given_legacy_correlation_settings__correlation_csv_file_created(self, mock_output_dir):
        LEGACY_CORRELATIONS_SETTINGS = {
            "version": "3",
            "model_settings": {},
            "correlation_settings": [
                {"peril_correlation_group": 1, "damage_correlation_value": "0.7", "hazard_correlation_value": "0.4"},
                {"peril_correlation_group": 2, "damage_correlation_value": "0.5", "hazard_correlation_value": "0.2"}
            ],
            "lookup_settings": {
                "supported_perils": [
                    {"id": "WSS", "desc": "Single Peril: Storm Surge", "peril_correlation_group": 1},
                    {"id": "WTC", "desc": "Single Peril: Tropical Cyclone", "peril_correlation_group": 2},
                    {"id": "WW1", "desc": "Group Peril: Windstorm with storm surge"},
                    {"id": "WW2", "desc": "Group Peril: Windstorm w/o storm surge"}
                ]
            },
            "model_default_samples": 10,
            "data_settings": {
                "damage_group_fields": ["PortNumber", "AccNumber", "LocNumber"],
                "hazard_group_fields": ["PortNumber", "AccNumber", "LocNumber"]
            }
        }
        model_settings_file = self.tmp_files.get('model_settings_json')
        self.write_json(model_settings_file, LEGACY_CORRELATIONS_SETTINGS)

        with self.tmp_dir() as t_dir:
            # Run
            expected_run_dir = os.path.join(t_dir, 'runs', 'files-TIMESTAMP')
            mock_output_dir.return_value = expected_run_dir
            call_args = {
                **self.ri_args,
                'oasis_files_dir': t_dir,
                'model_settings_json': model_settings_file.name,
                'intermediary_csv': True,
            }
            file_gen_return = self.manager.generate_files(**call_args)

            # check correlations files exist
            correlations_csv_path = os.path.join(expected_run_dir, 'correlations.csv')
            correlations_bin_path = os.path.join(expected_run_dir, 'correlations.bin')
            self.assertTrue(os.path.exists(correlations_csv_path))
            self.assertTrue(os.path.exists(correlations_bin_path))

            # check correlations csv content
            correlations_csv_data = self.read_file(correlations_csv_path)
            self.assertEqual(EXPECTED_CORRELATION_CSV, correlations_csv_data)

    @patch('oasislmf.computation.generate.files.GenerateFiles._get_output_dir')
    def test_files__given_new_correlation_settings__correlation_csv_file_created(self, mock_output_dir):
        NEW_CORRELATIONS_SETTINGS = {
            "version": "3",
            "model_settings": {
                "correlation_settings": [
                    {"peril_correlation_group": 1, "damage_correlation_value": "0.7", "hazard_correlation_value": "0.4"},
                    {"peril_correlation_group": 2, "damage_correlation_value": "0.5", "hazard_correlation_value": "0.2"}
                ],
            },
            "lookup_settings": {
                "supported_perils": [
                    {"id": "WSS", "desc": "Single Peril: Storm Surge", "peril_correlation_group": 1},
                    {"id": "WTC", "desc": "Single Peril: Tropical Cyclone", "peril_correlation_group": 2},
                    {"id": "WW1", "desc": "Group Peril: Windstorm with storm surge"},
                    {"id": "WW2", "desc": "Group Peril: Windstorm w/o storm surge"}
                ]
            },
            "model_default_samples": 10,
            "data_settings": {
                "damage_group_fields": ["PortNumber", "AccNumber", "LocNumber"],
                "hazard_group_fields": ["PortNumber", "AccNumber", "LocNumber"]
            }
        }
        model_settings_file = self.tmp_files.get('model_settings_json')
        self.write_json(model_settings_file, NEW_CORRELATIONS_SETTINGS)

        with self.tmp_dir() as t_dir:
            # Run
            expected_run_dir = os.path.join(t_dir, 'runs', 'files-TIMESTAMP')
            mock_output_dir.return_value = expected_run_dir
            call_args = {
                **self.ri_args,
                'oasis_files_dir': t_dir,
                'model_settings_json': model_settings_file.name,
                'intermediary_csv': True,
            }
            file_gen_return = self.manager.generate_files(**call_args)

            # check correlations files exist
            correlations_csv_path = os.path.join(expected_run_dir, 'correlations.csv')
            correlations_bin_path = os.path.join(expected_run_dir, 'correlations.bin')
            self.assertTrue(os.path.exists(correlations_csv_path))
            self.assertTrue(os.path.exists(correlations_bin_path))

            # check correlations csv content
            correlations_csv_data = self.read_file(correlations_csv_path)
            self.assertEqual(EXPECTED_CORRELATION_CSV, correlations_csv_data)

    @patch('oasislmf.computation.generate.files.GenerateFiles._get_output_dir')
    def test_files__percent_of_tiv_terms_match_disaggregation(self, mock_output_dir):
        """A percentage-of-TIV term must resolve to the same absolute amount either way.

        coverages.bin holds the PER-BUILDING tiv under packing (generation divides by
        NumberOfBuildings and does not expand rows), so a node's own tiv has to be reconstructed
        by multiplying by however many buildings that node covers -- tiv_buildings_site for a
        risk-keyed level, tiv_buildings_above for everything else. Get the factor wrong and the
        term silently comes out N times too small, which is what happened before those two columns
        existed. Nothing else in the suite exercises a percentage term under packing.

        The two IsAggregate values pull the factors in opposite directions and are the point of
        the test:
          IsAggregate=1 -> one site node per building, so a site-level term sees ONE building's
                           tiv (100), even though the location totals 300.
          IsAggregate=0 -> every building shares risk_id 1, so the single site node sees ALL
                           three buildings (300).

        Both factors need exercising, so there are two percentage terms at different rates: a
        location deductible (site level, risk-keyed -> tiv_buildings_site) at 10%, and a policy
        deductible (above the site levels -> tiv_buildings_above) at 20%. The policy term always
        covers the whole location, so it is 60 either way; different rates keep the two terms
        distinguishable in the profile.
        """
        import io
        import numpy as np
        from oasislmf.pytools.common.data import fm_profile_dtype, oasis_float

        acc_df = pd.read_csv(io.StringIO(MIN_ACC))
        acc_df['PolDed6All'] = 0.2          # 20% ...
        acc_df['PolDedType6All'] = 2        # ... of TIV, above the site levels
        self.write_str(self.tmp_files.get('oed_accounts_csv'), acc_df.to_csv(index=False))

        def _deductibles(is_aggregate, **mode):
            loc_df = pd.read_csv(io.StringIO(MIN_LOC))
            loc_df['BuildingTIV'] = 300.0
            loc_df['NumberOfBuildings'] = 3
            loc_df['IsAggregate'] = is_aggregate
            loc_df['LocDed6All'] = 0.1          # 10% ...
            loc_df['LocDedType6All'] = 2        # ... of TIV
            loc_df['LocPeril'] = loc_df['LocPerilsCovered']   # required once a loc term is set
            self.write_str(self.tmp_files.get('oed_location_csv'), loc_df.to_csv(index=False))
            with self.tmp_dir() as t_dir:
                run_dir = os.path.join(t_dir, 'runs', 'files-TIMESTAMP')
                mock_output_dir.return_value = run_dir
                written = self.manager.generate_files(**{**self.il_args, 'oasis_files_dir': t_dir, **mode})
                profile = np.fromfile(written['fm_profile'], dtype=fm_profile_dtype)
                tiv = np.fromfile(written['coverages'], dtype=oasis_float)
                return sorted({round(float(d), 4) for d in profile['deductible1'] if d}), tiv

        # (site term, policy term): the policy term covers all three buildings either way
        for is_aggregate, expected in ((1, (10.0, 60.0)), (0, (30.0, 60.0))):
            with self.subTest(IsAggregate=is_aggregate):
                packed, packed_tiv = _deductibles(is_aggregate, disaggregation='samples')
                disagg, disagg_tiv = _deductibles(is_aggregate, disaggregation='items')

                # the premise: packing carries one coverage at the per-building tiv, row
                # disaggregation carries one per building
                self.assertEqual(len(packed_tiv), len(disagg_tiv) // 3)
                self.assertAlmostEqual(float(packed_tiv.sum()) * 3, float(disagg_tiv.sum()), places=3)

                self.assertEqual(packed, disagg)
                for amount in expected:
                    self.assertIn(amount, packed)


class TestGenFilesEmptyKeys(ComputationChecker):
    """Tests that empty keys.csv is reported as OasisExceptionNoKeys, not a generic OasisException."""

    @classmethod
    def setUpClass(cls):
        cls.manager = OasisManager()

    def _base_args(self, keys_path, t_dir):
        import tempfile
        loc_file = tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False)
        loc_file.write(MIN_LOC)
        loc_file.flush()
        return {
            'oed_location_csv': loc_file.name,
            'keys_data_path': keys_path,
            'oasis_files_dir': t_dir,
        }, loc_file

    def test_files__header_only_keys__raises_no_keys(self):
        """Header-only keys.csv (empty DataFrame) must raise OasisExceptionNoKeys."""
        with self.tmp_dir() as t_dir:
            keys_path = os.path.join(t_dir, 'keys.csv')
            with open(keys_path, 'w') as f:
                f.write('LocID,PerilID,CoverageTypeID,AreaPerilID,VulnerabilityID\n')
            args, loc_file = self._base_args(keys_path, t_dir)
            try:
                with self.assertRaises(OasisExceptionNoKeys):
                    self.manager.generate_files(**args)
            finally:
                os.unlink(loc_file.name)

    def test_files__zero_byte_keys__raises_no_keys(self):
        """Zero-byte keys.csv (mmap error path) must also raise OasisExceptionNoKeys."""
        with self.tmp_dir() as t_dir:
            keys_path = os.path.join(t_dir, 'keys.csv')
            open(keys_path, 'w').close()  # create 0-byte file
            args, loc_file = self._base_args(keys_path, t_dir)
            try:
                with self.assertRaises(OasisExceptionNoKeys):
                    self.manager.generate_files(**args)
            finally:
                os.unlink(loc_file.name)

    def test_files__other_oasis_exception__propagates_unchanged(self):
        """An OasisException unrelated to empty keys must not be converted to OasisExceptionNoKeys."""
        unrelated_msg = 'Something else went wrong entirely'
        with patch('oasislmf.computation.generate.files.get_dataframe', side_effect=OasisException(unrelated_msg)):
            with self.tmp_dir() as t_dir:
                keys_path = os.path.join(t_dir, 'keys.csv')
                with open(keys_path, 'w') as f:
                    f.write('LocID,PerilID,CoverageTypeID,AreaPerilID,VulnerabilityID\n')
                args, loc_file = self._base_args(keys_path, t_dir)
                try:
                    with self.assertRaises(OasisException) as ctx:
                        self.manager.generate_files(**args)
                    self.assertNotIsInstance(ctx.exception, OasisExceptionNoKeys)
                    self.assertIn(unrelated_msg, str(ctx.exception))
                finally:
                    os.unlink(loc_file.name)


class TestGenDummyModelFiles(ComputationChecker):

    @classmethod
    def setUpClass(cls):
        cls.manager = OasisManager()
        cls.default_args = cls.manager._params_generate_dummy_model_files()

    def setUp(self):
        self.required_args = [
            'num_vulnerabilities',
            'num_intensity_bins',
            'num_damage_bins',
            'num_events',
            'num_areaperils',
            'num_periods',
        ]
        self.min_args = {k: 10 for k in self.required_args}

    def test_gen_model__required_args_misisng__exception_raised(self):
        with self.assertRaises(OasisException) as context:
            self.manager.generate_dummy_model_files()
        expected_err_msg = 'parameter num_vulnerabilities is required'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_gen_model__min_args(self):
        with self.tmp_dir() as t_dir:
            with setcwd(t_dir):
                self.manager.generate_dummy_model_files(**self.min_args)

    def test_gen_model__target_dir_set__files_created(self):
        with self.tmp_dir() as t_dir:
            call_args = {**self.min_args, 'target_dir': t_dir}
            self.manager.generate_dummy_model_files(**call_args)

            expected_files = [
                os.path.join(t_dir, 'input', 'events.bin'),
                os.path.join(t_dir, 'input', 'occurrence.bin'),
                os.path.join(t_dir, 'static', 'damage_bin_dict.bin'),
                os.path.join(t_dir, 'static', 'footprint.bin'),
                os.path.join(t_dir, 'static', 'footprint.idx'),
                os.path.join(t_dir, 'static', 'vulnerability.bin'),
            ]
            for filepath in expected_files:
                self.assertTrue(os.path.isfile(filepath))
                self.assertTrue(os.path.getsize(filepath) > 0)

    def test_gen_model__num_randoms_set__file_created(self):
        with self.tmp_dir() as t_dir:
            call_args = {**self.min_args, 'target_dir': t_dir, 'num_randoms': 10}
            self.manager.generate_dummy_model_files(**call_args)
            expected_file = os.path.join(t_dir, 'static', 'random.bin')
            self.assertTrue(os.path.isfile(expected_file))
            self.assertTrue(os.path.getsize(expected_file) > 0)

    def test_validate__vulnerability_sparseness__exception_raised(self):
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OasisException) as context:
                call_args = {**self.min_args, 'target_dir': t_dir, 'vulnerability_sparseness': 2.0}
                self.manager.generate_dummy_model_files(**call_args)
        expected_err_msg = 'Invalid value for --vulnerability-sparseness'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_validate__intensity_sparsenes__exception_raised(self):
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OasisException) as context:
                call_args = {**self.min_args, 'target_dir': t_dir, 'intensity_sparseness': 2.0}
                self.manager.generate_dummy_model_files(**call_args)
        expected_err_msg = 'Invalid value for --intensity-sparseness'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_validate__areaperils_per_event__exception_raised(self):
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OasisException) as context:
                call_args = {**self.min_args, 'target_dir': t_dir, 'areaperils_per_event': 20}
                self.manager.generate_dummy_model_files(**call_args)
        expected_err_msg = 'Number of areaperils per event exceeds total number of areaperils'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_validate__num_amplifications__exception_raised(self):
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OasisException) as context:
                call_args = {**self.min_args, 'target_dir': t_dir, 'num_amplifications': -1}
                self.manager.generate_dummy_model_files(**call_args)
        expected_err_msg = 'Invalid value for --num-amplifications'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_validate__max_and_min_pla_factors__exception_raised(self):
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OasisException) as context:
                call_args = {**self.min_args, 'target_dir': t_dir, 'min_pla_factor': 2.0, 'max_pla_factor': 1.0}
                self.manager.generate_dummy_model_files(**call_args)
        expected_err_msg = 'Value for --max-pla-factor must be greater than that for --min-pla-factor'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_validate__min_pla_factor__exception_raised(self):
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OasisException) as context:
                call_args = {**self.min_args, 'target_dir': t_dir, 'min_pla_factor': -1.0}
                self.manager.generate_dummy_model_files(**call_args)
        expected_err_msg = 'Invalid value for --min-pla-factor'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_validate__random_seed__exception_raised(self):
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OasisException) as context:
                call_args = {**self.min_args, 'target_dir': t_dir, 'random_seed': -10}
                self.manager.generate_dummy_model_files(**call_args)
        expected_err_msg = 'Invalid random seed'
        self.assertIn(expected_err_msg, str(context.exception))


class TestGenDummyOasisFiles(ComputationChecker):

    @classmethod
    def setUpClass(cls):
        cls.manager = OasisManager()
        cls.default_args = cls.manager._params_generate_dummy_oasis_files()

    def setUp(self):
        self.required_args = [
            'num_vulnerabilities',
            'num_intensity_bins',
            'num_damage_bins',
            'num_events',
            'num_areaperils',
            'num_periods',
            'num_amplifications',
        ]
        self.min_args = {k: 10 for k in self.required_args}
        self.min_args['min_pla_factor'] = 0.2
        self.min_args['max_pla_factor'] = 0.6
        self.min_args['num_locations'] = 10000
        self.min_args['coverages_per_location'] = 4
        self.min_args['num_layers'] = 5

    def test_gen_oasis_files__required_args_misisng__exception_raised(self):
        with self.assertRaises(OasisException) as context:
            self.manager.generate_dummy_oasis_files()
        expected_err_msg = 'parameter num_locations is required'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_gen_oasis_files__min_args(self):
        with self.tmp_dir() as t_dir:
            with setcwd(t_dir):
                self.manager.generate_dummy_oasis_files(**self.min_args)

    def test_gen_oasis_files__target_dir_set__files_created(self):
        with self.tmp_dir() as t_dir:
            call_args = {**self.min_args, 'target_dir': t_dir}
            self.manager.generate_dummy_oasis_files(**call_args)
            expected_files = [
                os.path.join(t_dir, 'input', 'coverages.bin'),
                os.path.join(t_dir, 'input', 'events.bin'),
                os.path.join(t_dir, 'input', 'fm_policytc.bin'),
                os.path.join(t_dir, 'input', 'fm_profile.bin'),
                os.path.join(t_dir, 'input', 'fm_programme.bin'),
                os.path.join(t_dir, 'input', 'fmsummaryxref.bin'),
                os.path.join(t_dir, 'input', 'fm_xref.bin'),
                os.path.join(t_dir, 'input', 'gulsummaryxref.bin'),
                os.path.join(t_dir, 'input', 'items.bin'),
                os.path.join(t_dir, 'input', 'occurrence.bin'),
                os.path.join(t_dir, 'static', 'damage_bin_dict.bin'),
                os.path.join(t_dir, 'static', 'footprint.bin'),
                os.path.join(t_dir, 'static', 'footprint.idx'),
                os.path.join(t_dir, 'static', 'vulnerability.bin'),
            ]
            for filepath in expected_files:
                self.assertTrue(os.path.isfile(filepath))
                self.assertTrue(os.path.getsize(filepath) > 0)

    def test_validate__coverages_per_location__exception_raised(self):
        with self.tmp_dir() as t_dir:
            with self.assertRaises(OasisException) as context:
                call_args = {**self.min_args, 'target_dir': t_dir}
                call_args['coverages_per_location'] = 20
                self.manager.generate_dummy_oasis_files(**call_args)
        expected_err_msg = 'Number of supported coverage types is 1 to 4'
        self.assertIn(expected_err_msg, str(context.exception))
