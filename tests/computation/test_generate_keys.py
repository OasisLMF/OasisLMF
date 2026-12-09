import json

import pathlib
import os

from unittest.mock import patch, Mock

import pandas as pd

from ods_tools.oed.common import OdsException
from oasislmf.utils.exceptions import OasisException
from oasislmf.utils.path import setcwd
from oasislmf.manager import OasisManager
from .data.common import (
    MIN_CYBER_ACC, MIN_LOC, MIN_RUN_SETTINGS, EXPECTED_KEYS, EXPECTED_ERROR
)
from .test_computation import ComputationChecker


TEST_DIR = pathlib.Path(os.path.realpath(__file__)).parent.parent
LOOKUP_CONFIG = TEST_DIR.joinpath('model_preparation').joinpath('meta_data').joinpath('lookup_config.json')
MODEL_SETTINGS = TEST_DIR.joinpath('model_preparation').joinpath('meta_data').joinpath('model_settings.json')


class TestGenKeys(ComputationChecker):

    @classmethod
    def setUpClass(cls):
        cls.manager = OasisManager()
        cls.default_args = cls.manager._params_generate_keys()

    def setUp(self):
        # Tempfiles
        self.tmp_dirs = self.create_tmp_dirs([a for a in self.default_args.keys() if 'dir' in a])
        self.tmp_files = self.create_tmp_files(
            [a for a in self.default_args.keys() if 'csv' in a] +
            [a for a in self.default_args.keys() if 'path' in a] +
            [a for a in self.default_args.keys() if 'json' in a]
        )
        self.min_args = {
            'lookup_config_json': LOOKUP_CONFIG,
            'oed_location_csv': self.tmp_files['oed_location_csv'].name,
            'keys_format': "oasis"
        }
        self.min_args_output_set = {
            **self.min_args,
            'keys_data_path': self.tmp_files['keys_data_path'].name,
            'keys_errors_path': self.tmp_files['keys_errors_path'].name,
        }
        self.write_str(self.tmp_files.get('oed_location_csv'), MIN_LOC)
        self.write_json(self.tmp_files.get('lookup_complex_config_json'), MIN_RUN_SETTINGS)

    def test_keys__check_return(self):
        # WW1 location, WEC not modelled, 2 coverages
        expected_return = (self.min_args_output_set['keys_data_path'], 4, self.min_args_output_set['keys_errors_path'], 2)
        keys_return = self.manager.generate_keys(**self.min_args_output_set)
        keys_csv_data = self.read_file(self.min_args_output_set['keys_data_path'])
        error_csv_data = self.read_file(self.min_args_output_set['keys_errors_path'])

        self.assertEqual(keys_csv_data, EXPECTED_KEYS)
        self.assertEqual(error_csv_data, EXPECTED_ERROR)
        self.assertEqual(keys_return, expected_return)

    def test_keys__lookup_complex_config_json__is_valid(self):
        lookup_complex_config_file = self.tmp_files['lookup_complex_config_json']
        call_args = {
            **self.min_args_output_set,
            'lookup_complex_config_json': lookup_complex_config_file.name}
        self.manager.generate_keys(**call_args)

    def test_keys__lookup_complex_config_json__is_invalid(self):
        lookup_complex_config_file = self.tmp_files['lookup_complex_config_json']
        self.write_json(lookup_complex_config_file, {})
        call_args = {
            **self.min_args_output_set,
            'lookup_complex_config_json': lookup_complex_config_file.name}
        with self.assertRaises(OdsException) as context:
            self.manager.generate_keys(**call_args)
        expected_err_msg = 'JSON Validation error'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_keys__missing_lookup__execption_raised(self):
        with self.assertRaises(OasisException) as context:
            self.manager.generate_keys()

        expected_err_msg = 'No pre-generated keys file provided, and no lookup assets provided'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_keys__no_output_files_given(self):
        with self.tmp_dir() as t_dir:
            with setcwd(t_dir):
                keys_fp, _, error_fp, _ = self.manager.generate_keys(**self.min_args)
                self.assertTrue(keys_fp.startswith(t_dir))
                self.assertTrue(keys_fp.endswith('keys.csv'))
                self.assertTrue(error_fp.startswith(t_dir))
                self.assertTrue(error_fp.endswith('keys-errors.csv'))

    def test_keys_deterministic__no_output_files_given(self):
        with self.tmp_dir() as t_dir:
            with setcwd(t_dir):
                keys_fp, _, = self.manager.generate_keys_deterministic(**self.min_args)
                self.assertTrue(keys_fp.startswith(t_dir))
                self.assertTrue(keys_fp.endswith('keys.csv'))

    def test_keys__account_only_cyber_portfolio(self):
        # issue #2355: cyber exposure has no location file, the lookup must run on the account rows
        self.write_str(self.tmp_files['oed_accounts_csv'], MIN_CYBER_ACC)
        self.write_json(self.tmp_files['lookup_config_json'], {
            "model": {"supplier_id": "OasisLMF", "model_id": "CyberTest", "model_version": "1"},
            "builtin_lookup_type": "new_lookup",
            "step_definition": {
                "peril": {
                    "type": "split_loc_perils_covered",
                    "columns": ["PolPerilsCovered"],
                    "parameters": {"model_perils_covered": ["CSB"]}
                },
                "area_peril": {
                    "type": "interval_to_index",
                    "columns": ["AnnualRevenue"],
                    "parameters": {"value_column_name": "AnnualRevenue", "sorted_array": [0, 1e7, 1e8],
                                   "index_column_name": "area_peril_id"}
                },
                "ids": {
                    "type": "prepare",
                    "parameters": {"vulnerability_id": {"default": 1, "type": "int64"},
                                   "coverage_type": {"default": 10, "type": "int64"}}
                }
            },
            "strategy": ["peril", "area_peril", "ids"]
        })
        keys_data_path = self.tmp_files['keys_data_path'].name
        keys_errors_path = self.tmp_files['keys_errors_path'].name

        keys_return = self.manager.generate_keys(
            lookup_config_json=self.tmp_files['lookup_config_json'].name,
            oed_accounts_csv=self.tmp_files['oed_accounts_csv'].name,
            keys_data_path=keys_data_path,
            keys_errors_path=keys_errors_path,
            keys_format='oasis',
        )

        # one key per account for CSB (area peril from AnnualRevenue), C002's CPD (from CC1) is not modelled
        self.assertEqual(keys_return, (keys_data_path, 2, keys_errors_path, 1))
        keys = pd.read_csv(keys_data_path)
        self.assertEqual(keys.to_dict('list'), {
            'LocID': [1, 2], 'PerilID': ['CSB', 'CSB'], 'CoverageTypeID': [10, 10],
            'AreaPerilID': [1, 2], 'VulnerabilityID': [1, 1]})
        errors = pd.read_csv(keys_errors_path)
        self.assertEqual(errors[['LocID', 'Status', 'Message']].to_dict('list'),
                         {'LocID': [2], 'Status': ['notmodelled'], 'Message': ['CPD not modelled']})

    def test_keys_deterministic__account_only_cyber_portfolio(self):
        # issue #2355: one key per covered peril and cyber coverage type (7 to 15) of each account
        self.write_str(self.tmp_files['oed_accounts_csv'], MIN_CYBER_ACC)
        with self.tmp_dir() as t_dir:
            keys_fp, n_keys = self.manager.generate_keys_deterministic(
                oed_accounts_csv=self.tmp_files['oed_accounts_csv'].name,
                oasis_files_dir=t_dir,
                keys_format='oasis',
            )
            keys = pd.read_csv(keys_fp)

        cyber_coverage_types = list(range(7, 16))
        self.assertEqual(n_keys, 27)  # C001: CSB, C002: CC1 = CSB + CPD; 9 coverage types each
        self.assertEqual(
            keys.groupby('LocID')['PerilID'].apply(lambda perils: sorted(set(perils))).to_dict(),
            {1: ['CSB'], 2: ['CPD', 'CSB']})
        for (_, _), coverage_types in keys.groupby(['LocID', 'PerilID'])['CoverageTypeID']:
            self.assertEqual(sorted(coverage_types), cyber_coverage_types)

    @patch('oasislmf.computation.generate.keys.KeyServerFactory.create')
    @patch('oasislmf.computation.generate.keys.get_exposure_data')
    def test_args__passed_correctly(self, mock_get_exposure, mock_keys_factory):
        key_server_mock = Mock()
        key_server_mock.generate_key_files.return_value = (
            self.min_args_output_set['keys_data_path'], 4,
            self.min_args_output_set['keys_errors_path'], 2)

        mock_keys_factory.return_value = ('model_info', key_server_mock)
        exposure_data = Mock()
        mock_get_exposure.return_value = exposure_data

        call_args = self.combine_args([
            {k: v.name for k, v in self.tmp_dirs.items()},
            {k: v.name for k, v in self.tmp_files.items()},
            self.default_args])

        with open(MODEL_SETTINGS) as min_model_setting_file, open(call_args['model_settings_json'], 'w') as model_setting_file:
            model_setting_file.write(min_model_setting_file.read())

        self.manager.generate_keys(**call_args)

        mock_keys_factory.assert_called_once_with(
            lookup_config_fp=call_args['lookup_config_json'],
            model_keys_data_path=call_args['lookup_data_dir'],
            model_version_file_path=call_args['model_version_csv'],
            lookup_module_path=call_args['lookup_module_path'],
            complex_lookup_config_fp=call_args['lookup_complex_config_json'],
            user_data_dir=call_args['user_data_dir'],
            output_directory=os.path.dirname(call_args['keys_data_path'])
        )

        key_server_mock.generate_key_files.assert_called_once_with(
            location_df=exposure_data.get_subject_at_risk_source().dataframe,
            successes_fp=call_args['keys_data_path'],
            errors_fp=call_args['keys_errors_path'],
            output_format=call_args['keys_format'],
            keys_success_msg=True,
            multiproc_enabled=call_args['lookup_multiprocessing'],
            multiproc_num_cores=call_args['lookup_num_processes'],
            multiproc_num_partitions=call_args['lookup_num_chunks'],
        )

    @patch('oasislmf.computation.generate.keys.KeyServerFactory.create')
    @patch('oasislmf.computation.generate.keys.get_exposure_data')
    def test_args__passed_correctly_withversion(self, mock_get_exposure, mock_keys_factory):
        key_server_mock = Mock()
        key_server_mock.generate_key_files.return_value = (
            self.min_args_output_set['keys_data_path'], 4,
            self.min_args_output_set['keys_errors_path'], 2)

        mock_keys_factory.return_value = ('model_info', key_server_mock)
        exposure_data = Mock()
        mock_get_exposure.return_value = exposure_data

        call_args = self.combine_args([
            {k: v.name for k, v in self.tmp_dirs.items()},
            {k: v.name for k, v in self.tmp_files.items()},
            self.default_args
        ])

        mock_keys_factory.return_value = ('model_info', key_server_mock)
        exposure_data = Mock()
        exposure_data.to_version = Mock(return_value="converted")
        mock_get_exposure.return_value = exposure_data

        with open(MODEL_SETTINGS) as min_model_setting_file, open(call_args['model_settings_json'], 'w') as model_setting_file:
            model_setting = json.load(min_model_setting_file)
            model_setting['data_settings'] = {'supported_oed_versions': ["1.0", "2.0"]}
            json.dump(model_setting, model_setting_file)

        self.manager.generate_keys(**call_args)

        mock_keys_factory.assert_called_once_with(
            lookup_config_fp=call_args['lookup_config_json'],
            model_keys_data_path=call_args['lookup_data_dir'],
            model_version_file_path=call_args['model_version_csv'],
            lookup_module_path=call_args['lookup_module_path'],
            complex_lookup_config_fp=call_args['lookup_complex_config_json'],
            user_data_dir=call_args['user_data_dir'],
            output_directory=os.path.dirname(call_args['keys_data_path'])
        )

        key_server_mock.generate_key_files.assert_called_once_with(
            location_df=exposure_data.get_subject_at_risk_source().dataframe,
            successes_fp=call_args['keys_data_path'],
            errors_fp=call_args['keys_errors_path'],
            output_format=call_args['keys_format'],
            keys_success_msg=True,
            multiproc_enabled=call_args['lookup_multiprocessing'],
            multiproc_num_cores=call_args['lookup_num_processes'],
            multiproc_num_partitions=call_args['lookup_num_chunks'],
        )

        # Assert that supported_oed_versions and disable_oed_version_update are forwarded correctly
        config = mock_get_exposure.call_args[0][0].get_exposure_data_config()
        assert config['supported_oed_versions'] == ["1.0", "2.0"]
        assert config['disable_oed_version_update'] is False

    @patch('oasislmf.computation.generate.keys.KeyServerFactory.create')
    @patch('oasislmf.computation.generate.keys.get_exposure_data')
    def test_args__passed_correctly_withversion_disabled(self, mock_get_exposure, mock_keys_factory):
        key_server_mock = Mock()
        key_server_mock.generate_key_files.return_value = (
            self.min_args_output_set['keys_data_path'], 4,
            self.min_args_output_set['keys_errors_path'], 2)

        mock_keys_factory.return_value = ('model_info', key_server_mock)
        exposure_data = Mock()
        mock_get_exposure.return_value = exposure_data

        self.default_args['disable_oed_version_update'] = True
        call_args = self.combine_args([
            {k: v.name for k, v in self.tmp_dirs.items()},
            {k: v.name for k, v in self.tmp_files.items()},
            self.default_args
        ])

        mock_keys_factory.return_value = ('model_info', key_server_mock)
        exposure_data = Mock()
        exposure_data.to_version = Mock(return_value="converted")
        mock_get_exposure.return_value = exposure_data

        with open(MODEL_SETTINGS) as min_model_setting_file, open(call_args['model_settings_json'], 'w') as model_setting_file:
            model_setting = json.load(min_model_setting_file)
            model_setting['data_settings'] = {'supported_oed_versions': []}
            json.dump(model_setting, model_setting_file)

        self.manager.generate_keys(**call_args)

        mock_keys_factory.assert_called_once_with(
            lookup_config_fp=call_args['lookup_config_json'],
            model_keys_data_path=call_args['lookup_data_dir'],
            model_version_file_path=call_args['model_version_csv'],
            lookup_module_path=call_args['lookup_module_path'],
            complex_lookup_config_fp=call_args['lookup_complex_config_json'],
            user_data_dir=call_args['user_data_dir'],
            output_directory=os.path.dirname(call_args['keys_data_path'])
        )

        key_server_mock.generate_key_files.assert_called_once_with(
            location_df=exposure_data.get_subject_at_risk_source().dataframe,
            successes_fp=call_args['keys_data_path'],
            errors_fp=call_args['keys_errors_path'],
            output_format=call_args['keys_format'],
            keys_success_msg=True,
            multiproc_enabled=call_args['lookup_multiprocessing'],
            multiproc_num_cores=call_args['lookup_num_processes'],
            multiproc_num_partitions=call_args['lookup_num_chunks'],
        )

        # Assert that disable_oed_version_update is forwarded correctly
        config = mock_get_exposure.call_args[0][0].get_exposure_data_config()
        assert config['supported_oed_versions'] == []
        assert config['disable_oed_version_update'] is True

    @patch('oasislmf.computation.generate.keys.KeyServerFactory.create')
    @patch('oasislmf.computation.generate.keys.get_exposure_data')
    def test_args__passed_correctly_withversion_nosettings(self, mock_get_exposure, mock_keys_factory):
        key_server_mock = Mock()
        key_server_mock.generate_key_files.return_value = (
            self.min_args_output_set['keys_data_path'], 4,
            self.min_args_output_set['keys_errors_path'], 2)

        mock_keys_factory.return_value = ('model_info', key_server_mock)
        exposure_data = Mock()
        mock_get_exposure.return_value = exposure_data

        call_args = self.combine_args([
            {k: v.name for k, v in self.tmp_dirs.items()},
            {k: v.name for k, v in self.tmp_files.items()},
            self.default_args
        ])

        mock_keys_factory.return_value = ('model_info', key_server_mock)
        exposure_data = Mock()
        exposure_data.to_version = Mock(return_value="converted")
        mock_get_exposure.return_value = exposure_data

        with open(MODEL_SETTINGS) as min_model_setting_file, open(call_args['model_settings_json'], 'w') as model_setting_file:
            model_setting = json.load(min_model_setting_file)
            model_setting['data_settings'] = {'supported_oed_versions': []}
            json.dump(model_setting, model_setting_file)

        self.manager.generate_keys(**call_args)

        mock_keys_factory.assert_called_once_with(
            lookup_config_fp=call_args['lookup_config_json'],
            model_keys_data_path=call_args['lookup_data_dir'],
            model_version_file_path=call_args['model_version_csv'],
            lookup_module_path=call_args['lookup_module_path'],
            complex_lookup_config_fp=call_args['lookup_complex_config_json'],
            user_data_dir=call_args['user_data_dir'],
            output_directory=os.path.dirname(call_args['keys_data_path'])
        )

        key_server_mock.generate_key_files.assert_called_once_with(
            location_df=exposure_data.get_subject_at_risk_source().dataframe,
            successes_fp=call_args['keys_data_path'],
            errors_fp=call_args['keys_errors_path'],
            output_format=call_args['keys_format'],
            keys_success_msg=True,
            multiproc_enabled=call_args['lookup_multiprocessing'],
            multiproc_num_cores=call_args['lookup_num_processes'],
            multiproc_num_partitions=call_args['lookup_num_chunks'],
        )

        # Assert that empty supported_oed_versions is forwarded correctly
        config = mock_get_exposure.call_args[0][0].get_exposure_data_config()
        assert config['supported_oed_versions'] == []
