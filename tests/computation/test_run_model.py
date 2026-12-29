import unittest
from unittest import mock
from unittest.mock import MagicMock, patch

import os

import oasislmf
from oasislmf.manager import OasisManager
from oasislmf.utils.inputs import str2bool
from oasislmf.utils.exceptions import OasisException

from .data.common import *
from .test_computation import ComputationChecker


class TestRunModel(ComputationChecker):

    @classmethod
    def setUpClass(cls):
        cls.manager = OasisManager()

        # Args
        cls.default_args = cls.manager._params_run_model()
        cls.pre_hook_args = cls.manager._params_exposure_pre_analysis()
        cls.gen_files_args = cls.manager._params_generate_files()
        cls.post_file_gen_args = cls.manager._params_post_file_gen()
        cls.pre_loss_args = cls.manager._params_pre_loss()
        cls.gen_loss_args = cls.manager._params_generate_losses()
        cls.post_hook_args = cls.manager._params_post_analysis()
        cls.check_model_args = cls.manager._params_check_model()

    def setUp(self):
        # Tempfiles
        self.tmp_dirs = self.create_tmp_dirs([a for a in self.default_args.keys() if 'dir' in a])
        self.tmp_files = self.create_tmp_files(
            [a for a in self.default_args.keys() if 'csv' in a] +
            [a for a in self.default_args.keys() if 'json' in a] +
            [a for a in self.default_args.keys() if 'path' in a]
        )

        self.min_args = {
            'oed_location_csv': self.tmp_files['oed_location_csv'].name,
            'analysis_settings_json': self.tmp_files['analysis_settings_json'].name,
            'keys_data_path': self.tmp_files['keys_data_path'].name,
            'model_data_dir': self.tmp_dirs['model_data_dir'].name
        }
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.write_json(self.tmp_files.get('model_settings_json'), MIN_MODEL_SETTINGS)
        self.write_str(self.tmp_files.get('oed_location_csv'), MIN_LOC)
        self.write_str(self.tmp_files.get('oed_accounts_csv'), MIN_ACC)
        self.write_str(self.tmp_files.get('keys_data_path'), MIN_KEYS)

    def test_args__default_combine(self):
        expt_combined_args = self.combine_args([
            {'model_check': False},
            self.pre_hook_args,
            self.gen_files_args,
            self.post_file_gen_args,
            self.pre_loss_args,
            self.gen_loss_args,
            self.post_hook_args,
            self.check_model_args,
        ])
        self.assertEqual(expt_combined_args, self.default_args)

    def test_model_run__without_pre_analysis(self):
        files_mock = MagicMock()
        losses_mock = MagicMock()
        run_dir = self.tmp_dirs.get('model_run_dir').name
        losses_mock._get_output_dir.return_value = run_dir

        call_args = self.min_args
        with patch.object(oasislmf.computation.run.model, 'GenerateFiles', files_mock), \
                patch.object(oasislmf.computation.run.model, 'GenerateLosses', losses_mock):
            self.manager.run_model(**call_args)

        files_called_kwargs = self.called_args(files_mock)
        losses_called_kwargs = self.called_args(losses_mock)
        expected_called_kwargs = self.combine_args([call_args,
                                                    {
                                                        'model_run_dir': run_dir,
                                                        'oasis_files_dir': os.path.join(run_dir, 'input')
                                                    }
                                                    ])

        files_mock.assert_called_once()
        losses_mock.assert_called_once()
        for key, expected_value in expected_called_kwargs.items():
            self.assertEqual(files_called_kwargs[key], expected_value)
        for key, expected_value in expected_called_kwargs.items():
            self.assertEqual(losses_called_kwargs[key], expected_value)

    def test_model_run__str2bool_called(self):
        files_mock = MagicMock()
        losses_mock = MagicMock()
        str2bool_mock = mock.create_autospec(str2bool)
        run_dir = self.tmp_dirs.get('model_run_dir').name
        losses_mock._get_output_dir.return_value = run_dir

        call_args = self.combine_args([self.min_args, {
            'gulmc': "False",
        }])

        with patch.object(oasislmf.computation.run.model, 'GenerateFiles', files_mock), \
                patch.object(oasislmf.computation.run.model, 'GenerateLosses', losses_mock), \
        patch.object(oasislmf.computation.base, 'str2bool', str2bool_mock):
            self.manager.run_model(**call_args)
        # Use assert_any_call rather than assert_called_with (last call only): the exact
        # last param processed via str2bool depends on step_params ordering across all
        # chained computation steps, which isn't and shouldn't be part of this test's contract.
        str2bool_mock.assert_any_call('False')

    def test_model_run__str2bool_invalid_call__exception_raised(self):
        files_mock = MagicMock()
        losses_mock = MagicMock()
        run_dir = self.tmp_dirs.get('model_run_dir').name
        losses_mock._get_output_dir.return_value = run_dir

        call_args = self.combine_args([self.min_args, {
            'gulmc': "invalid-string",
        }])

        with self.assertRaises(OasisException) as context:
            with patch.object(oasislmf.computation.run.model, 'GenerateFiles', files_mock), \
                    patch.object(oasislmf.computation.run.model, 'GenerateLosses', losses_mock):
                self.manager.run_model(**call_args)

        expected_err_msg = "The parameter 'gulmc' has an invalid value 'invalid-string' for boolean."
        self.assertIn(expected_err_msg, str(context.exception))

    def _run_model_exposure(self, **kwargs):
        """Run `model run` on a two-location, two-portfolio file and return the exposure GenerateFiles receives."""
        header, row = MIN_LOC.strip().splitlines()
        loc_2 = row.replace('10002082046', '10002082047', 1).replace('1,A11111', '2,A11111', 1)
        self.write_str(self.tmp_files.get('oed_location_csv'), '\n'.join([header, row, loc_2]) + '\n')

        files_mock = MagicMock()
        losses_mock = MagicMock()
        losses_mock._get_output_dir.return_value = self.tmp_dirs.get('model_run_dir').name
        with patch.object(oasislmf.computation.run.model, 'GenerateFiles', files_mock), \
                patch.object(oasislmf.computation.run.model, 'GenerateLosses', losses_mock):
            self.manager.run_model(**self.min_args, **kwargs)
        return files_mock.call_args.kwargs['exposure_data']

    def test_model_run__no_filter_keeps_every_location(self):
        exposure_data = self._run_model_exposure()
        self.assertEqual(exposure_data.location.dataframe['LocNumber'].astype(str).tolist(), ['10002082046', '10002082047'])

    def test_model_run__location_filter_is_applied(self):
        exposure_data = self._run_model_exposure(location=['10002082047'])
        self.assertEqual(exposure_data.location.dataframe['LocNumber'].astype(str).tolist(), ['10002082047'])

    def test_model_run__portfolio_filter_is_applied(self):
        exposure_data = self._run_model_exposure(portfolio=['2'])
        self.assertEqual(exposure_data.location.dataframe['LocNumber'].astype(str).tolist(), ['10002082047'])

    def test_model_run__filters_keep_account_level_ri_scope(self):
        """A blank LocNumber in the scope covers the whole account, so no filter may drop the row."""
        self.write_str(self.tmp_files.get('oed_info_csv'), MIN_INF)
        self.write_str(self.tmp_files.get('oed_scope_csv'), MIN_SCP.replace('10002082047', ''))
        ri_files = {name: self.tmp_files[name].name for name in ('oed_accounts_csv', 'oed_info_csv', 'oed_scope_csv')}
        for filters in ({'location': ['10002082047']}, {'portfolio': ['1']}, {'account': ['A11111']}):
            with self.subTest(filters):
                exposure_data = self._run_model_exposure(**ri_files, **filters)
                self.assertEqual(exposure_data.ri_scope.dataframe['AccNumber'].tolist(), ['A11111'])

    def test_model_run__filtered_run_checks_ri_scope(self):
        self.write_str(self.tmp_files.get('oed_info_csv'), MIN_INF)
        self.write_str(self.tmp_files.get('oed_scope_csv'), MIN_SCP.replace('1,1,A11111', '1,,A11111'))
        ri_files = {name: self.tmp_files[name].name for name in ('oed_accounts_csv', 'oed_info_csv', 'oed_scope_csv')}
        with self.assertRaisesRegex(OasisException, 'ri_scope'):
            self._run_model_exposure(**ri_files, location=['10002082047'])

    def test_model_run__with_pre_analysis(self):
        pre_mock = MagicMock()
        files_mock = MagicMock()
        losses_mock = MagicMock()

        run_dir = self.tmp_dirs.get('model_run_dir').name
        model_settings = self.tmp_files.get('model_settings_json').name
        account = self.tmp_files.get('oed_accounts_csv').name

        self.write_json(self.tmp_files.get('exposure_pre_analysis_setting_json'), {
            "override_loc_num": 'test_loc_1',
            "override_acc_num": 'test_acc_1',
        })

        call_args = self.combine_args([self.min_args, {
            "model_run_dir": run_dir,
            "model_settings_json": model_settings,
            "oed_accounts_csv": account,
            "exposure_pre_analysis_module": FAKE_PRE_ANALYSIS_MODULE,
            "exposure_pre_analysis_setting_json": self.tmp_files.get('exposure_pre_analysis_setting_json').name
        }])

        with patch.object(oasislmf.computation.run.model, 'GenerateFiles', files_mock), \
                patch.object(oasislmf.computation.run.model, 'GenerateLosses', losses_mock):
            self.manager.run_model(**call_args)

        exposure_data = files_mock.call_args.kwargs['exposure_data']
        self.assertEqual(exposure_data.location.dataframe['LocNumber'][0], 'test_loc_1')
        self.assertEqual(exposure_data.account.dataframe['AccNumber'][0], 'test_acc_1')

        files_called_kwargs = self.called_args(files_mock)
        losses_called_kwargs = self.called_args(losses_mock)
        expected_called_kwargs = self.combine_args([call_args,
                                                    {
                                                        'model_run_dir': run_dir,
                                                        'oasis_files_dir': os.path.join(run_dir, 'input')
                                                    }
                                                    ])

        files_mock.assert_called_once()
        losses_mock.assert_called_once()
        for key, expected_value in expected_called_kwargs.items():
            self.assertEqual(files_called_kwargs[key], expected_value)
        for key, expected_value in expected_called_kwargs.items():
            self.assertEqual(losses_called_kwargs[key], expected_value)
