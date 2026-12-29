
import functools
import io
import pathlib
import os
import logging
import shutil
import types
import warnings
import numpy as np

from unittest.mock import patch, Mock

import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from oasislmf.utils.exceptions import OasisException
from oasislmf.computation.generate.losses import GenerateLosses, GenerateLossesBase, runner_takes_orchestrator
from oasislmf.execution import runner as builtin_runner
from oasislmf.execution.bash import genbash
from oasislmf.manager import OasisManager
from oasislmf.pytools.common.input_files import read_coverage_buildings
from oasislmf.utils.log import LoggingContext
from .data.common import (
    EXPECTED_SUMMARY_INFO_CSV, MIN_RUN_SETTINGS, MIN_LOC, MIN_ACC, MIN_INF, MIN_SCP, MIN_KEYS, MIN_KEYS_ERR, IL_RUN_SETTINGS, RI_RUN_SETTINGS,
    RI_ALL_OUTPUT_SETTINGS, ALL_EXPECTED_SCRIPT, FAKE_MODEL_RUNNER, FAKE_MODEL_RUNNER__OLD, INVALID_RUN_SETTINGS, RI_AAL_SETTINGS,
    PARQUET_GUL_SETTINGS, MIN_MODEL_SETTINGS, MULTI_LAYER_INF, MULTI_LAYER_SCP, merge_dirs
)
from .test_computation import ComputationChecker

TEST_DIR = pathlib.Path(os.path.realpath(__file__)).parent.parent
LOOKUP_CONFIG = TEST_DIR.joinpath('model_preparation').joinpath('meta_data').joinpath('lookup_config.json')
ANALYSIS_SETTINGS = TEST_DIR.joinpath('model_preparation').joinpath('meta_data').joinpath('analysis_settings.json')


class TestGenLosses(ComputationChecker):

    @classmethod
    def setUpClass(cls):
        cls.manager = OasisManager()
        cls.default_args = cls.manager._params_generate_losses()
        cls.files_args = cls.manager._params_generate_files()

    def setUp(self):
        # Create Tempfiles (losses)
        self.tmp_dirs = self.create_tmp_dirs([a for a in self.default_args.keys() if 'dir' in a])
        self.tmp_files = self.create_tmp_files(
            [a for a in self.default_args.keys() if 'csv' in a] +
            [a for a in self.default_args.keys() if 'path' in a] +
            [a for a in self.default_args.keys() if 'json' in a]
        )
        # Create Tempfiles (files)
        self.tmp_oasis_files = self.create_tmp_files(
            [a for a in self.files_args.keys() if 'csv' in a] +
            [a for a in self.files_args.keys() if 'path' in a] +
            [a for a in self.files_args.keys() if 'json' in a]
        )
        # tmp dirs for holding oasis files
        self.tmp_oasis_files_dirs = self.create_tmp_dirs([
            'oasis_files_dir__gul',
            'oasis_files_dir__il',
            'oasis_files_dir__ri',
        ])
        # Write minimum data to gen files
        self.write_json(self.tmp_oasis_files.get('lookup_complex_config_json'), MIN_RUN_SETTINGS)
        self.write_str(self.tmp_oasis_files.get('oed_location_csv'), MIN_LOC)
        self.write_str(self.tmp_oasis_files.get('oed_accounts_csv'), MIN_ACC)
        self.write_str(self.tmp_oasis_files.get('oed_info_csv'), MIN_INF)
        self.write_str(self.tmp_oasis_files.get('oed_scope_csv'), MIN_SCP)
        self.write_str(self.tmp_oasis_files.get('keys_data_path'), MIN_KEYS)
        self.write_str(self.tmp_oasis_files.get('keys_errors_path'), MIN_KEYS_ERR)

        # Args for generating sample data
        self.args_gen_files_gul = {
            'lookup_config_json': LOOKUP_CONFIG,
            'oed_location_csv': self.tmp_oasis_files['oed_location_csv'].name,
            'oasis_files_dir': self.tmp_oasis_files_dirs.get('oasis_files_dir__gul').name
        }
        self.args_gen_files_il = {
            **self.args_gen_files_gul,
            'oed_accounts_csv': self.tmp_oasis_files['oed_accounts_csv'].name,
            'oasis_files_dir': self.tmp_oasis_files_dirs.get('oasis_files_dir__il').name
        }
        self.args_gen_files_ri = {
            **self.args_gen_files_il,
            'oed_info_csv': self.tmp_oasis_files['oed_info_csv'].name,
            'oed_scope_csv': self.tmp_oasis_files['oed_scope_csv'].name,
            'oasis_files_dir': self.tmp_oasis_files_dirs.get('oasis_files_dir__ri').name
        }

        # args for generating model data
        self.required_args_model_data = [
            'num_vulnerabilities',
            'num_intensity_bins',
            'num_damage_bins',
            'num_events',
            'num_areaperils',
            'num_periods',
            'num_amplifications'
        ]
        self.args_model_data = {k: 10 for k in self.required_args_model_data}

        # populate model data dir
        self.model_data_dir = self.tmp_dirs.get('model_data_dir').name
        self.manager.generate_dummy_model_files(**{
            **self.args_model_data,
            'target_dir': self.model_data_dir
        })
        for src_file in pathlib.Path(self.model_data_dir).glob('*/*.*'):
            shutil.copy(src_file, self.model_data_dir)
        shutil.rmtree(pathlib.Path(self.model_data_dir).joinpath('static'))
        shutil.rmtree(pathlib.Path(self.model_data_dir).joinpath('input'))

        self.min_args = {
            'analysis_settings_json': self.tmp_files.get('analysis_settings_json').name,
            'oasis_files_dir': self.args_gen_files_gul['oasis_files_dir'],
            'model_data_dir': self.model_data_dir,
            'model_run_dir': self.tmp_dirs.get('model_run_dir').name,
        }

    def test_losses__no_input__exception_raised(self):
        with (self.assertRaises(OasisException) as context,
              patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10000"})):
            # Patch for port ensures when tests run side by side port not in use by other test
            self.manager.generate_losses()
        expected_err_msg = 'parameter oasis_files_dir is required'
        self.assertIn(expected_err_msg, str(context.exception))

    def test_losses__run_gul(self):
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10001"}):
            self.manager.generate_losses(**self.min_args)

    def test_losses__run_gul_with_pla(self):
        PLA_SETTINGS = MIN_RUN_SETTINGS.copy()
        PLA_SETTINGS['pla'] = True
        PLA_SETTINGS['pla_secondary_factor'] = 0.5

        self.write_json(self.tmp_files.get('analysis_settings_json'), PLA_SETTINGS)
        try:
            self.manager.generate_files(**self.args_gen_files_gul)
            with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10002"}):
                self.manager.generate_losses(**self.min_args)
        except Exception:
            print(os.path.join(self.tmp_dirs['model_run_dir'].name, 'log', 'stderror.err'))
            print(open(os.path.join(self.tmp_dirs['model_run_dir'].name, 'log', 'stderror.err')).read())
            raise

    def test_losses__run_gul_with_oed(self):
        OED_SETTINGS = MIN_RUN_SETTINGS.copy()
        gul_summary = {
            **OED_SETTINGS['gul_summaries'][0],
            'oed_fields': ['LocNumber', 'AccNumber', 'PolNumber']
        }
        OED_SETTINGS['gul_summaries'] = [gul_summary]

        gen_args = {
            **self.args_gen_files_gul,
            'oed_accounts_csv': self.tmp_oasis_files['oed_accounts_csv'].name  # accounts file for PolNumber
        }
        self.write_json(self.tmp_files.get('analysis_settings_json'), OED_SETTINGS)
        self.manager.generate_files(**gen_args)
        with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10003"}):
            self.manager.generate_losses(**self.min_args)

    def test_losses__summary_info(self):
        OED_SETTINGS = MIN_RUN_SETTINGS.copy()
        gul_summary = {
            **OED_SETTINGS['gul_summaries'][0],
            'oed_fields': ['LocNumber', 'AccNumber', 'PolNumber', 'AccCurrency']
        }
        OED_SETTINGS['gul_summaries'] = [gul_summary]
        gen_args = {
            **self.args_gen_files_gul,
            'oed_accounts_csv': self.tmp_oasis_files['oed_accounts_csv'].name  # accounts file for PolNumber, AccCurrency
        }
        self.write_json(self.tmp_files.get('analysis_settings_json'), OED_SETTINGS)
        self.manager.generate_files(**gen_args)
        with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10003"}):
            self.manager.generate_losses(**self.min_args)

        # Verify correctness of summary-info files
        summary_info_fpath = os.path.join(self.tmp_dirs.get('model_run_dir').name, 'output', 'gul_S1_summary-info.csv')
        summary_info_csv = self.read_file(summary_info_fpath)

        assert summary_info_csv == EXPECTED_SUMMARY_INFO_CSV

    def _write_location_of_buildings(self, n_buildings, is_aggregate):
        loc_df = pd.read_csv(io.StringIO(MIN_LOC))
        loc_df['NumberOfBuildings'] = n_buildings
        loc_df['IsAggregate'] = is_aggregate
        self.write_str(self.tmp_oasis_files.get('oed_location_csv'), loc_df.to_csv(index=False))
        return float(loc_df['BuildingTIV'].sum())

    @patch('oasislmf.execution.runner.run')
    def test_losses__summary_info__tiv_does_not_depend_on_disaggregation(self, mock_run_func):
        """The summary-info files report the location's TIV however its buildings are represented.

        Under 'samples' one item stands for all the buildings at one building's TIV, so the count
        has to be carried to wherever the TIV is summed. Both summary paths are covered: a set
        with no fields ('All-Risks') and a set grouped by an OED field.
        """
        location_tiv = self._write_location_of_buildings(n_buildings=3, is_aggregate=1)
        settings = {**MIN_RUN_SETTINGS, 'gul_summaries': [
            {**MIN_RUN_SETTINGS['gul_summaries'][0], 'id': 1},
            {**MIN_RUN_SETTINGS['gul_summaries'][0], 'id': 2, 'oed_fields': ['LocNumber']}]}
        self.write_json(self.tmp_files.get('analysis_settings_json'), settings)

        for disaggregation in ('none', 'items', 'samples'):
            with self.subTest(disaggregation=disaggregation), \
                    self.tmp_dir() as files_dir, self.tmp_dir() as model_run_dir:
                self.manager.generate_files(**{**self.args_gen_files_gul, 'oasis_files_dir': files_dir,
                                               'disaggregation': disaggregation})
                self.manager.generate_losses(**{**self.min_args, 'oasis_files_dir': files_dir,
                                                'model_run_dir': model_run_dir})
                for summary_set in (1, 2):
                    info = pd.read_csv(os.path.join(model_run_dir, 'output', f'gul_S{summary_set}_summary-info.csv'))
                    self.assertAlmostEqual(info['tiv'].sum(), location_tiv, places=2, msg=f'summary set {summary_set}')

    # the engines that cannot read packed inputs, and what refusing them says
    PACKING_REFUSALS = [
        ({'gul_random_generator': 0}, 'random generator 0'),
        ({'gul_random_generator': 1}, 'random generator 1'),
        ({'model_custom_gulcalc': 'gulmc'}, 'custom_gulcalc_supports_packing'),
    ]

    @patch('oasislmf.execution.runner.run')
    def test_losses__packed_inputs__refused_by_an_engine_that_cannot_read_them(self, mock_run_func):
        """'samples' inputs need random generator 2 and a ground-up engine that knows packed streams.

        Generation cannot always tell: the custom gulcalc may only be known at the loss step, and
        the random generator is a loss-step parameter. Either failure would otherwise be silent
        or mid-run -- a gulcalc reading the per-building TIV understates every loss by the count.

        Summed buildings (IsAggregate=0) are packed inputs too: the TIV is divided all the same.
        """
        allowed = [{}, {'model_custom_gulcalc': 'gulmc', 'custom_gulcalc_supports_packing': True}]
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)

        for is_aggregate in (0, 1):
            self._write_location_of_buildings(n_buildings=3, is_aggregate=is_aggregate)
            with self.tmp_dir() as files_dir:
                self.manager.generate_files(**{**self.args_gen_files_gul, 'oasis_files_dir': files_dir,
                                               'disaggregation': 'samples'})
                for params, message in self.PACKING_REFUSALS:
                    with self.subTest(IsAggregate=is_aggregate, **params), self.tmp_dir() as model_run_dir:
                        with self.assertRaises(OasisException) as caught:
                            self.manager.generate_losses(**{**self.min_args, 'oasis_files_dir': files_dir,
                                                            'model_run_dir': model_run_dir, **params})
                        self.assertIn(message, str(caught.exception))
                for params in allowed:
                    with self.subTest(IsAggregate=is_aggregate, **params), self.tmp_dir() as model_run_dir:
                        mock_run_func.reset_mock()
                        self.manager.generate_losses(**{**self.min_args, 'oasis_files_dir': files_dir,
                                                        'model_run_dir': model_run_dir, **params})
                        mock_run_func.assert_called_once()

    @patch('oasislmf.execution.runner.run')
    def test_losses__unpacked_inputs__run_by_every_engine(self, mock_run_func):
        """Only packed inputs are refused: a location of many buildings disaggregated into items,
        or a location of one building, runs on any random generator and any gulcalc."""
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)

        for n_buildings, disaggregation in ((3, 'items'), (1, 'samples')):
            self._write_location_of_buildings(n_buildings=n_buildings, is_aggregate=1)
            with self.tmp_dir() as files_dir:
                self.manager.generate_files(**{**self.args_gen_files_gul, 'oasis_files_dir': files_dir,
                                               'disaggregation': disaggregation})
                for params, _ in self.PACKING_REFUSALS:
                    with self.subTest(NumberOfBuildings=n_buildings, disaggregation=disaggregation, **params), \
                            self.tmp_dir() as model_run_dir:
                        mock_run_func.reset_mock()
                        self.manager.generate_losses(**{**self.min_args, 'oasis_files_dir': files_dir,
                                                        'model_run_dir': model_run_dir, **params})
                        mock_run_func.assert_called_once()

    def _runner_choosing_its_own_gulcalc(self, package_dir):
        """A supplier_model_runner.py that passes its own gulcalc, as the complex models in OasisModels do."""
        os.makedirs(package_dir)
        with open(os.path.join(package_dir, 'supplier_model_runner.py'), 'w') as f:
            f.write("from oasislmf.execution.runner import run as oasislmf_run\n\n\n"
                    "def run(analysis_settings, custom_gulcalc_cmd=None, **kwargs):\n"
                    "    oasislmf_run(analysis_settings, custom_gulcalc_cmd='gulmc', **kwargs)\n")
        return package_dir

    def test_files__a_model_with_its_own_runner__is_generated_unpacked(self):
        """A supplier_model_runner.py can pick a gulcalc no setting names, so generation cannot
        tell whether it reads packed streams and generates its buildings as items, unless the model
        declares that its gulcalc does."""
        self._write_location_of_buildings(n_buildings=3, is_aggregate=1)
        with self.tmp_dir() as tmp:
            package_dir = self._runner_choosing_its_own_gulcalc(os.path.join(tmp, 'runner_with_own_gulcalc'))
            for params, packed in [({}, True), ({'model_package_dir': package_dir}, False),
                                   ({'model_package_dir': package_dir, 'custom_gulcalc_supports_packing': True}, True)]:
                with self.subTest(**params), self.tmp_dir() as files_dir:
                    self.manager.generate_files(**{**self.args_gen_files_gul, 'oasis_files_dir': files_dir,
                                                   'disaggregation': 'samples', **params})
                    n_building = read_coverage_buildings(files_dir)['n_building']
                    self.assertEqual(n_building.shape[0] > 0 and abs(n_building).max() > 1, packed)

    def test_losses__packed_inputs__refused_by_a_gulcalc_its_runner_chose(self):
        """Packed inputs generated without the model's runner are refused once the runner has
        chosen its gulcalc, which no check made before the loss step can see."""
        self._write_location_of_buildings(n_buildings=3, is_aggregate=1)
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        with self.tmp_dir() as tmp, self.tmp_dir() as files_dir, \
                patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10008"}):
            package_dir = self._runner_choosing_its_own_gulcalc(os.path.join(tmp, 'runner_with_own_gulcalc'))
            self.manager.generate_files(**{**self.args_gen_files_gul, 'oasis_files_dir': files_dir,
                                           'disaggregation': 'samples'})
            losses_args = {**self.min_args, 'oasis_files_dir': files_dir, 'model_package_dir': package_dir}
            with self.tmp_dir() as model_run_dir, self.assertRaisesRegex(OasisException, "custom gulcalc 'gulmc'"):
                self.manager.generate_losses(**{**losses_args, 'model_run_dir': model_run_dir})

            class ScriptWritten(Exception):
                pass

            with self.tmp_dir() as model_run_dir, self.assertRaises(ScriptWritten), \
                    patch('oasislmf.execution.runner.genbash', side_effect=ScriptWritten):
                self.manager.generate_losses(**{**losses_args, 'model_run_dir': model_run_dir,
                                                'custom_gulcalc_supports_packing': True})

    def test_losses__run_il(self):
        self.manager.generate_files(**self.args_gen_files_il)
        run_settings = self.tmp_files.get('analysis_settings_json')
        self.write_json(run_settings, IL_RUN_SETTINGS)
        call_args = {
            **self.min_args,
            'oasis_files_dir': self.args_gen_files_il['oasis_files_dir'],
        }
        with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10004"}):
            self.manager.generate_losses(**call_args)

    def test_losses__run_ri(self):
        self.manager.generate_files(**self.args_gen_files_ri)
        run_settings = self.tmp_files.get('analysis_settings_json')
        self.write_json(run_settings, RI_RUN_SETTINGS)
        call_args = {
            **self.min_args,
            'oasis_files_dir': self.args_gen_files_ri['oasis_files_dir'],
        }
        with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10005"}):
            self.manager.generate_losses(**call_args)

    def test_losses__run_ri__net_only__intermediate_layers_skipped(self):
        """Net RI output is written only at reinsurance output levels, so the summarypy
        structures must not be built for the intermediate RI layers (#2162)."""
        self.write_str(self.tmp_oasis_files.get('oed_info_csv'), MULTI_LAYER_INF)
        self.write_str(self.tmp_oasis_files.get('oed_scope_csv'), MULTI_LAYER_SCP)
        self.manager.generate_files(**self.args_gen_files_ri)

        ri_dirs = [d for d in os.listdir(self.args_gen_files_ri['oasis_files_dir']) if d.startswith('RI_')]
        self.assertGreater(len(ri_dirs), 1)

        run_settings = self.tmp_files.get('analysis_settings_json')
        self.write_json(run_settings, RI_AAL_SETTINGS)
        call_args = {
            **self.min_args,
            'oasis_files_dir': self.args_gen_files_ri['oasis_files_dir'],
        }
        with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10011"}):
            self.manager.generate_losses(**call_args)

        run_input_dir = os.path.join(call_args['model_run_dir'], 'input')
        built = {
            ri_dir for ri_dir in ri_dirs
            if os.path.isfile(os.path.join(run_input_dir, ri_dir, 'ri', 'summary_info.npy'))
        }
        self.assertEqual(built, {max(ri_dirs, key=lambda d: int(d.split('_')[1]))})

    def test_losses__run_ri_and_rl__all_layers_summarised(self):
        """Gross RL output is produced at every RI layer, so requesting it alongside net RI
        output writes an rlsummaryxref into all of them - the pre-built summarypy structures
        must cover the same set."""
        self.write_str(self.tmp_oasis_files.get('oed_info_csv'), MULTI_LAYER_INF)
        self.write_str(self.tmp_oasis_files.get('oed_scope_csv'), MULTI_LAYER_SCP)
        self.manager.generate_files(**self.args_gen_files_ri)

        ri_dirs = [d for d in os.listdir(self.args_gen_files_ri['oasis_files_dir']) if d.startswith('RI_')]
        self.assertGreater(len(ri_dirs), 1)

        run_settings = self.tmp_files.get('analysis_settings_json')
        self.write_json(run_settings, {
            **RI_AAL_SETTINGS,
            'rl_output': True,
            'rl_summaries': RI_AAL_SETTINGS['ri_summaries'],
        })
        call_args = {
            **self.min_args,
            'oasis_files_dir': self.args_gen_files_ri['oasis_files_dir'],
        }
        with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10022"}):
            self.manager.generate_losses(**call_args)

        run_input_dir = os.path.join(call_args['model_run_dir'], 'input')
        built = {
            ri_dir for ri_dir in ri_dirs
            if os.path.isfile(os.path.join(run_input_dir, ri_dir, 'rl', 'summary_info.npy'))
        }
        self.assertEqual(built, set(ri_dirs))

    @patch('oasislmf.computation.hooks.post_analysis.PostAnalysis.run')
    def test_losses__run__post_analysis_is_called(self, mock_post_analysis):
        mock_post_analysis.__name__ = "run"
        mock_post_analysis.__globals__ = {'__name__': "oasislmf.computation.hooks.post_analysis.PostAnalysis"}
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)

        with self.tmp_dir() as tmp_module_dir:
            fake_module_path = pathlib.Path(tmp_module_dir, 'empty_module.py')
            fake_module_path.touch()
            call_args = {
                **self.min_args,
                'post_analysis_module': str(fake_module_path),
                'post_analysis_class_name': 'missing_class',
            }
            self.manager.generate_files(**self.args_gen_files_gul)
            self.manager.generate_oasis_losses(**call_args)
            self.assertTrue(mock_post_analysis.called)

    @patch('subprocess.Popen')
    def test_losses__run_ri__all_outputs__check_bash_script(self, mock_popen):
        mock_proc = Mock()
        mock_proc.pid = 12345
        mock_proc.communicate.return_value = (b'', None)
        mock_proc.returncode = 0
        mock_popen.return_value = mock_proc

        summary_type = 'summarypy'
        with self.tmp_dir() as model_run_dir, self.subTest(summary_type):
            self.manager.generate_files(summarypy=summary_type == 'summarypy', **self.args_gen_files_ri)
            run_settings = self.tmp_files.get('analysis_settings_json')
            self.write_json(run_settings, RI_ALL_OUTPUT_SETTINGS)
            call_args = {
                **self.min_args,
                'kernel_num_processes': 2,
                'kernel_fifo_relative': True,
                'oasis_files_dir': self.args_gen_files_ri['oasis_files_dir'],
                'model_run_dir': model_run_dir,
                'summarypy': summary_type == 'summarypy',
                'summarypy_low_memory': True,
            }
            with (patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10006"}),
                  LoggingContext(logging.getLogger("oasislmf"), logging.DEBUG)):
                self.manager.generate_losses(**call_args)

            # Check bash script vs reference
            self.assertTrue(mock_popen.called)
            bash_script_path = mock_popen.call_args.args[0][1]
            result_script = self.read_file(bash_script_path).decode()
            expected_script = self.read_file(ALL_EXPECTED_SCRIPT.format(summary_type)).decode()
            self.assertEqual(expected_script, result_script)

    def test_losses__chunked_workflow__structures_built_for_the_engine_that_runs(self):
        """The chunked workflow calls the dir step on its own, so that step -- not only the
        sub-steps that write the run script -- has to see the GUL engine selection. The chunks
        load whatever structures they find and ignore their own runtime peril filter, so
        pre-building the wrong engine's structures is silent.
        """
        from oasislmf.pytools.getmodel.structure import getmodel_structure_exists
        from oasislmf.pytools.gul.structure import gulpy_structure_exists
        from oasislmf.pytools.gulmc.structure import gulmc_structure_exists

        self.manager.generate_files(**self.args_gen_files_gul)
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)

        cases = [
            ({'gulmc': True}, (True, False, False)),
            ({'gulmc': False}, (False, True, True)),
            ({'model_custom_gulcalc': 'custom_gulcalc'}, (False, False, False)),
        ]
        for engine_args, (gulmc_built, gulpy_built, getmodel_built) in cases:
            with self.subTest(**engine_args), self.tmp_dir() as model_run_dir:
                self.manager.generate_losses_dir(**{
                    **self.min_args,
                    **engine_args,
                    'model_run_dir': model_run_dir,
                })
                self.assertEqual(gulmc_built, gulmc_structure_exists(model_run_dir))
                self.assertEqual(gulpy_built, gulpy_structure_exists(model_run_dir))
                self.assertEqual(getmodel_built, getmodel_structure_exists(model_run_dir))

    def test_losses__dir__occurrence_index_built_only_for_outputs_that_read_occurrences(self):
        """pltpy, aalpy and lecpy share an occurrence index built once by the dir step; it is
        skipped when no summary requests PLT, ALT or EPT/PSEPT."""
        from oasislmf.pytools.common.input_files import read_occurrence

        self.manager.generate_files(**self.args_gen_files_gul)
        cases = [
            ({"elt_sample": True}, False),
            ({"plt_moment": True}, True),
            ({"alt_period": True}, True),
        ]  # EPT/PSEPT need returnperiods.bin, which the dummy model lacks: see the test below
        for ord_output, built in cases:
            settings = {**MIN_RUN_SETTINGS, "gul_summaries": [{"id": 1, "ord_output": ord_output}]}
            self.write_json(self.tmp_files.get('analysis_settings_json'), settings)
            with self.subTest(**ord_output), self.tmp_dir() as model_run_dir:
                self.manager.generate_losses_dir(**{**self.min_args, 'model_run_dir': model_run_dir})
                input_dir = os.path.join(model_run_dir, 'input')
                self.assertEqual(built, os.path.isfile(os.path.join(input_dir, 'occurrence_index', 'source.json')))
                if built:
                    occ_csr, *_ = read_occurrence(input_dir)
                    self.assertIsInstance(occ_csr.occ_offsets, np.memmap)

    def test_losses__occurrence_outputs_requested(self):
        from oasislmf.computation.generate.losses import occurrence_outputs_requested

        def settings(runtype, ord_output):
            return {f"{runtype}_summaries": [{"id": 1, "ord_output": ord_output}]}

        for option in ["plt_sample", "plt_quantile", "plt_moment", "alt_period", "alt_meanonly",
                       "ept_full_uncertainty_aep", "ept_per_sample_mean_oep", "psept_aep"]:
            for runtype in ["gul", "il", "ri", "rl"]:
                with self.subTest(option=option, runtype=runtype):
                    self.assertTrue(occurrence_outputs_requested(settings(runtype, {option: True})))
        self.assertFalse(occurrence_outputs_requested(settings("gul", {"plt_moment": False})))
        self.assertFalse(occurrence_outputs_requested(settings("il", {"elt_sample": True, "elt_moment": True})))
        self.assertFalse(occurrence_outputs_requested({"gul_summaries": [{"id": 1}], "il_output": True}))

    def test_losses__dir__occurrence_index_failure_only_warns(self):
        self.manager.generate_files(**self.args_gen_files_gul)
        settings = {**MIN_RUN_SETTINGS, "gul_summaries": [{"id": 1, "ord_output": {"plt_moment": True}}]}
        self.write_json(self.tmp_files.get('analysis_settings_json'), settings)
        with (self.tmp_dir() as model_run_dir,
              patch('oasislmf.computation.generate.losses.write_occurrence_index', side_effect=ValueError('bad file')),
              self.assertLogs('oasislmf', level='WARNING') as logs):
            self.manager.generate_losses_dir(**{**self.min_args, 'model_run_dir': model_run_dir})
        self.assertTrue(any('occurrence index not built' in line for line in logs.output))

    @patch('subprocess.Popen')
    def test_losses__output__remove_working_file_controls_cleanup(self, mock_popen):
        """The ``remove_working_file`` option of the output step decides whether
        the outputs script deletes the ``work/`` and fifo dirs once it has finished."""
        mock_proc = Mock()
        mock_proc.pid = 12345
        mock_proc.communicate.return_value = (b'', None)
        mock_proc.returncode = 0
        mock_popen.return_value = mock_proc

        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        for remove_working_file in (True, False):
            with self.tmp_dir() as model_run_dir, self.subTest(remove_working_file=remove_working_file):
                call_args = {
                    **self.min_args,
                    'model_run_dir': model_run_dir,
                    'kernel_fifo_relative': True,
                    'max_process_id': 1,
                }
                self.manager.generate_losses_dir(**call_args)
                self.manager.generate_losses_output(**call_args, remove_working_file=remove_working_file)

                script = self.read_file(os.path.join(model_run_dir, 'run_outputs.sh')).decode()
                cleanup_lines = [
                    'rm -R -f {}'.format(os.path.join(model_run_dir, 'work', '*')),
                    'rm -R -f {}'.format(os.path.join(model_run_dir, 'fifo', '*')),
                ]
                for line in cleanup_lines:
                    if remove_working_file:
                        self.assertIn(line, script)
                    else:
                        self.assertNotIn(line, script)

    def test_losses__chucked_workflow(self):
        num_chunks = 5
        self.manager.generate_files(**self.args_gen_files_ri)
        run_settings = self.tmp_files.get('analysis_settings_json')
        self.write_json(run_settings, RI_RUN_SETTINGS)

        with self.tmp_dir() as model_run_dir:
            call_args = {
                **self.min_args,
                'oasis_files_dir': self.args_gen_files_ri['oasis_files_dir'],
                'max_process_id': num_chunks,
                'model_run_dir': model_run_dir,
            }
            self.manager.generate_losses_dir(**call_args)
            main_work_dir = os.path.join(model_run_dir, 'work')

            for i in range(1, num_chunks + 1):
                chunk_args = {
                    **call_args,
                    'process_number': i,
                    'analysis_pk': 1
                }
                with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10007"}):
                    self.manager.generate_losses_partial(**chunk_args)
                chunk_bash_path = os.path.join(model_run_dir, f'{i}.run_analysis.sh')
                chunk_work_dir = os.path.join(model_run_dir, f'{i}.work')

                self.assertTrue(os.path.isfile(chunk_bash_path))
                self.assertTrue(len(os.listdir(chunk_work_dir)) > 0)

                # should probably be checked and called from inside tested func
                # called to merge chunk work into main work dir
                merge_dirs(chunk_work_dir, main_work_dir)

            self.manager.generate_losses_output(**call_args)

    RI_ONLY_RUN_SETTINGS = {key: value for key, value in RI_RUN_SETTINGS.items() if not key.startswith('rl_')}
    """RI_RUN_SETTINGS without the reinsurer's loss (rl), which falls back to bash."""

    def _output_files(self, model_run_dir):
        output_dir = pathlib.Path(model_run_dir, 'output')
        return {str(p.relative_to(output_dir)): p.read_bytes() for p in sorted(output_dir.rglob('*')) if p.is_file()}

    def _assert_same_outputs(self, bash_run_dir, orchestrator_run_dir):
        """Same files under output/, every one byte-identical, and some loss tables among them."""
        bash_files = self._output_files(bash_run_dir)
        orchestrator_files = self._output_files(orchestrator_run_dir)
        self.assertEqual(sorted(bash_files), sorted(orchestrator_files))
        self.assertTrue(any(name.endswith('.csv') and 'summary-info' not in name for name in bash_files))
        for name, content in bash_files.items():
            self.assertEqual(content, orchestrator_files[name], f'output/{name} differs between bash and orchestrator runs')

    def _assert_ran_with(self, model_run_dir, log_dir, orchestrator):
        self.assertEqual(orchestrator, os.path.isfile(os.path.join(model_run_dir, log_dir, 'orchestrator.log')))

    def _compare_generate_losses(self, files_args, settings, port, **extra_args):
        """Run generate_losses with bash and with the orchestrator on the same inputs and compare output/."""
        self.manager.generate_files(**files_args)
        self.write_json(self.tmp_files.get('analysis_settings_json'), settings)
        with self.tmp_dir() as bash_run_dir, self.tmp_dir() as orchestrator_run_dir, \
                patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": port}):
            for model_run_dir, orchestrator in ((bash_run_dir, False), (orchestrator_run_dir, True)):
                self.manager.generate_losses(**{
                    **self.min_args,
                    'oasis_files_dir': files_args['oasis_files_dir'],
                    'model_run_dir': model_run_dir,
                    'kernel_num_processes': 2,
                    'orchestrator': orchestrator,
                    **extra_args,
                })
                self.assertTrue(os.path.isfile(os.path.join(model_run_dir, 'run_kernel.sh')))
                self._assert_ran_with(model_run_dir, 'log', orchestrator)
            self._assert_same_outputs(bash_run_dir, orchestrator_run_dir)
            return sorted(self._output_files(orchestrator_run_dir))

    @pytest.mark.full_kernel
    @pytest.mark.requires_bash
    def test_losses__orchestrator__ri_multi_layer_with_final_inuring_priority_matches_bash(self):
        self.write_str(self.tmp_oasis_files.get('oed_info_csv'), MULTI_LAYER_INF)
        self.write_str(self.tmp_oasis_files.get('oed_scope_csv'), MULTI_LAYER_SCP)
        settings = {**RI_AAL_SETTINGS, 'ri_inuring_priorities': [1]}
        outputs = self._compare_generate_losses(self.args_gen_files_ri, settings, "10033")
        self.assertIn('ri_IP2_S1_selt.csv', outputs)
        self.assertIn('ri_S1_selt.csv', outputs)

    @pytest.mark.full_kernel
    @pytest.mark.requires_bash
    def test_losses__orchestrator__chunked_workflow_matches_bash(self):
        num_chunks = 2
        self.manager.generate_files(**self.args_gen_files_ri)
        self.write_json(self.tmp_files.get('analysis_settings_json'), self.RI_ONLY_RUN_SETTINGS)
        with self.tmp_dir() as bash_run_dir, self.tmp_dir() as orchestrator_run_dir:
            for model_run_dir, orchestrator in ((bash_run_dir, False), (orchestrator_run_dir, True)):
                call_args = {
                    **self.min_args,
                    'oasis_files_dir': self.args_gen_files_ri['oasis_files_dir'],
                    'max_process_id': num_chunks,
                    'model_run_dir': model_run_dir,
                    'orchestrator': orchestrator,
                }
                self.manager.generate_losses_dir(**call_args)
                main_work_dir = os.path.join(model_run_dir, 'work')
                for i in range(1, num_chunks + 1):
                    with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10034"}):
                        self.manager.generate_losses_partial(**{**call_args, 'process_number': i, 'analysis_pk': 1})
                    self.assertTrue(os.path.isfile(os.path.join(model_run_dir, f'{i}.run_analysis.sh')))
                    self._assert_ran_with(model_run_dir, os.path.join('log', str(i)), orchestrator)
                    merge_dirs(os.path.join(model_run_dir, f'{i}.work'), main_work_dir)
                self.manager.generate_losses_output(**call_args)
                self._assert_ran_with(model_run_dir, os.path.join('log', 'out'), orchestrator)
            self._assert_same_outputs(bash_run_dir, orchestrator_run_dir)

    @pytest.mark.requires_bash
    def test_losses__orchestrator__unsupported_config_falls_back_to_bash(self):
        self.manager.generate_files(**self.args_gen_files_ri)
        self.write_json(self.tmp_files.get('analysis_settings_json'), RI_RUN_SETTINGS)
        with self.tmp_dir() as model_run_dir, \
                patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10035"}), \
                self.assertLogs('oasislmf.execution.runner', level='WARNING') as logs:
            self.manager.generate_losses(**{**self.min_args, 'oasis_files_dir': self.args_gen_files_ri['oasis_files_dir'],
                                            'model_run_dir': model_run_dir, 'kernel_num_processes': 2, 'orchestrator': True})
            self._assert_ran_with(model_run_dir, 'log', False)
            self.assertTrue(any(name.startswith('rl_S1_') for name in self._output_files(model_run_dir)))
        self.assertTrue(any('rlcombine' in line and 'bash script instead' in line for line in logs.output))

    def test_losses__orchestrator__error__exception_raised__outputs(self):
        self.manager.generate_files(**self.args_gen_files_ri)
        self.write_json(self.tmp_files.get('analysis_settings_json'), RI_AAL_SETTINGS)
        run_dir = self.tmp_dirs.get('model_run_dir').name
        call_args = {**self.min_args, 'oasis_files_dir': self.args_gen_files_ri['oasis_files_dir'], 'max_process_id': 1,
                     'model_run_dir': run_dir, 'orchestrator': True}
        self.manager.generate_losses_dir(**call_args)
        with self._caplog.at_level(logging.INFO), self.assertRaises(OasisException) as context:
            self.manager.generate_losses_output(**call_args)
        self.assertIn('Kernel execution error: non-zero exit code or error/warning messages detected', str(context.exception))
        self.assertIn('KERNEL_STDERR', self._caplog.text)
        self.assertIn('orchestrator outputs failed', self._caplog.text)
        self._assert_ran_with(run_dir, os.path.join('log', 'out'), True)

    @patch('oasislmf.execution.runner.run')
    def test_losses__orchestrator_option_reaches_the_runner(self, mock_run_func):
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        for orchestrator in (False, True):
            with self.subTest(orchestrator=orchestrator), self.tmp_dir() as model_run_dir:
                mock_run_func.reset_mock()
                self.manager.generate_losses(**{**self.min_args, 'model_run_dir': model_run_dir, 'orchestrator': orchestrator})
                self.assertEqual(orchestrator, mock_run_func.call_args.kwargs.get('orchestrator', False))

    @patch('oasislmf.execution.runner.run', side_effect=TypeError('planner bug'))
    def test_losses__orchestrator__type_error_in_the_run_is_not_a_signature_fallback(self, mock_run_func):
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        with self.tmp_dir() as model_run_dir, warnings.catch_warnings(record=True) as caught, \
                self.assertRaisesRegex(TypeError, 'planner bug'):
            warnings.simplefilter('always')
            self.manager.generate_losses(**{**self.min_args, 'model_run_dir': model_run_dir, 'orchestrator': True})
        mock_run_func.assert_called_once()
        self.assertTrue(mock_run_func.call_args.kwargs['orchestrator'])
        self.assertFalse(any("doesn't accept new runner arguments" in str(w.message) for w in caught))

    SUPPLIER_RUNNER_WARNING = "supplier.supplier_model_runner.{} does not take an 'orchestrator' argument"
    OLD_RUNNER_WARNING = "supplier.supplier_model_runner doesn't accept new runner arguments"

    def _run_supplier_runner(self, module, orchestrator):
        """generate_losses with ``module`` as the model's supplier_model_runner.

        Returns:
            types.SimpleNamespace: ``warnings``, the messages of the warnings raised; ``logs``, the step's log lines;
            ``script``, whether run_kernel.sh was written.
        """
        with self.tmp_dir() as model_run_dir, warnings.catch_warnings(record=True) as caught, \
                self.assertLogs('oasislmf.computation.base', level='INFO') as logs, \
                patch.object(GenerateLosses, '_get_model_runner', return_value=(module, 'supplier')):
            warnings.simplefilter('always')
            self.manager.generate_losses(**{**self.min_args, 'model_run_dir': model_run_dir, 'orchestrator': orchestrator})
            script = os.path.isfile(os.path.join(model_run_dir, 'run_kernel.sh'))
        return types.SimpleNamespace(warnings=[str(w.message) for w in caught], logs='\n'.join(logs.output), script=script)

    def _run_supplier_runner_with_and_without_orchestrator(self, run):
        """Run ``run`` as a supplier runner's ``run``, with the orchestrator off then on.

        Returns:
            tuple: the keyword arguments of each call of ``run``, and the ``_run_supplier_runner`` result of each run.
        """
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        calls = []

        @functools.wraps(run)
        def recorded(analysis_settings, **kwargs):
            calls.append(kwargs)
            return run(analysis_settings, **kwargs)

        module = types.SimpleNamespace(run=recorded)
        results = [self._run_supplier_runner(module, orchestrator) for orchestrator in (False, True)]
        return calls, results

    def _assert_runner_args_as_without_orchestrator(self, run, script_written):
        """With the orchestrator on, a supplier runner that does not name it gets the arguments it gets with it off
        (those of main), and a warning says that the bash script runs."""
        calls, (off, on) = self._run_supplier_runner_with_and_without_orchestrator(run)
        self.assertEqual(2, len(calls))
        self.assertNotIn('orchestrator', calls[1])
        self.assertEqual(sorted(calls[0]), sorted(calls[1]))
        run_dependent = {'filename', 'socket_server_port'}
        self.assertEqual({k: v for k, v in calls[0].items() if k not in run_dependent},
                         {k: v for k, v in calls[1].items() if k not in run_dependent})
        for result in (off, on):
            self.assertEqual(script_written, result.script)
            self.assertFalse(any(self.OLD_RUNNER_WARNING in m for m in result.warnings))
        self.assertNotIn(self.SUPPLIER_RUNNER_WARNING.format('run'), off.logs)
        self.assertIn(self.SUPPLIER_RUNNER_WARNING.format('run'), on.logs)

    def test_losses__orchestrator__supplier_runner_shaped_like_the_builtin_one__runs_bash(self):
        """Named parameters and **kwargs passed on to genbash, as oasislmf's own runner.run up to 2.5.10."""
        def run(analysis_settings, number_of_processes=-1, set_alloc_rule_gul=None, set_alloc_rule_il=None, set_alloc_rule_ri=None,
                run_debug=False, custom_gulcalc_cmd=None, custom_gulcalc_log_start=None, custom_gulcalc_log_finish=None,
                custom_get_getmodel_cmd=None, custom_gulcalc_supports_packing=False, filename='run_kernel.sh',
                df_engine='oasis_data_manager.df_reader.reader.OasisPandasReader', model_df_engine=None, dynamic_footprint=False,
                resource_monitor_interval=1, disable_resource_report=False, log_level=None, **kwargs):
            genbash(number_of_processes, analysis_settings, gul_alloc_rule=set_alloc_rule_gul, il_alloc_rule=set_alloc_rule_il,
                    ri_alloc_rule=set_alloc_rule_ri, bash_trace=run_debug, filename=filename, _get_getmodel_cmd=custom_get_getmodel_cmd,
                    custom_gulcalc_log_start=custom_gulcalc_log_start, custom_gulcalc_log_finish=custom_gulcalc_log_finish,
                    model_df_engine=model_df_engine or df_engine, dynamic_footprint=dynamic_footprint, log_level=log_level, **kwargs)

        self._assert_runner_args_as_without_orchestrator(run, script_written=True)

    def test_losses__orchestrator__supplier_runner_with_every_argument_and_no_kwargs__keeps_them(self):
        """Not downgraded to the old argument set because it has no ``orchestrator`` parameter."""
        def run(analysis_settings, number_of_processes, filename, num_reinsurance_iterations, set_alloc_rule_gul, set_alloc_rule_il,
                set_alloc_rule_ri, num_gul_per_lb, num_fm_per_lb, run_debug, stderr_guard, fifo_tmp_dir, custom_gulcalc_cmd,
                custom_gulcalc_log_start, custom_gulcalc_log_finish, custom_gulcalc_supports_packing, gulmc, gul_random_generator,
                gulmc_effective_damageability, gulmc_vuln_cache_size, section_merge, fmpy_low_memory, fmpy_sort_output,
                summarypy_low_memory, event_shuffle, peril_filter, join_summary_info, model_df_engine, dynamic_footprint, analysis_pk,
                socket_server_size, socket_server_port, resource_monitor_interval, disable_resource_report, log_level,
                model_py_server=False):
            pass

        self._assert_runner_args_as_without_orchestrator(run, script_written=False)

    def test_losses__orchestrator__supplier_runner_calling_genbash_with_its_own_arguments__says_bash_runs(self):
        def run(analysis_settings, number_of_processes=-1, filename='run_kernel.sh', **kwargs):
            genbash(number_of_processes, analysis_settings, filename=filename)

        self._assert_runner_args_as_without_orchestrator(run, script_written=True)

    def test_losses__orchestrator__supplier_runner_naming_orchestrator__receives_it(self):
        def run(analysis_settings, orchestrator=False, **kwargs):
            pass

        calls, (off, on) = self._run_supplier_runner_with_and_without_orchestrator(run)
        self.assertEqual([False, True], [call.get('orchestrator', False) for call in calls])
        self.assertEqual(sorted(calls[0]), sorted(set(calls[1]) - {'orchestrator'}))
        self.assertNotIn(self.SUPPLIER_RUNNER_WARNING.format('run'), on.logs)

    def test_losses__orchestrator__old_supplier_runner_falls_back_to_the_old_arguments(self):
        def run(analysis_settings, number_of_processes, filename, num_reinsurance_iterations, run_debug, stderr_guard,
                gul_legacy_stream, set_alloc_rule_gul=None, set_alloc_rule_il=None, set_alloc_rule_ri=None, fifo_tmp_dir=True,
                custom_gulcalc_cmd=None):
            pass

        calls, (off, on) = self._run_supplier_runner_with_and_without_orchestrator(run)
        self.assertEqual(4, len(calls))
        self.assertEqual(calls[1], {**calls[3], 'filename': calls[1]['filename']})
        self.assertFalse(calls[3]['gul_legacy_stream'])
        for result in (off, on):
            self.assertTrue(any(self.OLD_RUNNER_WARNING in m for m in result.warnings))
        self.assertIn(self.SUPPLIER_RUNNER_WARNING.format('run'), on.logs)

    def test_losses__supplier_runner__type_error_while_running__retried_with_the_old_arguments_as_on_main(self):
        """Without the orchestrator in its arguments, any TypeError of a supplier runner is taken for an old signature."""
        def run(analysis_settings, **kwargs):
            if 'log_level' in kwargs:
                raise TypeError("old_genbash() got an unexpected keyword argument 'log_level'")

        calls, (off, on) = self._run_supplier_runner_with_and_without_orchestrator(run)
        self.assertEqual(4, len(calls))
        self.assertEqual(sorted(calls[0]), sorted(calls[2]))
        self.assertEqual(sorted(calls[1]), sorted(calls[3]))
        self.assertIn('gul_legacy_stream', calls[3])
        for result in (off, on):
            self.assertTrue(any(self.OLD_RUNNER_WARNING in m for m in result.warnings))

    def test_losses__orchestrator__chunk_and_output_steps_of_a_supplier_runner(self):
        """run_analysis and run_outputs get the option only when they name it; else a warning says bash runs."""
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        received = []

        def run_analysis(**params):
            received.append(params)

        def run_outputs(**params):
            received.append(params)

        def run_analysis_with_orchestrator(orchestrator=False, **params):
            received.append({**params, 'orchestrator': orchestrator})

        def run_outputs_with_orchestrator(orchestrator=False, **params):
            received.append({**params, 'orchestrator': orchestrator})

        for module, takes_it in ((types.SimpleNamespace(run_analysis=run_analysis, run_outputs=run_outputs), False),
                                 (types.SimpleNamespace(run_analysis=run_analysis_with_orchestrator,
                                                        run_outputs=run_outputs_with_orchestrator), True)):
            with self.subTest(takes_it=takes_it), self.tmp_dir() as model_run_dir, \
                    self.assertLogs('oasislmf.computation.base', level='INFO') as logs, \
                    patch.object(GenerateLossesBase, '_get_model_runner', return_value=(module, 'supplier')):
                received.clear()
                call_args = {**self.min_args, 'model_run_dir': model_run_dir, 'max_process_id': 2, 'orchestrator': True}
                self.manager.generate_losses_dir(**call_args)
                self.manager.generate_losses_partial(**{**call_args, 'process_number': 2})
                self.manager.generate_losses_output(**call_args)
                self.assertEqual([takes_it, takes_it], [params.get('orchestrator', False) for params in received])
                for function_name in ('run_analysis', 'run_outputs'):
                    self.assertEqual(not takes_it, self.SUPPLIER_RUNNER_WARNING.format(function_name) in '\n'.join(logs.output))

    @patch('oasislmf.execution.runner.run_outputs')
    @patch('oasislmf.execution.runner.run_analysis')
    def test_losses__orchestrator__supplier_runner_reexporting_the_builtin_chunk_and_output_functions(self, mock_run_analysis,
                                                                                                      mock_run_outputs):
        """A supplier_model_runner.py that imports everything from oasislmf's runner and overrides only ``run`` gets the
        option in the chunk and output steps, whose functions are oasislmf's own."""
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        with self.tmp_dir() as tmp, self.tmp_dir() as model_run_dir, \
                self.assertLogs('oasislmf.computation.base', level='INFO') as logs:
            package_dir = os.path.join(tmp, 'runner_reexporting_the_builtin_one')
            os.makedirs(package_dir)
            with open(os.path.join(package_dir, 'supplier_model_runner.py'), 'w') as f:
                f.write("from oasislmf.execution.runner import *  # noqa: F401,F403\n\n\n"
                        "def run(analysis_settings, **kwargs):\n"
                        "    pass\n")
            call_args = {**self.min_args, 'model_run_dir': model_run_dir, 'max_process_id': 2, 'orchestrator': True,
                         'model_package_dir': package_dir}
            self.manager.generate_losses_dir(**call_args)
            self.manager.generate_losses_partial(**{**call_args, 'process_number': 2})
            self.manager.generate_losses_output(**call_args)
        self.assertTrue(mock_run_analysis.call_args.kwargs['orchestrator'])
        self.assertTrue(mock_run_outputs.call_args.kwargs['orchestrator'])
        self.assertNotIn("does not take an 'orchestrator' argument", '\n'.join(logs.output))

    def test_runner_takes_orchestrator__by_name_or_unchanged_from_the_builtin_runner(self):
        def by_name(analysis_settings, orchestrator=False, **kwargs):
            pass

        def keyword_only(*, orchestrator=False, **params):
            pass

        def through_kwargs(analysis_settings, **kwargs):
            pass

        cases = [
            (builtin_runner, 'run_analysis', True),
            (types.SimpleNamespace(run_analysis=builtin_runner.run_analysis), 'run_analysis', True),
            (types.SimpleNamespace(run_outputs=builtin_runner.run_outputs), 'run_outputs', True),
            (types.SimpleNamespace(run=by_name), 'run', True),
            (types.SimpleNamespace(run_analysis=keyword_only), 'run_analysis', True),
            (types.SimpleNamespace(run=through_kwargs), 'run', False),
            (types.SimpleNamespace(run_analysis=functools.partial(builtin_runner.run_analysis)), 'run_analysis', False),
            (types.SimpleNamespace(), 'run_outputs', False),
        ]
        for module, function_name, expected in cases:
            with self.subTest(function=getattr(module, function_name, None), name=function_name):
                self.assertEqual(expected, runner_takes_orchestrator(module, function_name))

    @patch('oasislmf.execution.runner.run_outputs')
    @patch('oasislmf.execution.runner.run_analysis')
    def test_losses__orchestrator_option_reaches_the_chunk_and_output_steps(self, mock_run_analysis, mock_run_outputs):
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        for orchestrator in (False, True):
            with self.subTest(orchestrator=orchestrator), self.tmp_dir() as model_run_dir:
                call_args = {**self.min_args, 'model_run_dir': model_run_dir, 'max_process_id': 2, 'orchestrator': orchestrator}
                self.manager.generate_losses_dir(**call_args)
                self.manager.generate_losses_partial(**{**call_args, 'process_number': 2})
                self.manager.generate_losses_output(**call_args)
                self.assertEqual(orchestrator, mock_run_analysis.call_args.kwargs.get('orchestrator', False))
                self.assertEqual(2, mock_run_analysis.call_args.kwargs['process_number'])
                self.assertEqual(orchestrator, mock_run_outputs.call_args.kwargs.get('orchestrator', False))

    @patch('oasislmf.execution.runner.run_outputs')
    @patch('oasislmf.execution.runner.run_analysis')
    def test_losses__chunked_workflow__samples_set__in_model_settings(self, mock_run_analysis, mock_run_outputs):
        # each chunk / output step must use the settings stored by generate_losses_dir,
        # which hold number_of_samples taken from model_default_samples
        expected_samples = 250
        model_settings = {**MIN_MODEL_SETTINGS, 'model_default_samples': expected_samples}
        no_samples_settings = MIN_RUN_SETTINGS.copy()
        no_samples_settings.pop('number_of_samples')
        self.write_json(self.tmp_files.get('model_settings_json'), model_settings)
        self.write_json(self.tmp_files.get('analysis_settings_json'), no_samples_settings)
        self.manager.generate_files(**self.args_gen_files_gul)

        with self.tmp_dir() as model_run_dir:
            call_args = {
                **self.min_args,
                'model_settings_json': self.tmp_files.get('model_settings_json').name,
                'max_process_id': 2,
                'model_run_dir': model_run_dir,
            }
            self.manager.generate_losses_dir(**call_args)
            with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10022"}):
                self.manager.generate_losses_partial(**{**call_args, 'process_number': 1, 'analysis_pk': 1})
            self.manager.generate_losses_output(**call_args)

        self.assertEqual(mock_run_analysis.call_args.kwargs['number_of_samples'], expected_samples)
        self.assertEqual(mock_run_outputs.call_args.kwargs['analysis_settings']['number_of_samples'], expected_samples)

    @patch('oasislmf.execution.runner.run')
    def test_losses__supplier_model_ruuner(self, mock_run_func):
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        call_args = {
            **self.min_args,
            'model_package_dir': FAKE_MODEL_RUNNER,
        }
        with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10008"}):
            self.manager.generate_losses(**call_args)
        mock_run_func.assert_called_once()

    @patch('oasislmf.execution.runner.run')
    def test_losses__supplier_model_runner_old(self, mock_run_func):
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        call_args = {
            **self.min_args,
            'model_package_dir': FAKE_MODEL_RUNNER__OLD,
        }
        self.manager.generate_losses(**call_args)
        mock_run_func.assert_called_once()

    @given(
        gul_alloc=st.sampled_from([None, 99]),
        il_alloc=st.sampled_from([None, 99]),
        ri_alloc=st.sampled_from([None, 99]),
        event_shuffle=st.sampled_from([None, 99]),
        gul_random_generator=st.sampled_from([None, 99])
    )
    @patch('oasislmf.execution.runner.run')
    def test_losses__kernel_alloc_set_invalid(self, mock_run_func, gul_alloc, il_alloc, ri_alloc, event_shuffle, gul_random_generator):
        if any([gul_alloc, il_alloc, ri_alloc, event_shuffle, gul_random_generator]):
            call_args = {
                **self.min_args,
                'analysis_settings_json': ANALYSIS_SETTINGS,
                'kernel_alloc_rule_gul': gul_alloc,
                'kernel_alloc_rule_il': il_alloc,
                'kernel_alloc_rule_ri': ri_alloc,
                'kernel_event_shuffle': event_shuffle,
                'gul_random_generator': gul_random_generator
            }
            with (self.assertRaises(OasisException) as context,
                  patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10010"})):
                self.manager.generate_losses(**call_args)
            self.assertIn('Not within valid ranges', str(context.exception))
            mock_run_func.assert_not_called()

    def test_losses__custom_gul_not_found__expection_raised(self):
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)

        call_args = {
            **self.min_args,
            'model_custom_gulcalc': 'dude_wheres_my_gulcalc?',
        }
        with self.assertRaises(OasisException) as context:
            self.manager.generate_losses(**call_args)
        self.assertIn('Run error: Custom Gulcalc command', str(context.exception))

    def test_losses__invalid_events__expection_raised(self):
        with self.tmp_dir() as model_run_dir:
            self.write_json(self.tmp_files.get('analysis_settings_json'), INVALID_RUN_SETTINGS)
            self.manager.generate_files(**self.args_gen_files_gul)
            with (self.assertRaises(OasisException) as context,
                  patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10012"})):
                call_args = {**self.min_args, 'model_run_dir': model_run_dir}
                self.manager.generate_losses(**call_args)
            self.assertIn('Could not find events data file:', str(context.exception))

    @patch('oasislmf.execution.bash.get_modelcmd')
    def test_losses__bash_error__expection_raised__all(self, mock_inject_bash_error):
        mock_inject_bash_error.return_value = 'exit 1'
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        call_args = {
            **self.min_args,
            'verbose': True,
            'model_custom_gulcalc': 'gulmc',
        }
        with self._caplog.at_level(logging.INFO):
            with (self.assertRaises(OasisException) as context,
                  patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10013"})):
                self.manager.generate_losses(**call_args)
            expected_error = 'Kernel execution error: non-zero exit code or error/warning messages detected'
            self.assertIn(expected_error, str(context.exception))
        self.assertIn('BASH_TRACE:', self._caplog.text)
        self.assertIn('KERNEL_STDERR:', self._caplog.text)
        self.assertIn('GUL_STDERR', self._caplog.text)
        self.assertIn('STDOUT:', self._caplog.text)

    @patch('oasislmf.execution.bash.get_modelcmd')
    def test_losses__bash_error__expection_raised__single_chunk(self, mock_inject_bash_error):
        mock_inject_bash_error.return_value = 'exit 1'
        self.write_json(self.tmp_files.get('analysis_settings_json'), MIN_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        call_args = {
            **self.min_args,
            'verbose': True,
            'max_process_id': 250,
            'model_custom_gulcalc': 'gulmc',
            'process_number': 1
        }
        with self._caplog.at_level(logging.INFO):
            with (self.assertRaises(OasisException) as context,
                  patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10014"})):
                self.manager.generate_losses_partial(**call_args)
            expected_error = 'Kernel execution error: non-zero exit code or error/warning messages detected'
            self.assertIn(expected_error, str(context.exception))
        self.assertIn('BASH_TRACE:', self._caplog.text)
        self.assertIn('KERNEL_STDERR:', self._caplog.text)
        self.assertIn('GUL_STDERR', self._caplog.text)
        self.assertIn('STDOUT:', self._caplog.text)

    def test_losses__bash_error__exception_raised__outputs(self):
        self.manager.generate_files(**self.args_gen_files_ri)
        run_settings = self.tmp_files.get('analysis_settings_json')
        self.write_json(run_settings, RI_AAL_SETTINGS)
        run_dir = self.tmp_dirs.get('model_run_dir').name
        call_args = {
            **self.min_args,
            'oasis_files_dir': self.args_gen_files_ri['oasis_files_dir'],
            'verbose': True,
            'max_process_id': 1,
            'model_run_dir': run_dir
        }
        self.manager.generate_losses_dir(**call_args)

        chunk_args = {
            **call_args,
            'process_number': 1,
            'analysis_pk': 1
        }
        with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10015"}):
            self.manager.generate_losses_partial(**chunk_args)
        with self.assertRaises(OasisException) as context:
            self.manager.generate_losses_output(**call_args)
        expected_error = 'Kernel execution error: non-zero exit code or error/warning messages detected'
        self.assertIn(expected_error, str(context.exception))

    @patch('oasislmf.execution.runner.run')
    @patch('oasislmf.computation.generate.losses.subprocess.run')
    def test_losses__parquet_output__supported(self, mock_subprocess, mock_runner):
        self.write_json(self.tmp_files.get('analysis_settings_json'), PARQUET_GUL_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)

        mock_check_parquet = Mock()
        mock_check_parquet.stderr.decode.return_value = 'Parquet output enabled'
        mock_subprocess.return_value = mock_check_parquet

        with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10016"}):
            self.manager.generate_losses(**self.min_args)
        mock_runner.assert_called_once()

    def test_losses__il_files_missing__expection_raised(self):
        self.write_json(self.tmp_files.get('analysis_settings_json'), RI_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)

        call_args = {
            **self.min_args,
            'check_missing_inputs': True,
        }
        with (self.assertRaises(OasisException) as context,
              patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10018"})):
            self.manager.generate_losses(**call_args)
        expected_error = "[\'IL\', \'RI\', \'RL\'] are enabled in the analysis_settings without the generated input files"
        self.assertIn(expected_error, str(context.exception))

    def test_losses__il_files_missing__output_skipped(self):
        self.write_json(self.tmp_files.get('analysis_settings_json'), RI_RUN_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)

        with (self._caplog.at_level(logging.WARN),
              patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10019"})):
            self.manager.generate_losses(**self.min_args)
        expected_warning = "[\'IL\', \'RI\', \'RL\'] are enabled in the analysis_settings without the generated input files"
        self.assertIn(expected_warning, self._caplog.text)

    def test_losses__no_samples_set__expection_raised(self):
        NO_SAMPLES_SETTINGS = MIN_RUN_SETTINGS.copy()
        NO_SAMPLES_SETTINGS.pop('number_of_samples')

        self.write_json(self.tmp_files.get('analysis_settings_json'), NO_SAMPLES_SETTINGS)
        self.manager.generate_files(**self.args_gen_files_gul)
        with (self.assertRaises(OasisException) as context,
              patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10020"})):
            self.manager.generate_losses(**self.min_args)
        expected_error = "'number_of_samples' not set in analysis_settings and no model_settings.json file provided"
        self.assertIn(expected_error, str(context.exception))

    @patch('oasislmf.execution.runner.run')
    def test_losses__samples_set__in_model_settings(self, mock_runner):
        expected_samples = 250
        MODEL_SETTINGS = MIN_MODEL_SETTINGS.copy()
        MODEL_SETTINGS['model_default_samples'] = expected_samples

        NO_SAMPLES_SETTINGS = MIN_RUN_SETTINGS.copy()
        NO_SAMPLES_SETTINGS.pop('number_of_samples')

        self.write_json(self.tmp_files.get('model_settings_json'), MODEL_SETTINGS)
        self.write_json(self.tmp_files.get('analysis_settings_json'), NO_SAMPLES_SETTINGS)

        call_args = {**self.min_args, 'model_settings_json': self.tmp_files.get('model_settings_json').name}
        self.manager.generate_files(**self.args_gen_files_gul)
        with patch.dict(os.environ, {"OASIS_SOCKET_SERVER_PORT": "10021"}):
            self.manager.generate_losses(**call_args)

        called_settings = mock_runner.call_args.args[0]
        self.assertEqual(expected_samples, called_settings['number_of_samples'])
