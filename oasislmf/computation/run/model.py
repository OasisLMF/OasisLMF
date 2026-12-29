__all__ = [
    'RunModel',
    'GenerateComputationSettingsJsonSchema'
]

import os
import json
from tqdm import tqdm

from ..base import ComputationStep

from ..generate.files import GenerateFiles
from ..generate.losses import GenerateLosses
from ..hooks.pre_analysis import ExposurePreAnalysis
from ..hooks.post_analysis import PostAnalysis
from ..hooks.post_file_gen import PostFileGen
from ..hooks.pre_loss import PreLoss
from .check import CheckModel

from ...utils.data import get_exposure_data
from ...utils.inputs import str2bool
from ...utils.path import empty_dir


class RunModel(ComputationStep):
    """Run models end to end."""

    # Override params
    step_params = [
        {'name': 'oasis_files_dir', 'flag': '-o', 'is_path': True, 'pre_exist': False,
            'help': 'Path to the directory in which to generate the Oasis files'},
        {'name': 'exposure_pre_analysis_module', 'required': False, 'is_path': True,
            'pre_exist': True, 'help': 'Exposure Pre-Analysis lookup module path'},
        {'name': 'post_analysis_module', 'required': False, 'is_path': True, 'pre_exist': True,
         'help': 'Post-Analysis module path'},
        {'name': 'pre_loss_module', 'required': False, 'is_path': True,
         'pre_exist': True, 'help': 'pre-loss hook module path'},
        {'name': 'post_file_gen_module', 'required': False, 'is_path': True,
         'pre_exist': True, 'help': 'post-file gen hook module path'},
        {'name': 'model_check', 'type': str2bool, 'const': True, 'nargs': '?', 'default': False,
         'help': 'Check the generated Oasis files against the model data (as `oasislmf model check`) before generating losses, '
                 'stopping the run on errors'},
    ]
    # Add params from each sub command not in 'step_params'
    chained_commands = [
        GenerateLosses,
        PostFileGen,
        PreLoss,
        GenerateFiles,
        ExposurePreAnalysis,
        PostAnalysis,
        CheckModel,
    ]

    def get_exposure_data_config(self):
        return {
            'location': self.oed_location_csv,
            'account': self.oed_accounts_csv,
            'ri_info': self.oed_info_csv,
            'ri_scope': self.oed_scope_csv,
            'oed_schema_info': self.oed_schema_info if self.oed_schema_info is not None else self.settings.get('oed_version', None),
            'currency_conversion': self.currency_conversion_json,
            'check_oed': self.check_oed,
            'use_field': True,
            'location_numbers': self.location,
            'portfolio_numbers': self.portfolio,
            'account_numbers': self.account,
            'base_df_engine': self.base_df_engine,
            'exposure_df_engine': self.exposure_df_engine,
            'backend_dtype': self.oed_backend_dtype,
            'supported_oed_versions': self.settings.get('data_settings', {}).get('supported_oed_versions'),
            'disable_oed_version_update': self.disable_oed_version_update,
        }

    def run(self):
        # setup output dir
        if not self.model_run_dir:
            self.model_run_dir = GenerateLosses._get_output_dir(self)
        if os.path.exists(self.model_run_dir):
            empty_dir(self.model_run_dir)
        os.makedirs(os.path.join(self.model_run_dir, 'input'))

        self.kwargs['model_run_dir'] = self.model_run_dir
        # TODO: input oasis_files_dir is actually not use in the code
        self.kwargs['oasis_files_dir'] = os.path.join(self.model_run_dir, 'input')
        self.oasis_files_dir = self.kwargs['oasis_files_dir']

        self.kwargs['exposure_data'] = get_exposure_data(self, add_internal_col=True)

        # Run chain
        cmds = []
        if self.exposure_pre_analysis_module:
            cmds += [(ExposurePreAnalysis, self.kwargs)]
        cmds += [(GenerateFiles, self.kwargs)]
        if self.post_file_gen_module:
            cmds += [(PostFileGen, self.kwargs)]
        if self.pre_loss_module:
            cmds += [(PreLoss, self.kwargs)]
        if self.model_check:
            cmds += [(CheckModel, {**self.kwargs, 'check_inputs_dir': self.oasis_files_dir})]
        cmds += [(GenerateLosses, self.kwargs)]
        if self.post_analysis_module:
            cmds += [(PostAnalysis, self.kwargs)]
        with tqdm(total=len(cmds)) as pbar:
            for cmd in cmds:
                cmd[0](**cmd[1]).run()
                pbar.update(1)

        self.logger.info('\nModel run completed successfully in {}'.format(self.model_run_dir))


class GenerateComputationSettingsJsonSchema(ComputationStep):
    step_params = [
        {'name': 'oasis_files_dir', 'flag': '-o', 'is_path': True, 'pre_exist': False, 'default': '.',
         'help': 'Path to the directory in which to generate the Settings schema files'},
    ]

    def run(self):
        computation_settings_schema_fp = os.path.abspath(os.path.join(self.oasis_files_dir, "computation_settings_schema.json"))
        with open(computation_settings_schema_fp, 'w') as fout:
            json.dump(RunModel.get_computation_settings_json_schema(), fout)
        self.logger.info(f"computation settings schema generated at {computation_settings_schema_fp}")
