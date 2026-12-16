__all__ = [
    'PreLoss'
]

import json
import pathlib

from ..base import ComputationStep
from ...utils.data import get_exposure_data, analysis_settings_loader, model_settings_loader
from ...utils.inputs import str2bool
from ...utils.path import get_custom_module
from ...utils.exceptions import OasisException


class PreLoss(ComputationStep):
    """Computation step that will be call just before loss compuation.
    On the platform it will be called on each machine performing the loss calculation,
    Add the ability to specify a model specific step that will modify or expand on the loss calculation input file on each worker.
    """
    settings_params = [{'name': 'analysis_settings_json', 'loader': analysis_settings_loader, 'user_role': 'user'},
                       {'name': 'model_settings_json', 'loader': model_settings_loader}]

    step_params = [{'name': 'pre_loss_module', 'required': True, 'is_path': True, 'pre_exist': True,
                    'help': 'pre loss calculation lookup module path'},
                   {'name': 'pre_loss_class_name', 'admin_only': True, 'default': 'PreLoss',
                    'help': 'Name of the class to use for the pre loss calculation'},
                   {'name': 'pre_loss_setting_json', 'is_path': True, 'pre_exist': True,
                    'help': 'pre loss calculation config JSON file path'},
                   {'name': 'oed_schema_info', 'help': 'Takes a version of OED schema to use in the form "v1.2.3" or a path to an OED schema json'},
                   {'name': 'oed_location_csv', 'flag': '-x', 'is_path': True, 'pre_exist': True, 'help': 'Source location CSV file path'},
                   {'name': 'oed_accounts_csv', 'flag': '-y', 'is_path': True, 'pre_exist': True, 'help': 'Source accounts CSV file path'},
                   {'name': 'oed_info_csv', 'flag': '-i', 'is_path': True, 'pre_exist': True, 'help': 'Reinsurance info. CSV file path'},
                   {'name': 'oed_scope_csv', 'flag': '-s', 'is_path': True, 'pre_exist': True, 'help': 'Reinsurance scope CSV file path'},
                   {'name': 'check_oed', 'type': str2bool, 'const': True, 'nargs': '?', 'default': True, 'help': 'if True check input oed files'},
                   {'name': 'oasis_files_dir', 'flag': '-o', 'is_path': True, 'pre_exist': False,
                    'help': 'Path to the directory in which to generate the Oasis files'},
                   {'name': 'location', 'type': str, 'nargs': '+', 'help': 'Only include these locations (LocNumber values)'},
                   {'name': 'portfolio', 'type': str, 'nargs': '+', 'help': 'Only include these portfolios (PortNumber values)'},
                   {'name': 'account', 'type': str, 'nargs': '+', 'help': 'Only include these accounts (AccNumber values)'},
                   {'name': 'base_df_engine', 'type': str, 'default': 'oasis_data_manager.df_reader.reader.OasisPandasReader',
                    'help': 'The default dataframe reading engine to use when loading files'},
                   {'name': 'exposure_df_engine', 'type': str, 'default': None,
                    'help': 'The dataframe reading engine to use when loading exposure files'},
                   {'name': 'model_df_engine', 'type': str, 'default': None, 'help': 'The dataframe reading engine to use when loading model files'},
                   {'name': 'model_data_dir', 'flag': '-d', 'is_path': True, 'pre_exist': True, 'help': 'Model data directory path'},
                   {'name': 'analysis_settings_json', 'flag': '-a', 'is_path': True, 'pre_exist': True,
                    'help': 'Analysis settings JSON file path'},
                   {'name': 'user_data_dir', 'flag': '-D', 'is_path': True, 'pre_exist': False,
                    'help': 'Directory containing additional model data files which varies between analysis runs'},
                   {'name': 'oed_backend_dtype', 'type': str, 'default': 'pd_dtype',
                    'help': "define what type dtype the oed column will be (pd_dtype or pa_dtype)"},
                   {'name': 'disable_oed_version_update', 'type': str2bool, 'const': True, 'nargs': '?', 'default': False,
                    'help': 'Flag to disable automatic conversion of exposure data to the latest compatible OED version.'},
                   ]

    run_dir_key = 'pre-loss'

    def get_exposure_data_config(self):
        return {
            'location': self.oed_location_csv,
            'account': self.oed_accounts_csv,
            'ri_info': self.oed_info_csv,
            'ri_scope': self.oed_scope_csv,
            'oed_schema_info': self.oed_schema_info if self.oed_schema_info is not None else self.settings.get('oed_version', None),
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
        """Import pre_loss_module and call the run method"""
        exposure_data = get_exposure_data(self, add_internal_col=True)
        kwargs = dict()

        # If given a value for 'oasis_files_dir' then use that directly
        if self.oasis_files_dir:
            input_dir = self.oasis_files_dir
        else:
            input_dir = self.get_default_run_dir()
            pathlib.Path(input_dir).mkdir(parents=True, exist_ok=True)

        kwargs['exposure_data'] = exposure_data
        kwargs['input_dir'] = input_dir
        kwargs['model_data_dir'] = self.model_data_dir
        kwargs['analysis_settings_json'] = self.analysis_settings_json
        kwargs['settings'] = self.settings
        kwargs['user_data_dir'] = self.user_data_dir
        kwargs['logger'] = self.logger

        if self.pre_loss_setting_json:
            with open(self.pre_loss_setting_json) as pre_loss_setting_file:
                kwargs['pre_loss_setting'] = json.load(pre_loss_setting_file)
        else:
            kwargs['pre_loss_setting'] = {}

        _module = get_custom_module(self.pre_loss_module, 'pre loss calculation module path')

        try:
            _class = getattr(_module, self.pre_loss_class_name)
        except AttributeError as e:
            raise OasisException(f"class {self.pre_loss_class_name} "
                                 f"is not defined in module {self.pre_loss_module}") from e.__cause__

        _class_return = _class(**kwargs).run()

        return {
            "class": _class_return
        }
