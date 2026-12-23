__all__ = [
    'GenerateLosses',
    'GenerateLossesDir',
    'GenerateLossesPartial',
    'GenerateLossesOutput',
    'GenerateLossesDeterministic',
    'GenerateLossesDummyModel'
]

import importlib
import inspect
import io
import json
import multiprocessing
import os
import re
import socket

import subprocess
import sys
import warnings
from collections import OrderedDict
from json import JSONDecodeError
from pathlib import Path
from subprocess import CalledProcessError

from oasislmf.pytools.converters.bintocsv.manager import bintocsv
from oasislmf.pytools.converters.csvtobin.manager import csvtobin
from oasislmf.pytools.common.data import building_count_dtype, load_as_ndarray, items_dtype, tiv as tiv_dtype, def_to_type_and_size
from oasislmf.pytools.common.event_stream import NUM_SPECIAL_SIDX, max_emitted_blocks
from oasislmf.pytools.common.input_files import OCCURRENCE_FILE, read_coverage_buildings, write_occurrence_index
import pandas as pd
import numpy as np

from oasis_data_manager.filestore.config import get_storage_from_config_path
from oasis_data_manager.filestore.backends.local import LocalStorage

from ...execution import bash, runner
from ...execution.bash import check_custom_gulcalc_can_read_inputs, resolve_custom_gulcalc_cmd
from ...pytools.common.run_types import RUNTYPE_GROUNDUP_LOSS, RUNTYPE_INSURED_LOSS, RUNTYPE_REINSURANCE_GROSS_LOSS, RUNTYPE_REINSURANCE_LOSS
from ...execution.bin import OPTIONAL_MODEL_SETS, move_bin, prepare_run_directory, prepare_run_inputs
from ...preparation.summaries import generate_summaryxref_files, get_ri_summaryxref_dirs
from ...pytools.fm.financial_structure import create_financial_structure
from ...pytools.fm.manager import run as fmpy_run
from ...pytools.getmodel.common import SECTION_MERGE_DEFAULT, SECTION_MERGE_OPTIONS
from oasislmf.pytools.summary.manager import create_summary_object_file
from ...utils.data import (get_dataframe, get_exposure_data, get_json,
                           get_utctimestamp, merge_dataframes, set_dataframe_column_dtypes,
                           analysis_settings_loader, model_settings_loader)
from ...utils.defaults import (EVE_DEFAULT_SHUFFLE, EVE_STD_SHUFFLE, KERNEL_N_FM_PER_LB,
                               SERVER_DEFAULT_IP, SERVER_DEFAULT_PORT,
                               KERNEL_N_GUL_PER_LB, KERNEL_ALLOC_FM_MAX, KERNEL_ALLOC_GUL_DEFAULT,
                               KERNEL_ALLOC_GUL_MAX, KERNEL_ALLOC_IL_DEFAULT,
                               KERNEL_ALLOC_RI_DEFAULT,
                               KERNEL_MEAN_SAMPLE_IDX, KERNEL_NUM_PROCESSES,
                               KERNEL_STD_DEV_SAMPLE_IDX, KERNEL_TIV_SAMPLE_IDX)
from ...utils.exceptions import OasisException
from ...utils.inputs import str2bool
from ...utils.path import setcwd
from ..base import ComputationStep
from .files import GenerateDummyModelFiles, GenerateDummyOasisFiles
from ...utils.ping import oasis_ping, platform_progress_configured


IL_RULE_0_UNDER_RI = (
    "Allocation rule 0 for insured losses cannot feed reinsurance: it outputs one loss per policy "
    "layer, and the reinsurance scopes need the insured loss of each item. Use an IL allocation rule "
    "of 1, 2 or 3 with reinsurance.")


ORCHESTRATOR_PARAM = {'name': 'orchestrator', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
                      'help': 'Run the kernel with the event-worker orchestrator (a pool of Python workers) instead of the generated '
                              'bash script. Runs it does not support fall back to the bash script with a warning'}
"""The ``orchestrator`` step parameter of the generate-losses steps that run the kernel."""

SUPPLIER_RUNNER_ORCHESTRATOR_WARNING = (
    "%(package)s.supplier_model_runner.%(function)s does not take an 'orchestrator' argument, so the orchestrator is not "
    "used: running the kernel with the bash script instead. To use it, give %(function)s an 'orchestrator' parameter "
    "and pass it on to oasislmf.execution.runner.%(function)s")


# outputs whose processes (pltpy, aalpy, lecpy) read the occurrence file
OCCURRENCE_OUTPUT_SWITCHES = {
    **bash.ORD_PLT_OUTPUT_SWITCHES,
    **bash.ORD_ALT_OUTPUT_SWITCHES,
    **bash.ORD_ALT_MEANONLY_OUTPUT_SWITCHES,
    **bash.ORD_LECCALC,
}


def occurrence_outputs_requested(analysis_settings):
    """Check if any summary requests a PLT, ALT or EPT/PSEPT output, which read the occurrence file.

    Args:
        analysis_settings (dict): the analysis settings

    Returns:
        bool: True if a gul/il/ri/rl summary requests such an output
    """
    return any(bash.ord_enabled(summary, OCCURRENCE_OUTPUT_SWITCHES)
               for key, summaries in analysis_settings.items()
               if key.endswith('_summaries') and isinstance(summaries, list)
               for summary in summaries)


# event_id in events.bin is a fixed-width 4-byte int, regardless of OASIS_INT.
_, event_id_size = def_to_type_and_size('event_id')


class GenerateLossesBase(ComputationStep):
    """Base class for Loss generation functions

    Includes methods useful across all GenerateLoss functions
    intended as a common inherited class
    """

    def _get_output_dir(self):
        """Set the model run directory to '<cwd>/runs/losses-<timestamp>' if not set
        in arguments

        Returns:
            (str) the model run directory, either given or generated
        """
        if not self.model_run_dir:
            utcnow = get_utctimestamp(fmt='%Y%m%d%H%M%S')
            self.model_run_dir = os.path.join(os.getcwd(), 'runs', 'losses-{}'.format(utcnow))
        if not os.path.exists(self.model_run_dir):
            Path(self.model_run_dir).mkdir(parents=True, exist_ok=True)
        return self.model_run_dir

    def _get_model_runner(self):
        """Returns the model runner module, by default this is imported from `oasislmf/execution/runner.py`
        but can be overridden from the conf option `model_package_dir`

        Returns:
            (object) The model runner module, (str) Package Name
        """
        package_name = None
        if self.model_package_dir and os.path.exists(os.path.join(self.model_package_dir, 'supplier_model_runner.py')):
            path, package_name = os.path.split(self.model_package_dir)
            sys.path.append(path)
            return importlib.import_module('{}.supplier_model_runner'.format(package_name)), package_name
        else:
            return runner, package_name

    def _runner_orchestrator(self, model_runner_module, package_name, function_name):
        """Whether to give the ``orchestrator`` option to the model runner's ``function_name``.

        True when the option is on and the runner takes it (``runner_takes_orchestrator``). When it is on and a model's
        own runner does not take it, a warning says that the bash script runs instead, and the runner is called with
        the arguments it gets without the option.

        Args:
            model_runner_module (module): the model runner, from ``_get_model_runner``.
            package_name (str | None): the model package of a supplier runner, for the warning.
            function_name (str): ``run``, ``run_analysis`` or ``run_outputs``.

        Returns:
            bool: pass ``orchestrator=True`` to the runner.
        """
        if not self.orchestrator:
            return False
        if runner_takes_orchestrator(model_runner_module, function_name):
            return True
        self.logger.warning(SUPPLIER_RUNNER_ORCHESTRATOR_WARNING, {'package': package_name, 'function': function_name})
        return False

    def _check_ktool_rules(self):
        """Check the given ktool allocation rules are within valid ranges
        Raises an `OasisException` if a rules is invalid
        """
        rule_ranges = {
            'kernel_alloc_rule_gul': KERNEL_ALLOC_GUL_MAX,
            'kernel_alloc_rule_il': KERNEL_ALLOC_FM_MAX,
            'kernel_alloc_rule_ri': KERNEL_ALLOC_FM_MAX,
            'kernel_event_shuffle': EVE_STD_SHUFFLE,
            # 0: Mersenne-Twister, 1: Latin Hypercube, 2: LH on Philox4x32-7
            'gul_random_generator': 2}

        for rule in rule_ranges:
            rule_val = int(getattr(self, rule))
            if (rule_val < 0) or (rule_val > rule_ranges[rule]):
                raise OasisException(f'Error: {rule}={rule_val} - Not within valid ranges [0..{rule_ranges[rule]}]')

    def _check_packed_inputs_can_be_run(self, analysis_settings):
        """Refuse a packed input set the configured ground-up engine cannot put back together.

        Generation divides a location's TIV by NumberOfBuildings and leaves the buildings to be
        restored in the sample dimension. Two engines cannot do that, and both failures are
        silent-by-default rather than loud:

        * a third-party gulcalc reading items.bin emits one block per item, so every loss comes
          out a factor of NumberOfBuildings too small with no error anywhere;
        * random generators 0 and 1 cannot address a building, so ``check_packing_supported``
          raises mid-run, after generation has already succeeded.

        Generation tries to avoid both by downgrading to ``items``, but it cannot always see
        them: ``_disaggregation_for_this_engine`` infers the binary from analysis settings that
        ``generate-oasis-files`` is not required to be given, and the random generator is a
        loss-step parameter it never sees at all. This is the check that does not depend on
        generation and losses being configured the same way.

        Args:
            analysis_settings (dict): resolved analysis settings for this run.

        Raises:
            OasisException: if the inputs are packed and the engine cannot read them.
        """
        counts = read_coverage_buildings(self.oasis_files_dir)
        if counts.shape[0] == 0 or int(np.abs(counts['n_building']).max()) <= 1:
            return  # nothing packed; every engine is fine

        if int(self.gul_random_generator) != 2:
            raise OasisException(
                f"These inputs are building-packed, which random generator "
                f"{int(self.gul_random_generator)} cannot read: only generator 2 (Philox) can "
                f"address a building. Regenerate with --disaggregation items, or run with "
                f"--gul-random-generator 2."
            )

        check_custom_gulcalc_can_read_inputs(
            self.oasis_files_dir, resolve_custom_gulcalc_cmd(self.model_custom_gulcalc, analysis_settings),
            self.custom_gulcalc_supports_packing)

    def _store_run_settings(self, analysis_settings, target_dir):
        """Writes the analysis settings file to the `target_dir` path"""
        with io.open(os.path.join(target_dir, 'analysis_settings.json'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(analysis_settings, ensure_ascii=False, indent=4))

    def _is_run_settings_stored(self, target_dir):
        """Checks if analysis settings file is under target_dir path"""
        return os.path.isfile(os.path.join(target_dir, 'analysis_settings.json'))

    def _load_stored_run_settings(self, model_run_fp):
        """Use the run settings stored by `GenerateLossesDir`, or run it if they aren't stored yet.

        The chunked workflow runs `GenerateLossesDir` once and each chunk / output step separately.
        Those steps rebuild `self.settings` from the original settings files, so they must take the
        stored ones to see the updates made while preparing the run directory (e.g. `number_of_samples`
        set from `model_default_samples`, outputs disabled for missing IL/RI inputs).
        """
        output_dir = os.path.join(model_run_fp, 'output')
        if self._is_run_settings_stored(output_dir):
            with io.open(os.path.join(output_dir, 'analysis_settings.json'), 'r', encoding='utf-8') as f:
                self.settings = json.load(f)
        else:
            GenerateLossesDir.run(self)

    def _get_num_ri_layers(self, analysis_settings, model_run_fp):
        """Find the number of Reinsurance layers based on `'ri_layers.json'`, returns pos int()"""
        ri_layers = 0
        if analysis_settings.get('ri_output', False) or analysis_settings.get('rl_output', False):
            ri_layers = len(get_json(os.path.join(model_run_fp, 'input', 'ri_layers.json')))
        return ri_layers

    def _get_peril_filter(self, analysis_settings):
        """Check the 'analysis_settings' for user set peril filter, if empty return the MDK peril filter
        option
        """
        user_peril_filter = analysis_settings.get('peril_filter', None)
        peril_filter = list(map(str.upper, user_peril_filter if user_peril_filter else self.peril_filter))
        return peril_filter

    def _print_error_logs(self, run_log_fp, e):
        """Error handling Method: Call if a run error has accursed,
        * prints ktool log files to logger
        * Raises `OasisException`
        """
        bash_trace_fp = os.path.join(run_log_fp, 'bash.log')
        if os.path.isfile(bash_trace_fp):
            with io.open(bash_trace_fp, 'r', encoding='utf-8') as f:
                self.logger.info('\nBASH_TRACE:\n' + "".join(f.readlines()))

        stderror_fp = os.path.join(run_log_fp, 'stderror.err')
        if os.path.isfile(stderror_fp):
            with io.open(stderror_fp, 'r', encoding='utf-8') as f:
                self.logger.info('\nKERNEL_STDERR:\n' + "".join(f.readlines()))

        gul_stderror_fp = os.path.join(run_log_fp, 'gul_stderror.err')
        if os.path.isfile(gul_stderror_fp):
            with io.open(gul_stderror_fp, 'r', encoding='utf-8') as f:
                self.logger.info('\nGUL_STDERR:\n' + "".join(f.readlines()))

        self.logger.info('\nSTDOUT:\n' + e.output.decode('utf-8').strip())
        raise OasisException(
            'Kernel execution error: non-zero exit code or error/warning messages detected in STDERR output.\n'
            'Killing all processes. To disable this automated check run with `--kernel-disable-guard`.\n'
            'Logs stored in: {}'.format(run_log_fp)
        )


def runner_takes_orchestrator(model_runner_module, function_name):
    """True when the model runner's ``function_name`` can be given the ``orchestrator`` option.

    The built-in runner (``oasislmf.execution.runner``) always can, and so can a model's own ``supplier_model_runner``
    for a function it takes unchanged from the built-in runner (``from oasislmf.execution.runner import *``). Any other
    function of a supplier runner can only when it names an ``orchestrator`` parameter. Taken through ``**kwargs``,
    the option could reach a function that does not accept it (``genbash`` raises TypeError), or be dropped without a
    word.

    Args:
        model_runner_module (module): the model runner, from ``_get_model_runner``.
        function_name (str): ``run``, ``run_analysis`` or ``run_outputs``.
    """
    function = getattr(model_runner_module, function_name, None)
    if model_runner_module is runner or function is getattr(runner, function_name):
        return True
    try:
        parameter = inspect.signature(function).parameters.get('orchestrator')
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)


class GenerateLossesDir(GenerateLossesBase):
    """Prepare the loss generation directory

    * converts input `csv` files to kernel binary types
    * links model data to the static directory to the run locations
    * Validates and updates the `analysis_settings.json`
    * Stores the analysis_settings.json in the output directory

    Returns:
        (dict) Updated analysis_settings
    """
    settings_params = [{'name': 'analysis_settings_json', 'loader': analysis_settings_loader, 'user_role': 'user'},
                       {'name': 'model_settings_json', 'loader': model_settings_loader}]

    step_params = [
        # Command line options
        {'name': 'oasis_files_dir', 'flag': '-o', 'is_path': True, 'pre_exist': True,
         'required': True, 'help': 'Path to the directory in which to generate the Oasis files'},
        {'name': 'check_oed', 'type': str2bool, 'const': True, 'nargs': '?', 'default': True, 'help': 'if True check input oed files'},
        {'name': 'analysis_settings_json', 'flag': '-a', 'is_path': True, 'pre_exist': True, 'required': True,
         'help': 'Analysis settings JSON file path'},
        {'name': 'model_storage_json', 'is_path': True, 'pre_exist': True, 'required': False,
         'help': 'Model data storage settings JSON file path'},
        {'name': 'model_settings_json', 'flag': '-M', 'is_path': True, 'pre_exist': False, 'required': False,
         'help': 'Model settings JSON file path'},
        {'name': 'user_data_dir', 'flag': '-D', 'is_path': True, 'pre_exist': False,
         'help': 'Directory containing additional model data files which varies between analysis runs'},
        {'name': 'model_data_dir', 'flag': '-d', 'is_path': True, 'pre_exist': True, 'help': 'Model data directory path'},
        {'name': 'copy_model_data', 'default': False, 'type': str2bool, 'help': 'Copy model data instead of creating symbolic links to it.'},
        {'name': 'model_run_dir', 'flag': '-r', 'is_path': True, 'pre_exist': False, 'help': 'Model run directory path'},
        {'name': 'model_package_dir', 'flag': '-p', 'is_path': True, 'pre_exist': False, 'help': 'Path containing model specific package'},
        {'name': 'kernel_alloc_rule_il', 'default': KERNEL_ALLOC_IL_DEFAULT, 'type': int,
         'help': 'Set the fmcalc allocation rule used in direct insured loss'},
        {'name': 'kernel_alloc_rule_ri', 'default': KERNEL_ALLOC_RI_DEFAULT, 'type': int,
         'help': 'Set the fmcalc allocation rule used in reinsurance'},
        {'name': 'check_missing_inputs', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'Fail an analysis run if IL/RI is requested without the required generated files.'},
        {'name': 'intermediary_csv', 'type': str2bool, 'const': True, 'nargs': '?', 'default': False,
         'help': 'if True, intermediary file will be csv instead of more compress format'},

        # GUL engine selection -- these decide which shared structures are pre-built here, so they
        # must be declared on this step and not only on the sub-steps that generate the run script.
        # The chunked workflow calls this step on its own (`generate_losses_dir`), and an undeclared
        # param is silently dropped, which would pre-build the structures of the engine that is not
        # going to run.
        {'name': 'gulmc', 'default': True, 'type': str2bool, 'const': True, 'nargs': '?', 'help': 'use full Monte Carlo gulcalc python version'},
        {'name': 'model_custom_gulcalc', 'default': None, 'help': 'Custom gulcalc binary name to call in the model losses step'},
        # Needed here as well as in generation: the loss step is where a packed input set meets
        # the binary that has to read it, and the two steps can be configured separately.
        {'name': 'custom_gulcalc_supports_packing', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'Set when a custom gulcalc understands building-packed streams, so packed inputs are not refused'},
        {'name': 'peril_filter', 'default': [], 'nargs': '+', 'help': 'Peril specific run'},
        {'name': 'dynamic_footprint', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?', 'help': 'Dynamic Footprint'},
        {'name': 'base_df_engine', 'default': "oasis_data_manager.df_reader.reader.OasisPandasReader", 'help': 'The engine to use when loading dataframes'},
        {'name': 'model_df_engine', 'default': None,
            'help': 'The engine to use when loading model data dataframes (default: --base-df-engine if not set)'},
    ]

    def _get_storage_manager(self):
        model_storage = get_storage_from_config_path(
            self.model_storage_json,
            os.path.join(self.model_run_dir, "static"),
        )

        # if not local test the connection to remote storage FS
        if not isinstance(model_storage, LocalStorage):
            try:
                model_storage.listdir()
            except Exception as e:
                raise OasisException('Error: Storage Manager connection issue', e)

        return model_storage

    def run(self):
        # need to load from exposure data info or recreate it
        model_run_fp = self._get_output_dir()
        model_storage = self._get_storage_manager()

        oasis_files = set(os.listdir(self.oasis_files_dir))
        il = all(f'{name}.bin' in oasis_files or f'{name}.csv' in oasis_files
                 for name in ['fm_policytc', 'fm_profile', 'fm_programme', 'fm_xref'])

        # A layer can appear in both directories when re-running into an existing run dir
        ri_dirs = list(dict.fromkeys(
            fn
            for fn in os.listdir(self.oasis_files_dir) + os.listdir(self.model_run_dir)
            if re.match(r"RI_\d+$", fn)
        ))
        ril = any(ri_dirs)

        # Check for missing input files and either warn user or raise exception
        il_missing = self.settings.get('il_output', False) and not il
        ri_missing = self.settings.get('ri_output', False) and not ril
        rl_missing = self.settings.get('rl_output', False) and not ril
        if il_missing or ri_missing or rl_missing:
            missing_input_files = "{} are enabled in the analysis_settings without the generated input files. The 'generate-oasis-files' step should be rerun with account/reinsurance files.".format(
                [
                    "IL" * il_missing, "RI" * ri_missing, "RL" * rl_missing
                ]
            )
            if self.check_missing_inputs:
                raise OasisException(missing_input_files)
            else:
                self.logger.warning(missing_input_files)

        ri = self.settings.get('ri_output', False) and ril
        rl = self.settings.get('rl_output', False) and ril
        if (ri or rl) and self.kernel_alloc_rule_il == 0:
            raise OasisException(IL_RULE_0_UNDER_RI)
        self.logger.info('\nPreparing loss Generation (GUL=True, IL={}, RI={}, RL={})'.format(il, ri, rl))

        runtypes = ['gul'] + ['il'] * il + ['ri'] * ri + ['rl'] * rl

        prepare_run_directory(
            model_run_fp,
            self.oasis_files_dir,
            self.model_data_dir,
            self.analysis_settings_json,
            user_data_dir=self.user_data_dir,
            ri=ri or rl,
            copy_model_data=self.copy_model_data,
            model_storage_config_fp=self.model_storage_json,
        )

        exposure_data = get_exposure_data(self, add_internal_col=True)
        location_df = exposure_data.get_subject_at_risk_source().dataframe
        account_df = exposure_data.account.dataframe if exposure_data.account else None
        generate_summaryxref_files(
            location_df,
            account_df,
            model_run_fp,
            self.settings,
            il=il,
            ri=ri,
            rl=rl,
            intermediary_csv=self.intermediary_csv
        )

        if not il:
            self.settings['il_output'] = False
            self.settings['il_summaries'] = []

        if not ri:
            self.settings['ri_output'] = False
            self.settings['ri_summaries'] = []

        if not rl:
            self.settings['rl_output'] = False
            self.settings['rl_summaries'] = []

        if not any(self.settings.get(output) for output in ['gul_output', 'il_output', 'ri_output']):
            raise OasisException(
                'No valid output settings in: {}'.format(self.analysis_settings_json))

        # Load default samples if not set in analysis settings
        # Additional check to avoid 0 samples being interpreted as false
        if not self.settings.get('number_of_samples') and self.settings.get('number_of_samples') != 0:
            if not self.model_settings_json:
                raise OasisException("'number_of_samples' not set in analysis_settings and no model_settings.json file provided for a default value.")

            default_model_samples = self.settings.get('model_default_samples')
            if default_model_samples is None:
                raise OasisException(
                    "'number_of_samples' not set in analysis_settings and no default value 'model_default_samples' found in model_settings file.")

            self.logger.info(f"Loaded samples from model_settings file: 'model_default_samples = {default_model_samples}'")
            self.settings['number_of_samples'] = default_model_samples

        prepare_run_inputs(self.settings, model_run_fp, model_storage, ri=ri or rl)

        input_dir = os.path.join(model_run_fp, 'input')
        occurrence_fp = os.path.join(input_dir, OCCURRENCE_FILE)
        if (occurrence_outputs_requested(self.settings) and os.path.isfile(occurrence_fp)
                and os.path.getsize(occurrence_fp) > 0):
            # an optimisation only: without the index each pltpy/aalpy/lecpy builds its own copy, as before
            self.logger.info(f'Creating occurrence index: {input_dir}')
            try:
                write_occurrence_index(input_dir)
            except (ValueError, RuntimeError, OSError) as e:
                self.logger.warning(f"occurrence index not built, each output process will build its own: {e}")

        for model_set, model_setter in OPTIONAL_MODEL_SETS.items():
            model_set_val = self.settings.get('model_settings', {}).get(model_set)
            if model_set_val:
                model_setter(model_set_val, model_run_fp)

        # Test call to create fmpy files in GenerateLossesDir
        if il:
            il_target_dir = os.path.join(self.model_run_dir, 'input')
            self.logger.info(f'Creating FMPY structures (IL): {il_target_dir}')
            create_financial_structure(self.kernel_alloc_rule_il, il_target_dir)

        if (ri or rl):
            for ri_sub_dir in ri_dirs:
                ri_target_dir = os.path.join(self.model_run_dir, 'input', ri_sub_dir)
                self.logger.info(f'Creating FMPY structures (RI): {ri_target_dir}')
                create_financial_structure(self.kernel_alloc_rule_ri, ri_target_dir)

        gulmc = self.gulmc
        model_custom_gulcalc = self.model_custom_gulcalc
        model_df_engine = self.model_df_engine or self.base_df_engine

        if gulmc and not model_custom_gulcalc:
            from ...pytools.gulmc.structure import create_gulmc_structure
            self.logger.info(f'Creating GULMC shared structures: {model_run_fp}')
            create_gulmc_structure(
                run_dir=model_run_fp,
                ignore_file_type=set(),
                peril_filter=self._get_peril_filter(self.settings),
                dynamic_footprint=self.dynamic_footprint,
                model_df_engine=model_df_engine,
            )

        if not gulmc and not model_custom_gulcalc:
            from ...pytools.getmodel.structure import create_getmodel_structure
            from ...pytools.gul.structure import create_gulpy_structure

            self.logger.info(f'Creating getmodel shared structures: {model_run_fp}')
            create_getmodel_structure(
                run_dir=model_run_fp,
                ignore_file_type=set(),
                peril_filter=self._get_peril_filter(self.settings),
                model_df_engine=model_df_engine,
            )

            self.logger.info(f'Creating gulpy shared structures: {model_run_fp}')
            create_gulpy_structure(
                run_dir=model_run_fp,
                ignore_file_type=set(),
                peril_filter=self._get_peril_filter(self.settings),
            )

        for runtype in [RUNTYPE_GROUNDUP_LOSS, RUNTYPE_INSURED_LOSS, RUNTYPE_REINSURANCE_LOSS, RUNTYPE_REINSURANCE_GROSS_LOSS]:
            if self.settings.get(f'{runtype}_output'):
                summaries = self.settings.get('{}_summaries'.format(runtype), [])
                summary_sets_id = np.sort([summary['id'] for summary in summaries if 'id' in summary])
                if summary_sets_id.shape[0]:
                    # Intermediate RI layers are computed but never summarised, so only the
                    # output levels hold an risummaryxref - unless gross RL output is
                    # requested, which writes one into every layer. Mirrors the argument
                    # generate_summaryxref_files passes, so both resolve the same set.
                    if runtype == RUNTYPE_REINSURANCE_LOSS:
                        summary_dirs = get_ri_summaryxref_dirs(
                            os.path.join(self.model_run_dir, 'input'),
                            self.settings
                        )
                    elif runtype == RUNTYPE_REINSURANCE_GROSS_LOSS:
                        summary_dirs = get_ri_summaryxref_dirs(
                            os.path.join(self.model_run_dir, 'input'),
                            self.settings,
                            all_layers=True
                        )
                    else:
                        summary_dirs = [os.path.join(self.model_run_dir, 'input')]
                    for summary_dir in summary_dirs:
                        self.logger.info(f'Creating summarypy structures {runtype}: {summary_dir}')
                        create_summary_object_file(summary_dir, runtype)

        self._store_run_settings(self.settings, os.path.join(model_run_fp, 'output'))


class GenerateLossesPartial(GenerateLossesDir):
    """Runs a single analysis event chunk"""
    step_params = GenerateLossesDir.step_params + [
        {'name': 'kernel_num_processes', 'flag': '-n', 'type': int, 'default': KERNEL_NUM_PROCESSES,
         'help': 'Number of kernel calculation processes to use'},
        {'name': 'kernel_event_shuffle', 'default': EVE_DEFAULT_SHUFFLE, 'type': int,
         'help': 'Set rule for event shuffling between eve partions, 0 - No shuffle, 1 - round robin (output elts sorted), 2 - Fisher-Yates shuffle, 3 - std::shuffle (previous default in oasislmf<1.14.0) '},
        {'name': 'kernel_alloc_rule_gul', 'default': KERNEL_ALLOC_GUL_DEFAULT, 'type': int, 'help': 'Set the allocation used in gulcalc'},
        {'name': 'kernel_alloc_rule_il', 'default': KERNEL_ALLOC_IL_DEFAULT, 'type': int,
         'help': 'Set the fmcalc allocation rule used in direct insured loss'},
        {'name': 'kernel_alloc_rule_ri', 'default': KERNEL_ALLOC_RI_DEFAULT, 'type': int,
         'help': 'Set the fmcalc allocation rule used in reinsurance'},
        {'name': 'kernel_num_gul_per_lb', 'default': KERNEL_N_GUL_PER_LB, 'type': int,
         'help': 'Number of gul per load balancer (0 means no load balancer)'},
        {'name': 'kernel_num_fm_per_lb', 'default': KERNEL_N_FM_PER_LB, 'type': int,
         'help': 'Number of fm per load balancer (0 means no load balancer)'},
        {'name': 'kernel_disable_guard', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'Disables error handling in the kernel run script (abort on non-zero exitcode or output on stderr)'},
        ORCHESTRATOR_PARAM,
        {'name': 'kernel_fifo_relative', 'default': False, 'type': str2bool, 'const': True,
         'nargs': '?', 'help': 'Create kernel fifo queues under the ./fifo dir'},
        {'name': 'gul_random_generator', 'default': 2, 'type': int,
         'help': 'set the random number generator in gulmc or gulpy (0: Mersenne-Twister, 1: Latin Hypercube, '
                 '2: Latin Hypercube on Philox4x32-7. Default: 2).'},
        {'name': 'gulmc_effective_damageability', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'use the effective damageability to draw loss samples instead of the full Monte Carlo method. Default: False'},
        {'name': 'gulmc_vuln_cache_size', 'default': 200, 'type': int,
         'help': 'Size in MB of the cache for the vulnerability calculations. Default: 200'},
        {'name': 'dynamic_footprint_section_merge', 'default': SECTION_MERGE_DEFAULT, 'choices': list(SECTION_MERGE_OPTIONS),
         'help': 'How a dynamic footprint merges the intensities of an areaperil lying in several sections of one '
                 f'event (gulmc only). Default: {SECTION_MERGE_DEFAULT}'},
        {'name': 'fmpy_low_memory', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'use memory map instead of RAM to store loss array (may decrease performance but reduce RAM usage drastically)'},
        {'name': 'fmpy_sort_output', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?', 'help': 'order fmpy output by item_id'},
        {'name': 'summarypy_low_memory', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'pass -m to summarypy so it writes a .idx side-file (consumed by the legacy ktools leccalc/aalcalc binaries via the parallel .idx tee chain). Python aggregators (lecpy, aalpy, eltpy, pltpy) glob *.bin work files and do not need this flag.'},
        {'name': 'join_summary_info', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
            'help': 'join summary id information to outputcalc csvs'},
        {'name': 'exposure_df_engine', 'default': None,
            'help': 'The engine to use when loading dataframes exposure data (default: same as --base-df-engine)'},

        # New vars for chunked loss generation
        {'name': 'analysis_settings', 'default': None},
        {'name': 'script_fp', 'default': None},
        {'name': 'process_number', 'default': None, 'type': int, 'help': 'Partition number to run, if not set then run all in a single script'},
        {'name': 'max_process_id', 'default': -1, 'type': int, 'help': 'Max number of loss chunks, defaults to `kernel_num_processes` if not set'},
        {'name': 'kernel_fifo_queue_dir', 'default': None, 'is_path': True, 'help': 'Override the path used for fifo processing'},
        {'name': 'resource_monitor_interval', 'default': 1.0, 'type': float,
         'help': 'Polling interval in seconds for the resource monitor that tracks pytools CPU and memory usage (default: 1.0)'},
        {'name': 'disable_resource_report', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'Disable the resource monitor: no resource_monitor.csv files are collected and no resource report is generated'},
    ]

    def run(self):
        GenerateLossesDir._check_ktool_rules(self)
        GenerateLossesDir._check_packed_inputs_can_be_run(self, self.settings)
        model_run_fp = GenerateLossesDir._get_output_dir(self)
        self._load_stored_run_settings(model_run_fp)

        ri_layers = self._get_num_ri_layers(self.settings, model_run_fp)
        model_runner_module, package_name = self._get_model_runner()
        if not self.script_fp:
            script_name = 'run_analysis.sh' if not self.process_number else f'{self.process_number}.run_analysis.sh'
            self.script_fp = os.path.join(os.path.abspath(model_run_fp), script_name)

        if os.path.isfile(self.script_fp):
            os.remove(self.script_fp)

        bash_params = bash.bash_params(
            self.settings,
            number_of_processes=self.kernel_num_processes,
            filename=self.script_fp,
            num_reinsurance_iterations=ri_layers,
            gul_alloc_rule=self.kernel_alloc_rule_gul,
            il_alloc_rule=self.kernel_alloc_rule_il,
            ri_alloc_rule=self.kernel_alloc_rule_ri,
            num_gul_per_lb=self.kernel_num_gul_per_lb,
            num_fm_per_lb=self.kernel_num_fm_per_lb,
            bash_trace=self.verbose,
            stderr_guard=not self.kernel_disable_guard,
            fifo_tmp_dir=not self.kernel_fifo_relative,
            custom_gulcalc_cmd=self.model_custom_gulcalc,
            gulmc=(self.gulmc and not self.model_custom_gulcalc),
            gul_random_generator=self.gul_random_generator,
            gulmc_effective_damageability=self.gulmc_effective_damageability,
            gulmc_vuln_cache_size=self.gulmc_vuln_cache_size,
            section_merge=self.dynamic_footprint_section_merge,
            fmpy_low_memory=self.fmpy_low_memory,
            fmpy_sort_output=self.fmpy_sort_output,
            summarypy_low_memory=self.summarypy_low_memory,
            event_shuffle=self.kernel_event_shuffle,
            process_number=self.process_number,
            max_process_id=self.max_process_id,
            model_run_dir=model_run_fp,
            peril_filter=self._get_peril_filter(self.settings),
            join_summary_info=self.join_summary_info,
            exposure_df_engine=self.exposure_df_engine or self.base_df_engine,
            model_df_engine=self.model_df_engine or self.base_df_engine,
            dynamic_footprint=self.dynamic_footprint,
        )
        # Workaround test -- needs adding into bash_params
        if self.kernel_fifo_queue_dir:
            bash_params['fifo_queue_dir'] = self.kernel_fifo_queue_dir
        bash_params['analysis_pk'] = self.kwargs.get('analysis_pk', None)
        bash_params['resource_monitor_interval'] = self.resource_monitor_interval
        bash_params['disable_resource_report'] = self.disable_resource_report
        if self._runner_orchestrator(model_runner_module, package_name, 'run_analysis'):
            bash_params['orchestrator'] = True

        with setcwd(model_run_fp):
            try:
                if self.process_number:
                    self.logger.info('Generated loss Chunk {} of {} in, {}'.format(
                        bash_params['process_number'],
                        bash_params['max_process_id'],
                        model_run_fp,
                    ))
                else:
                    self.logger.info('All {} Loss chunks generated in {}'.format(bash_params['max_process_id'], model_run_fp))
                oasis_ping({'analysis_pk': bash_params['analysis_pk'], 'events_total': str(os.path.getsize("input/events.bin") // event_id_size)})
                return model_runner_module.run_analysis(**bash_params)
            except CalledProcessError as e:
                log_fp = os.path.join(model_run_fp, 'log', str(bash_params.get('process_number', '')))
                self._print_error_logs(log_fp, e)

        return model_run_fp


class GenerateLossesOutput(GenerateLossesDir):
    """Runs the output reports generation on a set of event chunks"""
    step_params = GenerateLossesDir.step_params + [
        {'name': 'analysis_settings_json', 'flag': '-a', 'is_path': True, 'pre_exist': True, 'required': True,
         'help': 'Analysis settings JSON file path'},
        {'name': 'kernel_num_processes', 'flag': '-n', 'type': int, 'default': KERNEL_NUM_PROCESSES,
         'help': 'Number of kernel calculation processes to use'},
        {'name': 'kernel_disable_guard', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'Disables error handling in the kernel run script (abort on non-zero exitcode or output on stderr)'},
        ORCHESTRATOR_PARAM,
        {'name': 'kernel_fifo_relative', 'default': False, 'type': str2bool, 'const': True,
         'nargs': '?', 'help': 'Create kernel fifo queues under the ./fifo dir'},

        # New vars for chunked loss generation
        {'name': 'analysis_settings', 'default': None},
        {'name': 'script_fp', 'default': None},
        {'name': 'remove_working_file', 'default': False, 'help': 'Delete files in the "work/" dir onces outputs have completed'},
        {'name': 'max_process_id', 'default': -1, 'type': int, 'help': 'Max number of loss chunks, defaults to `kernel_num_processes` if not set'},
        {'name': 'resource_monitor_interval', 'default': 1.0, 'type': float,
         'help': 'Polling interval in seconds for the resource monitor that tracks pytools CPU and memory usage (default: 1.0)'},
        {'name': 'disable_resource_report', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'Disable the resource monitor: no resource_monitor.csv files are collected and no resource report is generated'},
    ]

    def run(self):
        model_run_fp = GenerateLossesDir._get_output_dir(self)
        self._load_stored_run_settings(model_run_fp)

        model_runner_module, package_name = self._get_model_runner()
        ri_layers = self._get_num_ri_layers(self.settings, model_run_fp)

        if not self.script_fp:
            self.script_fp = os.path.join(os.path.abspath(model_run_fp), 'run_outputs.sh')

        if os.path.isfile(self.script_fp):
            os.remove(self.script_fp)

        bash_params = bash.bash_params(
            self.settings,
            number_of_processes=self.kernel_num_processes,
            num_reinsurance_iterations=ri_layers,
            filename=self.script_fp,
            bash_trace=self.verbose,
            stderr_guard=not self.kernel_disable_guard,
            fifo_tmp_dir=not self.kernel_fifo_relative,
            remove_working_files=self.remove_working_file,
            max_process_id=self.max_process_id,
            model_run_dir=model_run_fp,
        )
        bash_params['resource_monitor_interval'] = self.resource_monitor_interval
        bash_params['analysis_pk'] = self.kwargs.get('analysis_pk', None)
        bash_params['disable_resource_report'] = self.disable_resource_report
        if self._runner_orchestrator(model_runner_module, package_name, 'run_outputs'):
            bash_params['orchestrator'] = True
        with setcwd(model_run_fp):
            try:
                self.logger.info('Generating Loss outputs in {}'.format(model_run_fp))
                return model_runner_module.run_outputs(**bash_params)
            except CalledProcessError as e:
                log_fp = os.path.join(model_run_fp, 'log', 'out')
                self._print_error_logs(log_fp, e)
        return model_run_fp


class GenerateLosses(GenerateLossesDir):
    """Runs the GenerateLosses workflow as a single bash script (Default for the MDK)

    Generates losses using the installed kernel framework given Oasis files,
    model analysis settings JSON file, model data and model package data.

    The command line arguments can be supplied in the configuration file
    (``oasislmf.json`` by default or specified with the ``--config`` flag).
    Run ``oasislmf config --help`` for more information.

    The script creates a time-stamped folder in the model run directory and
    sets that as the new model run directory, copies the analysis settings
    JSON file into the run directory and creates the following folder
    structure
    ::

        |-- analysis_settings.json
        |-- fifo
        |-- input
            |-- RI_1
        |-- output
        |-- ri_layers.json
        |-- run_kernel.sh
        |-- static
        `-- work

    Depending on the OS type the model data is symlinked (Linux, Darwin) or
    copied (Cygwin, Windows) into the ``static`` subfolder. The input files
    are kept in the ``input`` subfolder and the losses are generated as CSV
    files in the ``output`` subfolder.
    """
    step_params = GenerateLossesDir.step_params + [
        {'name': 'kernel_num_processes', 'flag': '-n', 'type': int, 'default': KERNEL_NUM_PROCESSES,
         'help': 'Number of kernel calculation processes to use'},
        {'name': 'kernel_event_shuffle', 'default': EVE_DEFAULT_SHUFFLE, 'type': int,
         'help': 'Set rule for event shuffling between eve partions, 0 - No shuffle, 1 - round robin (output elts sorted), 2 - Fisher-Yates shuffle, 3 - std::shuffle (previous default in oasislmf<1.14.0) '},
        {'name': 'kernel_alloc_rule_gul', 'default': KERNEL_ALLOC_GUL_DEFAULT, 'type': int, 'help': 'Set the allocation used in gulcalc'},
        {'name': 'kernel_alloc_rule_il', 'default': KERNEL_ALLOC_IL_DEFAULT, 'type': int,
         'help': 'Set the fmcalc allocation rule used in direct insured loss'},
        {'name': 'kernel_alloc_rule_ri', 'default': KERNEL_ALLOC_RI_DEFAULT, 'type': int,
         'help': 'Set the fmcalc allocation rule used in reinsurance'},
        {'name': 'kernel_num_gul_per_lb', 'default': KERNEL_N_GUL_PER_LB, 'type': int,
         'help': 'Number of gul per load balancer (0 means no load balancer)'},
        {'name': 'kernel_num_fm_per_lb', 'default': KERNEL_N_FM_PER_LB, 'type': int,
         'help': 'Number of fm per load balancer (0 means no load balancer)'},
        {'name': 'kernel_disable_guard', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'Disables error handling in the kernel run script (abort on non-zero exitcode or output on stderr)'},
        ORCHESTRATOR_PARAM,
        {'name': 'kernel_fifo_relative', 'default': False, 'type': str2bool, 'const': True,
         'nargs': '?', 'help': 'Create kernel fifo queues under the ./fifo dir'},
        {'name': 'gul_random_generator', 'default': 2, 'type': int,
         'help': 'set the random number generator in gulmc or gulpy (0: Mersenne-Twister, 1: Latin Hypercube, '
                 '2: Latin Hypercube on Philox4x32-7. Default: 2).'},
        {'name': 'gulmc_effective_damageability', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'use the effective damageability to draw loss samples instead of the full Monte Carlo method. Default: False'},
        {'name': 'gulmc_vuln_cache_size', 'default': 200, 'type': int,
         'help': 'Size in MB of the cache for the vulnerability calculations. Default: 200'},
        {'name': 'dynamic_footprint_section_merge', 'default': SECTION_MERGE_DEFAULT, 'choices': list(SECTION_MERGE_OPTIONS),
         'help': 'How a dynamic footprint merges the intensities of an areaperil lying in several sections of one '
                 f'event (gulmc only). Default: {SECTION_MERGE_DEFAULT}'},
        {'name': 'fmpy_low_memory', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'use memory map instead of RAM to store loss array (may decrease performance but reduce RAM usage drastically)'},
        {'name': 'fmpy_sort_output', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?', 'help': 'order fmpy output by item_id'},
        {'name': 'summarypy_low_memory', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'pass -m to summarypy so it writes a .idx side-file (consumed by the legacy ktools leccalc/aalcalc binaries via the parallel .idx tee chain). Python aggregators (lecpy, aalpy, eltpy, pltpy) glob *.bin work files and do not need this flag.'},
        {'name': 'model_py_server', 'default': False, 'type': str2bool, 'help': 'running the data server for modelpy'},
        {'name': 'join_summary_info', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
            'help': 'join summary id information to outputcalc csvs'},
        {'name': 'model_custom_gulcalc_log_start', 'default': None, 'help': 'Log message produced when custom gulcalc binary process starts'},
        {'name': 'model_custom_gulcalc_log_finish', 'default': None, 'help': 'Log message produced when custom gulcalc binary process ends'},
        {'name': 'exposure_df_engine', 'default': None,
            'help': 'The engine to use when loading exposure data dataframes (default: --base-df-engine if not set)'},
        {'name': 'socket_server_ip', 'default': False, 'help': 'IP to use for progress updates. Sets env variable "OASIS_SOCKET_SERVER_IP."'},
        {'name': 'socket_server_port', 'default': False, 'help': 'Port to use for progress updates. Sets env variable "OASIS_SOCKET_SERVER_PORT".'},
        {'name': 'resource_monitor_interval', 'default': 1.0, 'type': float,
         'help': 'Polling interval in seconds for the resource monitor that tracks pytools CPU and memory usage (default: 1.0)'},
        {'name': 'disable_resource_report', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'Disable the resource monitor: no resource_monitor.csv files are collected and no resource report is generated'},
    ]

    def run(self):
        # prep losses run dir / Setup
        GenerateLossesDir._check_ktool_rules(self)
        GenerateLossesDir._check_packed_inputs_can_be_run(self, self.settings)
        model_run_fp = GenerateLossesDir._get_output_dir(self)
        GenerateLossesDir.run(self)
        script_fp = os.path.join(os.path.abspath(model_run_fp), 'run_kernel.sh')
        ri_layers = self._get_num_ri_layers(self.settings, model_run_fp)
        model_runner_module, package_name = self._get_model_runner()
        orchestrator = self._runner_orchestrator(model_runner_module, package_name, 'run')
        if self.kwargs.get("socket_server_ip"):
            os.environ['OASIS_SOCKET_SERVER_IP'] = self.kwargs['socket_server_ip']
        if self.kwargs.get("socket_server_port"):
            os.environ['OASIS_SOCKET_SERVER_PORT'] = self.kwargs['socket_server_port']

        # setup for progress updates

        with setcwd(model_run_fp):
            socket_server_size = None
            socket_server_port = None
            if 'analysis_pk' in self.kwargs and not platform_progress_configured():
                self.logger.info("Set `OASIS_WEBSOCKET_URL`/`OASIS_WEBSOCKET_PORT` or `OASIS_ANALYSIS_STATUS_URL` "
                                 "environment variables for run progress updates")
            elif 'analysis_pk' in self.kwargs:
                oasis_ping({"analysis_pk": self.kwargs["analysis_pk"], 'events_total': str(os.path.getsize("input/events.bin") // event_id_size)})
            else:
                socket_server_size = os.path.getsize("input/events.bin") // event_id_size
                socket_host = os.environ.get('OASIS_SOCKET_SERVER_IP', SERVER_DEFAULT_IP)
                socket_preferred_port = int(os.environ.get('OASIS_SOCKET_SERVER_PORT', SERVER_DEFAULT_PORT))
                socket_server_port = self._find_available_port(socket_host, socket_preferred_port)
            try:
                try:
                    run_args = dict(
                        number_of_processes=self.kernel_num_processes,
                        filename=script_fp,
                        num_reinsurance_iterations=ri_layers,
                        set_alloc_rule_gul=self.kernel_alloc_rule_gul,
                        set_alloc_rule_il=self.kernel_alloc_rule_il,
                        set_alloc_rule_ri=self.kernel_alloc_rule_ri,
                        num_gul_per_lb=self.kernel_num_gul_per_lb,
                        num_fm_per_lb=self.kernel_num_fm_per_lb,
                        run_debug=self.verbose,
                        stderr_guard=not self.kernel_disable_guard,
                        fifo_tmp_dir=not self.kernel_fifo_relative,
                        custom_gulcalc_cmd=self.model_custom_gulcalc,
                        custom_gulcalc_log_start=self.model_custom_gulcalc_log_start,
                        custom_gulcalc_log_finish=self.model_custom_gulcalc_log_finish,
                        custom_gulcalc_supports_packing=self.custom_gulcalc_supports_packing,
                        gulmc=(self.gulmc and not self.model_custom_gulcalc),
                        gul_random_generator=self.gul_random_generator,
                        gulmc_effective_damageability=self.gulmc_effective_damageability,
                        gulmc_vuln_cache_size=self.gulmc_vuln_cache_size,
                        section_merge=self.dynamic_footprint_section_merge,
                        fmpy_low_memory=self.fmpy_low_memory,
                        fmpy_sort_output=self.fmpy_sort_output,
                        summarypy_low_memory=self.summarypy_low_memory,
                        event_shuffle=self.kernel_event_shuffle,
                        model_py_server=self.model_py_server,
                        peril_filter=self._get_peril_filter(self.settings),
                        join_summary_info=self.join_summary_info,
                        model_df_engine=self.model_df_engine or self.base_df_engine,
                        dynamic_footprint=self.dynamic_footprint,
                        analysis_pk=self.kwargs.get('analysis_pk', None),
                        socket_server_size=socket_server_size,
                        socket_server_port=socket_server_port,
                        resource_monitor_interval=self.resource_monitor_interval,
                        disable_resource_report=self.disable_resource_report,
                        log_level=self.logger.getEffectiveLevel(),
                    )
                    if orchestrator:
                        run_args['orchestrator'] = True
                    model_runner_module.run(self.settings, **run_args)
                except TypeError:
                    # A runner given `orchestrator` takes it by name, so it is not an old runner: this TypeError is the run's own.
                    if orchestrator:
                        raise
                    warnings.warn(
                        f"{package_name}.supplier_model_runner doesn't accept new runner arguments, please add **kwargs to the run function signature")
                    run_args = dict(
                        number_of_processes=self.kernel_num_processes,
                        filename=script_fp,
                        num_reinsurance_iterations=ri_layers,
                        set_alloc_rule_gul=self.kernel_alloc_rule_gul,
                        set_alloc_rule_il=self.kernel_alloc_rule_il,
                        set_alloc_rule_ri=self.kernel_alloc_rule_ri,
                        run_debug=self.verbose,
                        stderr_guard=not self.kernel_disable_guard,
                        fifo_tmp_dir=not self.kernel_fifo_relative,
                        custom_gulcalc_cmd=self.model_custom_gulcalc,
                        gul_legacy_stream=False,
                    )
                    model_runner_module.run(self.settings, **run_args)

            except CalledProcessError as e:
                bash_trace_fp = os.path.join(model_run_fp, 'log', 'bash.log')
                if os.path.isfile(bash_trace_fp):
                    with io.open(bash_trace_fp, 'r', encoding='utf-8') as f:
                        self.logger.info('\nBASH_TRACE:\n' + "".join(f.readlines()))

                stderror_fp = os.path.join(model_run_fp, 'log', 'stderror.err')
                if os.path.isfile(stderror_fp):
                    with io.open(stderror_fp, 'r', encoding='utf-8') as f:
                        self.logger.info('\nKERNEL_STDERR:\n' + "".join(f.readlines()))

                gul_stderror_fp = os.path.join(model_run_fp, 'log', 'gul_stderror.err')
                if os.path.isfile(gul_stderror_fp):
                    with io.open(gul_stderror_fp, 'r', encoding='utf-8') as f:
                        self.logger.info('\nGUL_STDERR:\n' + "".join(f.readlines()))

                self.logger.info('\nSTDOUT:\n' + e.output.decode('utf-8').strip())

                if hasattr(model_runner_module, 'rerun'):
                    model_runner_module.rerun()

                raise OasisException(
                    'Kernel execution error: non-zero exit code or error/warning messages detected in STDERR output.\n'
                    'Killing all processes. To disable this automated check run with `--kernel-disable-guard`.\n'
                    'Logs stored in: {}/log'.format(model_run_fp)
                )
        self.logger.info('Losses generated in {}'.format(model_run_fp))
        return model_run_fp

    def _find_available_port(self, host, preferred_port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, preferred_port))
                return preferred_port
            except OSError:
                s.bind((host, 0))
                name = s.getsockname()[1]
                self.logger.warning(f"Port {preferred_port} unavailable: using port {name}")
                return name


def _item_packed_buildings(items, files_dir):
    """The signed building count for each item, from ``coverage_buildings`` if the run has one.

    Args:
        items (pandas.DataFrame): the items frame, carrying ``coverage_id``.
        files_dir (str): directory the coverage_buildings file lives in.

    Returns:
        numpy.array[int32]: per item, the signed count -- negative where the buildings are kept
            separate and so emitted as their own blocks, 1 everywhere packing is not in use.
    """
    counts = read_coverage_buildings(files_dir)
    if counts.shape[0] == 0:
        return np.ones(len(items), dtype=building_count_dtype)
    # coverage_id is the dense 1..N that read_coverage_buildings validates, so index directly
    by_coverage = np.ones(int(counts['coverage_id'].max()) + 1, dtype=building_count_dtype)
    by_coverage[counts['coverage_id']] = counts['n_building']
    return by_coverage[items['coverage_id'].to_numpy()]


def _expand_packed_items(items, gulcalc_sidxs, sample_size):
    """Cross items with the sample indices, giving a kept-separate item one block per building.

    The returned frame carries both ``local_sidx`` (what the loss factor is keyed on, the same for
    every building) and ``sidx`` (what goes on the wire). Rows come out ordered by stream sidx
    within an item, which is the order the loss stream requires and the order
    ``pytools.gul.manager.write_losses`` produces by writing specials from the last building down
    and samples from the first building up.

    Args:
        items (pandas.DataFrame): items with ``item_id``, ``tiv`` and signed ``packed_buildings``.
        gulcalc_sidxs (list[int]): the per-building sample indices, specials first.
        sample_size (int): the logical sample size S, the stride ``encode_sidx`` packs on.

    Returns:
        pandas.DataFrame: ``event_id``, ``item_id``, ``building``, ``local_sidx``, ``sidx``, ``tiv``.
    """
    n_signed = items['packed_buildings'].to_numpy()
    # A positive count above 1 is summed at source: one block carrying the whole location, so its
    # per-building tiv is scaled back up rather than replicated.
    tiv = np.where(n_signed > 1, items['tiv'].to_numpy() * n_signed, items['tiv'].to_numpy())
    blocks = np.where(n_signed < 0, -n_signed, 1)

    rows = pd.DataFrame({'item_id': items['item_id'].to_numpy(), 'tiv': tiv, 'blocks': blocks})
    rows = rows.loc[rows.index.repeat(rows['blocks'])]
    rows['building'] = rows.groupby(level=0).cumcount() + 1
    rows = rows.drop(columns=['blocks']).reset_index(drop=True)

    guls = rows.join(pd.DataFrame({'local_sidx': gulcalc_sidxs}, dtype='int64'),
                     how='cross').assign(event_id=1)
    guls['sidx'] = _encode_sidx(guls['building'].to_numpy(), guls['local_sidx'].to_numpy(),
                                sample_size)
    if (blocks > 1).any():
        # Only a packed item needs reordering; leaving an unpacked run's rows exactly as they were
        # keeps raw_guls.csv byte-identical to what it has always been.
        guls = guls.sort_values(['event_id', 'item_id', 'sidx'], kind='stable').reset_index(drop=True)
    return guls


def _encode_sidx(building, local_sidx, sample_size):
    """Vectorised ``pytools.common.event_stream.encode_sidx``; see it for the encoding."""
    return np.where(local_sidx > 0,
                    (building - 1) * sample_size + local_sidx,
                    local_sidx - (building - 1) * NUM_SPECIAL_SIDX)


class GenerateLossesDeterministic(ComputationStep):
    step_params = [
        {'name': 'oasis_files_dir', 'is_path': True, 'pre_exist': True},
        {'name': 'output_dir', 'default': None},
        {'name': 'include_loss_factor', 'default': True},
        {'name': 'loss_factor', 'default': [1.0]},
        {'name': 'net_ri', 'default': False},
        {'name': 'kernel_alloc_rule_il', 'default': KERNEL_ALLOC_IL_DEFAULT},
        {'name': 'kernel_alloc_rule_ri', 'default': KERNEL_ALLOC_RI_DEFAULT},
        {'name': 'fmpy_low_memory', 'default': False},
        {'name': 'fmpy_sort_output', 'default': False},
        {'name': 'il_stream_type', 'default': 2},
    ]

    def run(self):

        losses = OrderedDict({'gul': None, 'il': None, 'ri': None})
        output_dir = self.output_dir or self.oasis_files_dir

        oasis_files = set(os.listdir(self.oasis_files_dir))
        ri = any(re.match(r'RI_\d+$', fn) for fn in oasis_files)
        if ri and self.kernel_alloc_rule_il == 0:
            raise OasisException(IL_RULE_0_UNDER_RI)

        # Move pre-built binary files to output directory
        move_bin(self.oasis_files_dir, output_dir)

        # Generate an items and coverages dataframe and set column types (important!!)
        cov_df = pd.DataFrame(load_as_ndarray(self.output_dir, 'coverages', np.dtype(
            [tiv_dtype[0:2]]), must_exist=True)).reset_index(names="coverage_id")
        cov_df["coverage_id"] += 1
        items = merge_dataframes(
            pd.DataFrame(load_as_ndarray(self.output_dir, 'items', items_dtype, must_exist=True)),
            cov_df,
            on=['coverage_id'], how='left'
        )

        dtypes = {t: ('uint32' if t != 'tiv' else 'float32') for t in items.columns}
        items = set_dataframe_column_dtypes(items, dtypes)
        items['count'] = items['coverage_id'].map(items['coverage_id'].value_counts())

        items['tiv'] = items['tiv'] / items['count']
        items.drop(columns=['count'], inplace=True)

        # Building packing: coverages.bin already holds the PER-BUILDING tiv (generation divides
        # the location's by NumberOfBuildings), so the deterministic stream has to put the
        # buildings back the way gulmc does -- see write_losses in pytools/gul/manager.py. A
        # kept-separate coverage (negative count) emits one block per building at building-shifted
        # sidx; one summed at source (positive count) stays a single block carrying them all.
        # Without this a packed input set would understate every loss by the building count.
        # Read from output_dir: move_bin above has already relocated the binaries there.
        items['packed_buildings'] = _item_packed_buildings(items, output_dir)
        # Change order of stream depending on rule type
        #   Stream_type 1
        #     event_id, item_id, sidx, loss
        #     1,1,-1,0
        #     1,1,-2,0
        #     1,1,-3,10000
        #     1,1,1,10000
        #
        #   Stream_type 2
        #     event_id, item_id, sidx, loss
        #     1,1,-3,10000
        #     1,1,-2,0
        #     1,1,-1,0
        #     1,1,1,10000
        if self.il_stream_type == 2:
            gulcalc_sidxs = \
                [KERNEL_TIV_SAMPLE_IDX, KERNEL_STD_DEV_SAMPLE_IDX, KERNEL_MEAN_SAMPLE_IDX] + \
                list(range(1, len(self.loss_factor) + 1))
        elif self.il_stream_type == 1:
            gulcalc_sidxs = \
                [KERNEL_MEAN_SAMPLE_IDX, KERNEL_STD_DEV_SAMPLE_IDX, KERNEL_TIV_SAMPLE_IDX] + \
                list(range(1, len(self.loss_factor) + 1))
        else:
            raise OasisException("Unknown il stream type: {}".format(self.il_stream_type))

        # Set damage percentages corresponing to the special indexes.
        # We don't care about mean and std_dev, but
        # TIV needs to be set correctly.
        special_loss_factors = {
            KERNEL_MEAN_SAMPLE_IDX: 0.,
            KERNEL_STD_DEV_SAMPLE_IDX: 0.,
            KERNEL_TIV_SAMPLE_IDX: 1.
        }

        loss_factor_map = {**special_loss_factors, **{i + 1: val for i, val in enumerate(self.loss_factor)}}

        packed_blocks = max_emitted_blocks(items['packed_buildings'].to_numpy())
        if packed_blocks > 1 and self.il_stream_type != 2:
            # Type 1 writes its specials descending, so a packed item's blocks would not come out
            # ordered; gulmc only ever emits packed streams as type 2.
            raise OasisException(
                "building-packed inputs need il_stream_type 2, got {}".format(self.il_stream_type))

        # the loss stream's own field types, so the CSV carries exactly what csvtobin will store
        gul_stream_dtypes = {name: def_to_type_and_size(name)[0] for name in ('event_id', 'item_id', 'sidx', 'loss')}
        guls = _expand_packed_items(items, gulcalc_sidxs, len(self.loss_factor))
        guls['loss'] = guls['local_sidx'].map(loss_factor_map) * guls['tiv']
        guls_stream = guls.astype(gul_stream_dtypes)[list(gul_stream_dtypes)]
        guls_fp = os.path.join(output_dir, "raw_guls.csv")
        guls_bin_fp = os.path.join(output_dir, "guls.bin")
        guls_stream.to_csv(guls_fp, index=False)

        if packed_blocks > 1:
            # Fold the building blocks back onto their item for everything downstream: reporting
            # joins GUL rows to the summary map by item_id, and a packed item has one summary row
            # however many buildings it carries, so leaving them expanded multiplies the losses it
            # is joined to. raw_guls.csv above keeps the per-building detail.
            guls = (guls.groupby(['event_id', 'item_id', 'local_sidx'], as_index=False)['loss'].sum()
                        .rename(columns={'local_sidx': 'sidx'}))
        guls = guls.astype(gul_stream_dtypes)[list(gul_stream_dtypes)]

        # il_stream_type = 2 if self.fmpy else 1
        ils_bin_fp = os.path.join(output_dir, "ils.bin")
        ils_fp = os.path.join(output_dir, 'raw_ils.csv')

        # Create IL fmpy financial structures
        create_financial_structure(self.kernel_alloc_rule_il, output_dir)

        try:
            csvtobin(guls_fp, guls_bin_fp, "gul", stream_type=self.il_stream_type,
                     max_sample_index=len(self.loss_factor), packed=packed_blocks > 1)
            fmpy_run(
                create_financial_structure_files=False,
                allocation_rule=self.kernel_alloc_rule_il,
                static_path=output_dir,
                files_in=[guls_bin_fp],
                files_out=[ils_bin_fp],
                low_memory=self.fmpy_low_memory,
                sort_output=self.fmpy_sort_output,
                net_loss=None,
                storage_method='sparse',
            )
            bintocsv(ils_bin_fp, ils_fp, "fm")
        except Exception as e:
            raise OasisException("Exception raised in 'generate_deterministic_losses'", e)

        guls.drop(guls[guls['sidx'] < 1].index, inplace=True)
        guls.reset_index(drop=True, inplace=True)
        if self.include_loss_factor:
            guls['loss_factor_idx'] = (guls['sidx'] - 1).astype(int)
        guls.drop('sidx', axis=1, inplace=True)
        guls = guls[(guls[['loss']] != 0).any(axis=1)]

        losses['gul'] = guls

        ils = get_dataframe(src_fp=ils_fp, lowercase_cols=False)
        ils.drop(ils[ils['sidx'] < 0].index, inplace=True)
        ils.reset_index(drop=True, inplace=True)
        if self.include_loss_factor:
            ils['loss_factor_idx'] = (ils['sidx'] - 1).astype(int)
        ils.drop('sidx', axis=1, inplace=True)
        ils = ils[(ils[['loss']] != 0).any(axis=1)]
        losses['il'] = ils

        if ri:
            try:
                [fn for fn in os.listdir(self.oasis_files_dir) if fn == 'ri_layers.json'][0]
            except IndexError:
                raise OasisException(
                    'No RI layers JSON file "ri_layers.json " found in the '
                    'input directory despite presence of RI input files'
                )
            else:
                try:
                    with io.open(os.path.join(self.oasis_files_dir, 'ri_layers.json'), 'r', encoding='utf-8') as f:
                        ri_layers = len(json.load(f))
                except (IOError, JSONDecodeError, OSError, TypeError) as e:
                    raise OasisException('Error trying to read the RI layers file: {}'.format(e))
                else:
                    def run_ri_layer(layer):
                        layer_inputs_fp = os.path.join(output_dir, 'RI_{}'.format(layer))
                        # Create RI fmpy financial structures
                        create_financial_structure(self.kernel_alloc_rule_ri, layer_inputs_fp)

                        ri_layer_bin_fp = os.path.join(output_dir, f"ri{layer}.bin")
                        ri_layer_fp = os.path.join(output_dir, 'ri{}.csv'.format(layer))
                        if layer == 1:
                            ri_input_fp = ils_bin_fp
                        else:
                            ri_input_fp = os.path.join(output_dir, f'ri{layer - 1}.bin')

                        try:
                            fmpy_run(
                                create_financial_structure_files=False,
                                allocation_rule=self.kernel_alloc_rule_ri,
                                static_path=layer_inputs_fp,
                                files_in=[ri_input_fp],
                                files_out=[ri_layer_bin_fp],
                                low_memory=self.fmpy_low_memory,
                                sort_output=self.fmpy_sort_output,
                                net_loss='',
                                storage_method='sparse',
                            )
                            bintocsv(ri_layer_bin_fp, ri_layer_fp, "fm")
                        except Exception as e:
                            raise OasisException(
                                f"Exception raised in 'generate_deterministic_losses' "
                                f"while calculating reinsurance layer {layer}", e
                            )
                        rils = get_dataframe(src_fp=ri_layer_fp, lowercase_cols=False)
                        rils.drop(rils[rils['sidx'] < 0].index, inplace=True)
                        if self.include_loss_factor:
                            rils['loss_factor_idx'] = (rils['sidx'] - 1).astype(int)

                        rils.drop('sidx', axis=1, inplace=True)
                        rils.reset_index(drop=True, inplace=True)
                        rils = rils[(rils[['loss']] != 0).any(axis=1)]

                        return rils

                    for i in range(1, ri_layers + 1):
                        losses['ri'] = run_ri_layer(i)

        return losses


class GenerateLossesDummyModel(GenerateDummyOasisFiles):
    settings_params = [{'name': 'analysis_settings_json', 'loader': analysis_settings_loader, 'user_role': 'user'}]

    step_params = [
        {'name': 'analysis_settings_json', 'flag': '-z', 'is_path': True, 'pre_exist': True, 'required': True,
         'help': 'Analysis settings JSON file path'},
        {'name': 'kernel_num_processes', 'flag': '-n', 'type': int, 'default': KERNEL_NUM_PROCESSES,
         'required': False, 'help': 'Number of kernel calculation processes to use'},
        {'name': 'kernel_alloc_rule_gul', 'type': int, 'default': KERNEL_ALLOC_GUL_DEFAULT,
         'required': False, 'help': 'Set the allocation rule used in gulcalc'},
        {'name': 'kernel_alloc_rule_il', 'type': int, 'default': KERNEL_ALLOC_IL_DEFAULT,
         'required': False, 'help': 'Set the fmcalc allocation rule used in direct insured loss'}
    ]
    chained_commands = [GenerateDummyModelFiles, GenerateDummyOasisFiles]

    def _validate_input_arguments(self):
        super()._validate_input_arguments()
        alloc_ranges = {
            'kernel_alloc_rule_gul': KERNEL_ALLOC_GUL_MAX,
            'kernel_alloc_rule_il': KERNEL_ALLOC_FM_MAX
        }
        for rule in alloc_ranges:
            alloc_val = getattr(self, rule)
            if alloc_val < 0 or alloc_val > alloc_ranges[rule]:
                raise OasisException(f'Error: {rule}={alloc_val} - Not within valid range [0..{alloc_ranges[rule]}]')

    def _validate_analysis_settings(self):
        # RI output is unsupported
        if self.settings.get('ri_output'):
            warnings.warn('Generating reinsurance losses with dummy model not currently supported. Ignoring ri_output in analysis settings JSON.')
            self.settings['ri_output'] = False

        # No loc or acc files so grouping losses based on OED fields is
        # unsupported
        # No generation of return periods file so currently unsupported
        loss_types = [False, False]
        loss_params = [
            {
                'loss': 'GUL', 'output': 'gul_output',
                'summary': 'gul_summaries', 'num_summaries': 0
            }, {
                'loss': 'IL', 'output': 'il_output',
                'summary': 'il_summaries', 'num_summaries': 0
            }
        ]
        for idx, param in enumerate(loss_params):
            if self.settings.get(param['output']):
                param['num_summaries'] = len(self.settings[param['summary']])
                self.settings[param['summary']][:] = [x for x in self.settings[param['summary']] if not x.get('oed_fields')]
                num_dropped_summaries = param['num_summaries'] - len(self.settings[param['summary']])
                if num_dropped_summaries == param['num_summaries']:
                    warnings.warn(
                        f'Grouping losses based on OED fields is unsupported. No valid {param["loss"]} output. Please change {param["loss"]} settings in analysis settings JSON.')
                    self.settings[param['output']] = False
                elif num_dropped_summaries > 0:
                    warnings.warn(
                        f'Grouping losses based on OED fields is unsupported. {num_dropped_summaries} groups ignored in {param["loss"]} output.')
                if param['num_summaries'] > 1:  # Get first summary only
                    self.settings[param['summary']] = [self.settings[param['summary']][0]]
                if self.settings[param['output']]:
                    # We should only have one summary now
                    self.settings[param['summary']][0]['id'] = 1
                    ord_output = self.settings[param['summary']][0].get('ord_output', {})
                    if ord_output.get('return_period_file'):
                        warnings.warn('Return period file is not generated. Please use "return_periods" field in analysis settings JSON.')
                        ord_output['return_period_file'] = False
                    loss_types[idx] = True
        (self.gul, self.il) = loss_types

        # Check for valid outputs
        if not any([self.gul, self.il]):
            raise OasisException('No valid output settings. Please check analysis settings JSON.')
        if not self.gul:
            raise OasisException('Valid GUL output required. Please check analysis settings JSON.')

        # Determine whether random number file will exist
        if self.settings.get('model_settings').get('use_random_number_file'):
            if self.num_randoms == 0:
                warnings.warn('Ignoring use random number file option in analysis settings JSON as no random number file will be generated.')
                self.settings['model_settings']['use_random_number_file'] = False

    def _prepare_run_directory(self):
        super()._prepare_run_directory()
        self.output_dir = os.path.join(self.target_dir, 'output')
        self.work_dir = os.path.join(self.target_dir, 'work')
        directories = [
            self.output_dir, self.work_dir
        ]
        for directory in directories:
            if not os.path.exists(directory):
                Path(directory).mkdir(parents=True, exist_ok=True)

        # Write new analysis_settings.json to target directory
        analysis_settings_fp = os.path.join(
            self.target_dir, 'input', 'analysis_settings.json'
        )
        with open(analysis_settings_fp, 'w') as f:
            json.dump(self.settings, f, indent=4, ensure_ascii=False)

    def _write_summary_info_files(self):
        summary_info_df = pd.DataFrame(
            {'summary_id': [1], '_not_set_': ['All-Risks']}
        )
        summary_info_fp = [
            os.path.join(self.output_dir, 'gul_S1_summary-info.csv'),
            os.path.join(self.output_dir, 'il_S1_summary-info.csv')
        ]
        for fp, loss_type in zip(summary_info_fp, [self.gul, self.il]):
            if loss_type:
                summary_info_df.to_csv(
                    path_or_buf=fp, encoding='utf-8', index=False
                )

    def run(self):
        self.logger.info('\nProcessing arguments - Creating Model & Test Oasis Files')

        self._validate_input_arguments()
        self._validate_analysis_settings()
        self._create_target_directory(label='losses')
        self._prepare_run_directory()
        self._get_model_file_objects()
        self._get_gul_file_objects()

        self.il = False
        if self.settings.get('il_output'):
            self.il = True
            self._get_fm_file_objects()
        else:
            self.fm_files = []

        output_files = self.model_files + self.gul_files + self.fm_files
        for output_file in output_files:
            output_file.write_file()

        if self.il:
            create_financial_structure(self.kernel_alloc_rule_il, self.input_dir)

        self.logger.info(f'\nGenerating losses (GUL=True, IL={self.il})')

        self._write_summary_info_files()
        if self.kernel_num_processes == KERNEL_NUM_PROCESSES:
            self.kernel_num_processes = multiprocessing.cpu_count()
        script_fp = os.path.join(self.target_dir, 'run_kernel.sh')
        bash.genbash(
            max_process_id=self.kernel_num_processes,
            analysis_settings=self.settings,
            gul_alloc_rule=self.kernel_alloc_rule_gul,
            il_alloc_rule=self.kernel_alloc_rule_il,
            filename=script_fp
        )
        bash_trace = subprocess.check_output(['bash', script_fp])
        self.logger.info(bash_trace.decode('utf-8'))
        runner._ensure_pytool_logs_complete(os.path.join(self.target_dir, 'log'))

        self.logger.info(f'\nDummy Model run completed successfully in {self.target_dir}')
