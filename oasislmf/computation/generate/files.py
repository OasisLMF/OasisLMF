__all__ = [
    'GenerateFiles',
    'GenerateDummyModelFiles',
    'GenerateDummyOasisFiles',
    'compute_ri_inuring_priority_output_levels',
    'no_keys_error_message',
]

import io
import json
import os
from pathlib import Path
from typing import List
import pandas as pd

from oasislmf.computation.base import DISAGGREGATION_HELP, ComputationStep
from oasislmf.computation.data.dummy_model.generate import (AmplificationsFile,
                                                            CorrelationsFile,
                                                            CoveragesFile,
                                                            DamageBinDictFile,
                                                            EventsFile,
                                                            FMPolicyTCFile,
                                                            FMProfileFile,
                                                            FMProgrammeFile,
                                                            FMSummaryMapFile,
                                                            FMSummaryXrefFile,
                                                            FMXrefFile,
                                                            FootprintBinFile,
                                                            GULSummaryMapFile,
                                                            GULSummaryXrefFile,
                                                            ItemsFile,
                                                            LossFactorsFile,
                                                            OccurrenceFile,
                                                            RandomFile,
                                                            VulnerabilityFile)
from oasislmf.computation.generate.keys import GenerateKeys
from oasislmf.preparation.correlations import map_data, get_coverage_dependency_settings
from oasislmf.preparation.dir_inputs import (create_target_directory,
                                             prepare_input_files_directory)
from oasislmf.preparation.gul_inputs import (build_correlations_frame,
                                             get_gul_input_items,
                                             process_group_id_cols,
                                             write_gul_input_files)
from oasislmf.preparation.il_inputs import (get_il_input_items,
                                            get_oed_hierarchy,
                                            validate_account_location_references)
from oasislmf.preparation.reinsurance_layer import write_files_for_reinsurance
from oasislmf.preparation.summaries import (get_summary_mapping,
                                            merge_oed_to_mapping,
                                            write_exposure_summary,
                                            write_mapping_file,
                                            write_summary_levels)
from oasislmf.utils.data import (establish_correlations, get_dataframe, resolve_disaggregation,
                                 get_exposure_data, get_json, get_utctimestamp,
                                 prepare_account_df,
                                 prepare_reinsurance_df, validate_analysis_oed_fields, validate_vulnerability_replacements,
                                 analysis_settings_loader, model_settings_loader)

from oasislmf.utils.defaults import (DISAGGREGATION_ITEMS, DISAGGREGATION_MODES, DISAGGREGATION_SAMPLES,
                                     DAMAGE_GROUP_ID_COLS,
                                     HAZARD_GROUP_ID_COLS,
                                     OASIS_FILES_PREFIXES, WRITE_CHUNKSIZE,
                                     get_default_accounts_profile,
                                     get_default_exposure_profile,
                                     get_default_fm_aggregation_profile)
from oasislmf.utils.exceptions import OasisException, OasisExceptionNoKeys
from oasislmf.execution.bash import PACKING_SUPPORT_DOC_HINT, resolve_custom_gulcalc_cmd
from oasislmf.utils.inputs import str2bool


def compute_ri_inuring_priority_output_levels(ri_layers):
    """Return a dict mapping each OED InuringPriority to its RI output level.

    The output level for a given InuringPriority is the highest-indexed RI layer
    that belongs to that priority (i.e. the last layer written for it).
    """
    mapping = {}
    for layer_idx, layer_info in ri_layers.items():
        ip = layer_info['inuring_priority']
        idx = int(layer_idx)
        if ip not in mapping or idx > mapping[ip]:
            mapping[ip] = idx
    return mapping


def no_keys_error_message(keys_fp, keys_errors_fp=None):
    """Error message for a keys file with no successful lookup results.

    Names the keys errors file that was actually written. When its path isn't known, it is
    assumed to sit next to the keys file with the same format (e.g. `keys-errors.parquet`
    for `keys.parquet`).
    """
    path_label = 'File path'
    if not keys_errors_fp and keys_fp:
        ext = os.path.splitext(keys_fp)[1] or '.csv'
        keys_errors_fp = os.path.join(os.path.dirname(keys_fp), f'keys-errors{ext}')
        path_label = 'Expected at'  # assumed location: the file may not exist
    errors_name = os.path.basename(keys_errors_fp) if keys_errors_fp else 'keys-errors'
    return ('No successful lookup results found in the keys file - '
            f'Check the `{errors_name}` file for details. \n {path_label}: {keys_errors_fp or "Missing"}')


class GenerateFiles(ComputationStep):
    """Generates the standard Oasis GUL input files + optionally the IL/FM input
    files and the RI input files.
    """
    settings_params = [{'name': 'analysis_settings_json', 'loader': analysis_settings_loader, 'user_role': 'user'},
                       {'name': 'model_settings_json', 'loader': model_settings_loader}]

    step_params = [
        # Command line options
        {'name': 'oasis_files_dir', 'flag': '-o', 'is_path': True, 'pre_exist': False,
         'help': 'Path to the directory in which to generate the Oasis files'},
        {'name': 'keys_data_path', 'flag': '-z', 'is_path': True, 'pre_exist': True, 'help': 'Pre-generated keys CSV file path'},
        {'name': 'analysis_settings_json', 'flag': '-a', 'is_path': True, 'pre_exist': True, 'required': False,
         'help': 'Analysis settings JSON file path'},
        {'name': 'keys_errors_path', 'is_path': True, 'pre_exist': True, 'help': 'Pre-generated keys errors CSV file path'},
        {'name': 'profile_loc_json', 'is_path': True, 'pre_exist': True, 'help': 'Source (OED) exposure profile JSON path'},
        {'name': 'profile_acc_json', 'flag': '-b', 'is_path': True, 'pre_exist': True, 'help': 'Source (OED) accounts profile JSON path'},
        {'name': 'profile_fm_agg_json', 'is_path': True, 'pre_exist': True, 'help': 'FM (OED) aggregation profile path'},
        {'name': 'oed_schema_info', 'help': 'Takes a version of OED schema to use in the form "v1.2.3" or a path to an OED schema json'},
        {'name': 'currency_conversion_json', 'is_path': True, 'pre_exist': True, 'help': 'settings to perform currency conversion of oed files'},
        {'name': 'reporting_currency', 'help': 'currency to use in the results reported'},
        {'name': 'oed_location_csv', 'flag': '-x', 'is_path': True, 'pre_exist': True, 'help': 'Source location CSV file path'},
        {'name': 'oed_accounts_csv', 'flag': '-y', 'is_path': True, 'pre_exist': True, 'help': 'Source accounts CSV file path'},
        {'name': 'oed_info_csv', 'flag': '-i', 'is_path': True, 'pre_exist': True, 'help': 'Reinsurance info. CSV file path'},
        {'name': 'oed_scope_csv', 'flag': '-s', 'is_path': True, 'pre_exist': True, 'help': 'Reinsurance scope CSV file path'},
        {'name': 'check_oed', 'type': str2bool, 'const': True, 'nargs': '?', 'default': True, 'help': 'if True check input oed files'},
        {'name': 'intermediary_csv', 'type': str2bool, 'const': True, 'nargs': '?', 'default': False,
         'help': 'if True, intermediary file will be csv instead of more compress format'},
        {'name': 'disable_summarise_exposure', 'flag': '-S', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'Disables creation of an exposure summary report'},
        {'name': 'damage_group_id_cols', 'flag': '-G', 'nargs': '+', 'help': 'Columns from loc file to set group_id', 'default': DAMAGE_GROUP_ID_COLS},
        {'name': 'hazard_group_id_cols', 'flag': '-H', 'nargs': '+', 'help': 'Columns from loc file to set hazard_group_id', 'default': HAZARD_GROUP_ID_COLS},
        # The 'samples' default is applied in run(), not here. Every route into this step -- the CLI, an
        # MDK config, computation_settings, the platform worker -- fills unset parameters with their
        # defaults, so a default here would always beat an explicit do_disaggregation.
        {'name': 'disaggregation', 'type': str, 'default': None, 'choices': DISAGGREGATION_MODES,
         'help': DISAGGREGATION_HELP + " Defaults to 'samples'."},
        {'name': 'custom_gulcalc_supports_packing', 'type': str2bool, 'const': True, 'nargs': '?', 'default': False,
         'help': "set when this model's custom gulcalc understands building-packed streams. Without it a "
                 "complex model is generated with --disaggregation items instead of samples, because a gulcalc "
                 "that ignores the packing would understate every loss by the building count. A model normally "
                 "declares this once, in model_settings.json under computation_settings.boolean_parameters."},
        {'name': 'model_custom_gulcalc', 'default': None,
         'help': 'Custom gulcalc binary name. Declared here too so generation can tell a complex model from the '
                 'built-in pipeline when choosing how to represent buildings.'},
        {'name': 'model_package_dir', 'is_path': True, 'pre_exist': False,
         'help': 'Path containing model specific package. Declared here too because its supplier_model_runner.py '
                 'can choose its own gulcalc, which generation must know about when choosing how to represent buildings.'},
        {'name': 'do_disaggregation', 'type': str2bool, 'const': True, 'nargs': '?', 'default': None,
         'help': "DEPRECATED, and ignored when --disaggregation is given. Use --disaggregation items to split a location's "
                 "buildings into separate items."},

        # Manager only options (pass data directy instead of filepaths)
        {'name': 'lookup_config'},
        {'name': 'lookup_complex_config'},
        {'name': 'write_ri_tree', 'default': False},
        {'name': 'write_chunksize', 'type': int, 'default': WRITE_CHUNKSIZE},
        {'name': 'oasis_files_prefixes', 'default': OASIS_FILES_PREFIXES},
        {'name': 'profile_loc', 'default': get_default_exposure_profile()},
        {'name': 'profile_acc', 'default': get_default_accounts_profile()},
        {'name': 'profile_fm_agg', 'default': get_default_fm_aggregation_profile()},
        {'name': 'location', 'type': str, 'nargs': '+', 'help': 'Only include these locations (LocNumber values)'},
        {'name': 'portfolio', 'type': str, 'nargs': '+', 'help': 'Only include these portfolios (PortNumber values)'},
        {'name': 'account', 'type': str, 'nargs': '+', 'help': 'Only include these accounts (AccNumber values)'},
        {'name': 'base_df_engine', 'type': str, 'default': 'oasis_data_manager.df_reader.reader.OasisPandasReader',
         'help': 'The default dataframe reading engine to use when loading files'},
        {'name': 'exposure_df_engine', 'type': str, 'default': None,
         'help': 'The dataframe reading engine to use when loading exposure files'},
        {'name': 'oed_backend_dtype', 'type': str, 'default': 'pd_dtype',
         'help': "define what type dtype the oed column will be (pd_dtype or pa_dtype)"},
        {'name': 'disable_oed_version_update', 'type': str2bool, 'const': True, 'nargs': '?', 'default': False,
         'help': 'Flag to disable automatic conversion of exposure data to the latest compatible OED version.'},
    ]

    chained_commands = [
        GenerateKeys
    ]

    def _get_output_dir(self):
        if self.oasis_files_dir:
            return self.oasis_files_dir
        utcnow = get_utctimestamp(fmt='%Y%m%d%H%M%S')
        return os.path.join(os.getcwd(), 'runs', 'files-{}'.format(utcnow))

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

    def _disaggregation_for_this_engine(self, disaggregation):
        """Fall back from 'samples' to 'items' for a complex model that has not declared support.

        Packing divides a location's TIV by NumberOfBuildings and leaves the buildings to be put
        back by the ground-up tool, which multiplexes them into the sample dimension. gulpy and
        gulmc do that; a third-party gulcalc reading items.bin knows nothing about it, emits one
        block per item, and every loss comes out a factor of NumberOfBuildings too small -- with
        no error anywhere. So a complex model is generated unpacked unless it says otherwise.

        Downgraded rather than refused: 'samples' is now the default, so refusing would break
        every complex model on upgrade for a choice the user did not make. A model that handles
        packing sets custom_gulcalc_supports_packing, normally once in its own model_settings.json
        under computation_settings.boolean_parameters.

        This check is best-effort and deliberately not the only one. The binary is inferred from
        ``model_supplier_id``/``model_name_id``, which exist only when generation is given
        analysis settings; ``generate-oasis-files`` without them infers ``None_None_gulcalc``,
        finds nothing, and packs. The loss step re-checks against the engine actually configured
        there -- see ``GenerateLossesDir._check_packed_inputs_can_be_run``.

        Args:
            disaggregation (str): the resolved mode.

        Returns:
            str: the mode to generate with.
        """
        if disaggregation != DISAGGREGATION_SAMPLES or self.custom_gulcalc_supports_packing:
            return disaggregation

        # Frequently not configured at all: a model that sets none of gulmc/gulpy/modelpy is
        # picked up by probing PATH, so testing model_custom_gulcalc alone misses the usual case.
        try:
            custom_gulcalc_cmd = resolve_custom_gulcalc_cmd(self.model_custom_gulcalc, self.settings)
        except OasisException:
            # Explicitly configured but not on PATH. That still answers the question being asked
            # -- this IS a complex model -- and generation has no business failing over a binary
            # only the loss step runs, which a machine that merely prepares inputs need not have.
            custom_gulcalc_cmd = self.model_custom_gulcalc
        # A supplier_model_runner.py can pass its own gulcalc to the runner, under a name no
        # setting gives, so a model that ships one is taken to be a complex model.
        if not custom_gulcalc_cmd and self.model_package_dir and os.path.isfile(
                os.path.join(self.model_package_dir, 'supplier_model_runner.py')):
            custom_gulcalc_cmd = f"chosen by {os.path.join(self.model_package_dir, 'supplier_model_runner.py')}"
        if not custom_gulcalc_cmd:
            return disaggregation

        self.logger.warning(
            f"disaggregation='{DISAGGREGATION_SAMPLES}' is not applied to this run: it uses the custom gulcalc "
            f"'{custom_gulcalc_cmd}', which has not declared that it understands building-packed streams. "
            f"Packing would leave it to put the buildings back, and a gulcalc that does not would understate "
            f"every loss by NumberOfBuildings. Generating with '{DISAGGREGATION_ITEMS}' instead. Set "
            f"custom_gulcalc_supports_packing if this gulcalc does handle them. {PACKING_SUPPORT_DOC_HINT}"
        )
        return DISAGGREGATION_ITEMS

    def run(self):
        self.logger.info('\nProcessing arguments - Creating Oasis Files')

        if not (self.keys_data_path or self.lookup_config_json or (self.lookup_data_dir and self.model_version_csv and self.lookup_module_path)):
            raise OasisException(
                'No pre-generated keys file provided, and no lookup assets '
                'provided to generate a keys file - if you do not have a '
                'pre-generated keys file then lookup assets must be provided - '
                'for a built-in lookup the lookup config. JSON file path must '
                'be provided, or for custom lookups the keys data path + model '
                'version file path + lookup package path must be provided'
            )
        self.oasis_files_dir = self._get_output_dir()
        disaggregation = self._disaggregation_for_this_engine(
            resolve_disaggregation(self.disaggregation, self.do_disaggregation, default=DISAGGREGATION_SAMPLES))

        exposure_data = get_exposure_data(self, add_internal_col=True)
        self.kwargs['exposure_data'] = exposure_data
        oed_compression = 'csv' if self.intermediary_csv else 'parquet'

        il = bool(exposure_data.account)
        ri = exposure_data.ri_info and exposure_data.ri_scope and il
        self.logger.info('\nGenerating Oasis files (GUL=True, IL={}, RIL={})'.format(il, ri))
        summarise_exposure = not self.disable_summarise_exposure

        validate_vulnerability_replacements(self.analysis_settings_json)

        # Prepare the target directory and copy the source files, profiles and
        # model version into it
        target_dir = prepare_input_files_directory(
            target_dir=self.oasis_files_dir,
            exposure_data=exposure_data,
            exposure_profile_fp=self.profile_loc_json,
            keys_fp=self.keys_data_path,
            keys_errors_fp=self.keys_errors_path,
            lookup_config_fp=self.lookup_config_json,
            model_version_fp=self.model_version_csv,
            complex_lookup_config_fp=self.lookup_complex_config_json,
            accounts_profile_fp=self.profile_acc_json,
            fm_aggregation_profile_fp=self.profile_fm_agg_json,
            oed_compression=oed_compression
        )
        # Get the profiles defining the exposure and accounts files, ID related
        # terms in these files, and FM aggregation hierarchy
        location_profile = get_json(src_fp=self.profile_loc_json) if self.profile_loc_json else self.profile_loc
        accounts_profile = get_json(src_fp=self.profile_acc_json) if self.profile_acc_json else self.profile_acc
        oed_hierarchy = get_oed_hierarchy(location_profile, accounts_profile)

        fm_aggregation_profile = get_json(src_fp=self.profile_fm_agg_json) if self.profile_fm_agg_json else self.profile_fm_agg

        # force fm_agg level keys to type int:
        if any(isinstance(lvl, str) for lvl in fm_aggregation_profile.keys()):
            fm_aggregation_profile = {int(k): v for k, v in fm_aggregation_profile.items()}

        if self.reporting_currency:
            exposure_data.reporting_currency = self.reporting_currency
            exposure_data.save(target_dir, version_name=self.reporting_currency, compression=oed_compression, save_config=True)

        location_df = exposure_data.get_subject_at_risk_source().dataframe

        if il:
            exposure_data.account.dataframe = prepare_account_df(exposure_data.account.dataframe)
            account_df = exposure_data.account.dataframe
            # Validate location/account referential integrity now, before the (potentially very
            # long) keys lookup stage, so a bad portfolio fails fast instead of after hours of work.
            # exposure_data.location can be None (e.g. cyber, marine - no location file), in which
            # case there's nothing to validate against accounts.
            true_location_df = exposure_data.location.dataframe if exposure_data.location is not None else None
            validate_account_location_references(true_location_df, exposure_data.account.dataframe)
        else:
            account_df = None

        # Validate Analysis settings oed_fields against location and account files (ignores non OED column names)
        for summary_type in ["gul", "il", "ri"]:
            valid_fields, _ = validate_analysis_oed_fields(self.analysis_settings_json, exposure_data, summary_type)
            all_cols = set(location_df.columns)
            if account_df is not None:
                all_cols |= set(account_df.columns)
            missing_fields = valid_fields.difference(all_cols)
            if missing_fields:
                raise OasisException(
                    f"Invalid \"oed_fields\" found in {summary_type}_summaries, not in input files: {missing_fields}"
                )

        # If a pre-generated keys file path has not been provided,
        # then it is asssumed some model lookup assets have been provided, so
        # as to allow the lookup to be instantiated and called to generated
        # the keys file.
        _keys_fp = _keys_errors_fp = None
        if not self.keys_data_path:
            gen_key_res = GenerateKeys(**self.kwargs).run()
            _keys_fp = gen_key_res[0]  # _keys_fp is returned as the first element
            if len(gen_key_res) == 4:
                _keys_errors_fp = gen_key_res[2]  # if present, keys_errors_fp is returned as the third element
        else:
            _keys_fp = os.path.join(target_dir, os.path.basename(self.keys_data_path))
            if self.keys_errors_path:
                _keys_errors_fp = os.path.join(target_dir, os.path.basename(self.keys_errors_path))

        # Load keys file  **** WARNING - REFACTOR THIS ****
        dtypes = {
            'locid': 'int64',
            'perilid': 'category',
            'coveragetypeid': 'uint8',
            'areaperilid': 'uint64',
            'vulnerabilityid': 'uint32',
            'modeldata': 'str',
            # kept as written: a blank among ints would otherwise turn 3 into 3.0, and one
            # value may list several sections ('3001;3002')
            'section_id': 'str',
        }
        missing_keys_msg = no_keys_error_message(_keys_fp, _keys_errors_fp)
        try:
            keys_df = get_dataframe(
                src_fp=_keys_fp,
                col_dtypes=dtypes,
                empty_data_error_msg=missing_keys_msg,
                memory_map=True
            )
        except OasisException as e:
            if missing_keys_msg in str(e):
                raise OasisExceptionNoKeys(missing_keys_msg, e) from e
            raise
        # ************************************************

        # check that all loc_ids have been returned from keys lookup
        try:
            keys_errors_df = get_dataframe(src_fp=_keys_errors_fp, memory_map=True)
        except OasisException:
            # Assume empty file on read error.
            keys_errors_df = pd.DataFrame(columns=['locid'])

        returned_locid = set(keys_errors_df['locid']).union(set(keys_df['locid']))

        missing_ids = set(location_df['loc_id']).difference(returned_locid)
        if len(missing_ids) > 0:
            raise OasisException(f'Lookup error: missing "loc_id" values from keys return: {list(missing_ids)}')

        # If not in det. loss gen. scenario, write exposure summary file. Done before the GUL inputs
        # so that it uses the keys already in memory, and the keys errors can be freed after it.
        if summarise_exposure:
            write_exposure_summary(
                target_dir,
                location_df,
                exposure_profile=location_profile,
                additional_fields=(self.settings.get('model_settings', {})
                                   .get('summary_report_fields', [])),
                intermediary_csv=self.intermediary_csv,
                keys_df=keys_df,
                keys_errors_df=keys_errors_df,
            )
        del keys_errors_df

        # Columns from loc file to assign group_id
        model_damage_group_fields = []
        model_hazard_group_fields = []

        # If analysis settings file contains correlation settings, they will overwrite the ones in model settings
        correlations_analysis_settings = self.settings.get('model_settings', {}).get('correlation_settings', None)

        model_settings = self.settings
        if correlations_analysis_settings is not None:
            model_settings['correlation_settings'] = correlations_analysis_settings
        correlations = establish_correlations(model_settings=model_settings)
        try:
            model_damage_group_fields = model_settings["data_settings"].get("damage_group_fields")
        except (KeyError, AttributeError, OasisException) as e:
            self.logger.warning(f'WARNING: Failed to load "damage_group_fields", file: {self.model_settings_json}, error: {e}')
        try:
            model_hazard_group_fields = model_settings["data_settings"].get("hazard_group_fields")
        except (KeyError, AttributeError, OasisException) as e:
            self.logger.warning(f'WARNING: Failed to load "hazard_group_fields", file: {self.model_settings_json}, error: {e}')

        # The model settings' group columns apply unless the parameter was set to something other
        # than its default. Compared against the default rather than checked for presence in
        # self.kwargs, because the platform worker passes every parameter with its default filled
        # in -- a presence check made the model settings unreachable there.
        if model_damage_group_fields and list(self.damage_group_id_cols) == DAMAGE_GROUP_ID_COLS:
            damage_group_id_cols = model_damage_group_fields
        else:
            damage_group_id_cols = list(self.damage_group_id_cols)

        if model_hazard_group_fields and list(self.hazard_group_id_cols) == HAZARD_GROUP_ID_COLS:
            hazard_group_id_cols = model_hazard_group_fields
        else:
            hazard_group_id_cols = list(self.hazard_group_id_cols)

        damage_group_id_cols: List[str] = process_group_id_cols(group_id_cols=damage_group_id_cols,
                                                                exposure_df_columns=location_df,
                                                                has_correlation_groups=correlations)
        hazard_group_id_cols: List[str] = process_group_id_cols(group_id_cols=hazard_group_id_cols,
                                                                exposure_df_columns=location_df,
                                                                has_correlation_groups=correlations)
        gul_inputs_df = get_gul_input_items(
            location_df,
            keys_df,
            peril_correlation_group_df=map_data(data=model_settings, logger=self.logger),
            correlations=correlations,
            exposure_profile=location_profile,
            damage_group_id_cols=damage_group_id_cols,
            hazard_group_id_cols=hazard_group_id_cols,
            disaggregation=disaggregation,
            coverage_dependency_settings=get_coverage_dependency_settings(data=model_settings)
        )

        # If exposure summary set, write valid columns for summary levels to file
        if summarise_exposure:
            write_summary_levels(location_df, account_df, exposure_data, target_dir)

        # Write the GUL input files
        files_prefixes = self.oasis_files_prefixes

        gul_input_files = write_gul_input_files(
            gul_inputs_df,
            target_dir,
            correlations_df=build_correlations_frame(gul_inputs_df),
            output_dir=self._get_output_dir(),
            oasis_files_prefixes=files_prefixes['gul'],
            chunksize=self.write_chunksize,
            intermediary_csv=self.intermediary_csv
        )
        gul_summary_mapping = get_summary_mapping(gul_inputs_df, oed_hierarchy)
        write_mapping_file(gul_summary_mapping, target_dir, intermediary_csv=self.intermediary_csv)
        del gul_summary_mapping
        # If no source accounts file path has been provided assume that IL
        # input files, and therefore also RI input files, are not needed
        if not il:
            # Write `summary_map.csv` for GUL only
            self.logger.info('\nOasis files generated: {}'.format(json.dumps(gul_input_files, indent=4)))
            return gul_input_files

        # Get the IL input items and Write the IL/FM input files
        il_inputs_df, il_input_files = get_il_input_items(
            gul_inputs_df=gul_inputs_df,
            exposure_data=exposure_data,
            exposure_profile=location_profile,
            accounts_profile=accounts_profile,
            fm_aggregation_profile=fm_aggregation_profile,
            disaggregation=disaggregation,
            target_dir=target_dir,
            oasis_files_prefixes=files_prefixes['il'],
            chunksize=self.write_chunksize,
            logger=self.logger,
            intermediary_csv=self.intermediary_csv
        )

        fm_summary_mapping = get_summary_mapping(il_inputs_df, oed_hierarchy, is_fm_summary=True)
        write_mapping_file(fm_summary_mapping, target_dir, is_fm_summary=True, intermediary_csv=self.intermediary_csv)

        # Combine the GUL and IL input file paths into a single dict (for convenience)
        oasis_files = {**gul_input_files, **il_input_files}

        # If no RI input file paths (info. and scope) have been provided then
        # no RI input files are needed, just return the GUL and IL Oasis files
        if not ri:
            self.logger.info('\nOasis files generated: {}'.format(json.dumps(oasis_files, indent=4)))
            return oasis_files

        exposure_data.ri_info.dataframe, exposure_data.ri_scope.dataframe = prepare_reinsurance_df(exposure_data.ri_info.dataframe,
                                                                                                   exposure_data.ri_scope.dataframe)

        # Write the RI input files, and write the returned RI layer info. as a
        # file, which can be reused by the model runner (in the model execution
        # stage) to set the number of RI iterations
        # location_df is the subject at risk source: the account file when there is no location
        # file (e.g. cyber), so RI also works for account only portfolios
        fm_summary_mapping['loc_id'] = fm_summary_mapping['loc_id'].astype(location_df['loc_id'].dtype)
        xref_descriptions_df = merge_oed_to_mapping(
            fm_summary_mapping,
            location_df.drop_duplicates(subset='loc_id'),
            ['loc_id'], {'LocGroup': '', 'ReinsTag': '', 'CountryCode': ''})
        xref_descriptions_df[['PortNumber', 'AccNumber', 'PolNumber']] = xref_descriptions_df[['PortNumber', 'AccNumber', 'PolNumber']].astype(str)
        xref_descriptions_df = merge_oed_to_mapping(
            xref_descriptions_df,
            exposure_data.account.dataframe,
            ['PortNumber', 'AccNumber', 'PolNumber'],
            {
                'CedantName': '',
                'ProducerName': '',
                'LOB': '',
                'PolInceptionDate': '',
                'PolExpiryDate': '',
            }
        )
        if 'LocNumber' not in xref_descriptions_df.columns:
            # no location file: the RI levels still expect a LocNumber column
            xref_descriptions_df['LocNumber'] = ''
        xref_descriptions_df = xref_descriptions_df.sort_values(by='agg_id', kind='stable')

        del fm_summary_mapping
        self.kwargs['oed_info_csv'] = exposure_data.ri_info

        ri_layers = write_files_for_reinsurance(
            exposure_data.ri_info.dataframe,
            exposure_data.ri_scope.dataframe,
            xref_descriptions_df,
            target_dir,
            oasis_files['fm_xref'],
            self.intermediary_csv,
            self.logger
        )

        with io.open(os.path.join(target_dir, 'ri_layers.json'), 'w', encoding='utf-8') as f:
            f.write(json.dumps(ri_layers, ensure_ascii=False, indent=4))
            oasis_files['ri_layers'] = os.path.abspath(f.name)
            for layer, layer_info in ri_layers.items():
                oasis_files['RI_{}'.format(layer)] = layer_info['directory']

        inuring_priority_to_output_level = compute_ri_inuring_priority_output_levels(ri_layers)

        ri_priority_map_fp = os.path.join(target_dir, 'ri_inuring_priority_output_levels.json')
        with io.open(ri_priority_map_fp, 'w', encoding='utf-8') as f:
            f.write(json.dumps(inuring_priority_to_output_level, ensure_ascii=False, indent=4))
        oasis_files['ri_inuring_priority_output_levels'] = os.path.abspath(ri_priority_map_fp)

        self.logger.info('\nOasis files generated: {}'.format(json.dumps(oasis_files, indent=4)))

        return oasis_files


class GenerateDummyModelFiles(ComputationStep):
    """Generates dummy model files."""

    # Command line options
    step_params = [
        {'name': 'target_dir', 'flag': '-o', 'is_path': True, 'pre_exist': False,
         'help': 'Path to the directory in which to generate the Model files'},
        {'name': 'num_vulnerabilities', 'flag': '-v', 'required': True, 'type': int, 'help': 'Number of vulnerabilities'},
        {'name': 'num_intensity_bins', 'flag': '-i', 'required': True, 'type': int, 'help': 'Number of intensity bins'},
        {'name': 'num_damage_bins', 'flag': '-d', 'required': True, 'type': int, 'help': 'Number of damage bins'},
        {'name': 'vulnerability_sparseness', 'flag': '-s', 'required': False, 'type': float, 'default': 1.0,
         'help': 'Percentage of bins normalised to range [0,1] impacted for a vulnerability at an intensity level'},
        {'name': 'num_events', 'flag': '-e', 'required': True, 'type': int, 'help': 'Number of events'},
        {'name': 'num_areaperils', 'flag': '-a', 'required': True, 'type': int, 'help': 'Number of areaperils'},
        {'name': 'areaperils_per_event', 'flag': '-A', 'required': False, 'type': int, 'default': None,
         'help': 'Number of areaperils impacted per event'},
        {'name': 'intensity_sparseness', 'flag': '-S', 'required': False, 'type': float, 'default': 1.0,
         'help': 'Percentage of bins normalised to range [0,1] impacted for an event and areaperil'},
        {'name': 'no_intensity_uncertainty', 'flag': '-u', 'required': False,
         'default': False, 'action': 'store_true', 'help': 'No intensity uncertainty flag'},
        {'name': 'num_periods', 'flag': '-p', 'required': True, 'type': int, 'help': 'Number of periods'},
        {'name': 'periods_per_event_mean', 'flag': '-P', 'required': False, 'type': int, 'default': 1,
         'help': 'Mean of truncated normal distribution sampled to determine number of periods per event'},
        {'name': 'periods_per_event_stddev', 'flag': '-Q', 'required': False, 'type': float, 'default': 0.0,
         'help': 'Standard deviation of truncated normal distribution sampled to determine number of periods per event'},
        {'name': 'num_amplifications', 'flag': '-m', 'required': False, 'type': int, 'default': 0, 'help': 'Number of amplifications'},
        {'name': 'min_pla_factor', 'flag': '-f', 'required': False, 'type': float, 'default': 0.875,
         'help': 'Minimum Post Loss Amplification Factor'},
        {'name': 'max_pla_factor', 'flag': '-F', 'required': False, 'type': float, 'default': 1.5,
         'help': 'Maximum Post Loss Amplification Factor'},
        {'name': 'num_randoms', 'flag': '-r', 'required': False, 'type': int, 'default': 0, 'help': 'Number of random numbers'},
        {'name': 'random_seed', 'flag': '-R', 'required': False, 'type': int, 'default': -
         1, 'help': 'Random seed (-1 for 1234 (default), 0 for current system time'}
    ]

    def _validate_input_arguments(self):
        if self.vulnerability_sparseness > 1.0 or self.vulnerability_sparseness < 0.0:
            raise OasisException('Invalid value for --vulnerability-sparseness')
        if self.intensity_sparseness > 1.0 or self.intensity_sparseness < 0.0:
            raise OasisException('Invalid value for --intensity-sparseness')
        if not self.areaperils_per_event:
            self.areaperils_per_event = self.num_areaperils
        if self.areaperils_per_event > self.num_areaperils:
            raise OasisException('Number of areaperils per event exceeds total number of areaperils')
        if self.num_amplifications < 0.0:
            raise OasisException('Invalid value for --num-amplifications')
        if self.max_pla_factor < self.min_pla_factor:
            raise OasisException('Value for --max-pla-factor must be greater than that for --min-pla-factor')
        if self.min_pla_factor < 0:
            raise OasisException('Invalid value for --min-pla-factor')
        if self.random_seed < -1:
            raise OasisException('Invalid random seed')

    def _create_target_directory(self, label):
        utcnow = get_utctimestamp(fmt='%Y%m%d%H%M%S')
        if not self.target_dir:
            self.target_dir = os.path.join(os.getcwd(), 'runs', f'test-{label}-{utcnow}')

        self.target_dir = create_target_directory(
            self.target_dir, 'target test model files directory'
        )

    def _prepare_run_directory(self):
        self.input_dir = os.path.join(self.target_dir, 'input')
        self.static_dir = os.path.join(self.target_dir, 'static')
        directories = [
            self.input_dir, self.static_dir
        ]
        for directory in directories:
            if not os.path.exists(directory):
                Path(directory).mkdir(parents=True, exist_ok=True)

    def _set_footprint_files_inputs(self):
        self.footprint_files_inputs = {
            'num_events': self.num_events,
            'num_areaperils': self.num_areaperils,
            'areaperils_per_event': self.areaperils_per_event,
            'num_intensity_bins': self.num_intensity_bins,
            'intensity_sparseness': self.intensity_sparseness,
            'no_intensity_uncertainty': self.no_intensity_uncertainty,
            'directory': self.static_dir
        }

    def _set_periods_per_event_parameters(self):
        self.periods_per_event_parameters = {
            'mean': self.periods_per_event_mean,
            'stddev': self.periods_per_event_stddev
        }

    def _get_model_file_objects(self):

        # vulnerability.bin, events.bin, footprint.bin, footprint.idx,
        # damage_bin_dict.bin and occurrence.bin
        self._set_footprint_files_inputs()
        self._set_periods_per_event_parameters()
        self.model_files = [
            VulnerabilityFile(
                self.num_vulnerabilities, self.num_intensity_bins,
                self.num_damage_bins, self.vulnerability_sparseness,
                self.random_seed, self.static_dir
            ),
            EventsFile(self.num_events, self.input_dir),
            FootprintBinFile(
                **self.footprint_files_inputs, random_seed=self.random_seed
            ),
            DamageBinDictFile(self.num_damage_bins, self.static_dir),
            OccurrenceFile(
                self.num_events, self.num_periods, self.random_seed,
                self.input_dir, **self.periods_per_event_parameters
            )
        ]
        if self.num_amplifications > 0:
            self.model_files += [
                LossFactorsFile(
                    self.num_events, self.num_amplifications,
                    self.min_pla_factor, self.max_pla_factor, self.random_seed,
                    self.static_dir
                )
            ]
        if self.num_randoms > 0:
            self.model_files += [
                RandomFile(self.num_randoms, self.random_seed, self.static_dir)
            ]

    def run(self):
        self.logger.info('\nProcessing arguments - Creating Dummy Model Files')

        self._validate_input_arguments()
        self._create_target_directory(label='files')
        self._prepare_run_directory()
        self._get_model_file_objects()

        for model_file in self.model_files:
            self.logger.info(f'Writing {model_file.file_name}')
            model_file.write_file()

        self.logger.info(f'\nDummy Model files generated in {self.target_dir}')


class GenerateDummyOasisFiles(GenerateDummyModelFiles):
    """Generates dummy model and Oasis GUL input files + optionally the IL/FM
    input files.
    """

    step_params = [
        {'name': 'num_locations', 'flag': '-l', 'required': True, 'type': int, 'help': 'Number of locations'},
        {'name': 'coverages_per_location', 'flag': '-c', 'required': True, 'type': int, 'help': 'Number of coverage types per location'},
        {'name': 'num_layers', 'required': False, 'type': int, 'default': 1, 'help': 'Number of layers'}
    ]
    chained_commands = [GenerateDummyModelFiles]

    def _validate_input_arguments(self):
        super()._validate_input_arguments()
        if self.coverages_per_location > 4 or self.coverages_per_location < 1:
            raise OasisException('Number of supported coverage types is 1 to 4')

    def _get_gul_file_objects(self):

        # coverages.bin, items.bin, correlations.bin, gulsummaryxref.bin and
        # gul_summary_map.csv
        self.gul_files = [
            CoveragesFile(
                self.num_locations, self.coverages_per_location,
                self.random_seed, self.input_dir
            ),
            ItemsFile(
                self.num_locations, self.coverages_per_location,
                self.num_areaperils, self.num_vulnerabilities,
                self.random_seed, self.input_dir
            ),
            CorrelationsFile(
                self.num_locations, self.coverages_per_location, self.input_dir
            ),
            GULSummaryXrefFile(
                self.num_locations, self.coverages_per_location, self.input_dir
            ),
            GULSummaryMapFile(
                self.num_locations, self.coverages_per_location, self.input_dir
            )
        ]
        if self.num_amplifications > 0:
            self.gul_files += [
                AmplificationsFile(
                    self.num_locations, self.coverages_per_location,
                    self.num_amplifications, self.random_seed, self.input_dir
                )
            ]

    def _get_fm_file_objects(self):

        # fm_programme.bin, fm_policytc.bin, fm_profile.bin, fm_xref.bin,
        # fmsummaryxref.bin and fm_summary_map.csv
        self.fm_files = [
            FMProgrammeFile(
                self.num_locations, self.coverages_per_location, self.input_dir
            ),
            FMPolicyTCFile(
                self.num_locations, self.coverages_per_location,
                self.num_layers, self.input_dir
            ),
            FMProfileFile(self.num_layers, self.input_dir),
            FMXrefFile(
                self.num_locations, self.coverages_per_location,
                self.num_layers, self.input_dir
            ),
            FMSummaryXrefFile(
                self.num_locations, self.coverages_per_location,
                self.num_layers, self.input_dir
            ),
            FMSummaryMapFile(
                self.num_locations, self.coverages_per_location,
                self.num_layers, self.input_dir
            )
        ]

    def run(self):
        self.logger.info('\nProcessing arguments - Creating Model & Test Oasis Files')

        self._validate_input_arguments()
        self._create_target_directory(label='files')
        self._prepare_run_directory()
        self._get_model_file_objects()
        self._get_gul_file_objects()
        self._get_fm_file_objects()

        output_files = self.model_files + self.gul_files + self.fm_files
        for output_file in output_files:
            self.logger.info(f'Writing {output_file.file_name}')
            output_file.write_file()

        self.logger.info(f'\nDummy Model and Oasis files generated in {self.target_dir}')
