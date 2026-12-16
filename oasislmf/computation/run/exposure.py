__all__ = [
    'RunExposure',
    'RunFmTest',
]

import csv
import json
import os
import re
import tempfile
from itertools import chain

import pandas as pd

from oasislmf.computation.base import DISAGGREGATION_HELP, ComputationStep
from oasislmf.computation.generate.files import GenerateFiles
from oasislmf.computation.generate.keys import GenerateKeysDeterministic
from oasislmf.computation.generate.losses import GenerateLossesDeterministic
from oasislmf.computation.hooks.pre_analysis import ExposurePreAnalysis
from oasislmf.preparation.il_inputs import get_oed_hierarchy
from oasislmf.preparation.summaries import calculated_summary_cols, get_summary_map_fp
from oasislmf.pytools.fm.portfolio_complexity import (
    compute_portfolio_complexity, format_complexity_report)
from oasislmf.utils.data import (get_dataframe, get_exposure_data, resolve_disaggregation,
                                 print_dataframe)
from oasislmf.utils.defaults import (DISAGGREGATION_ITEMS, DISAGGREGATION_MODES,
                                     DISAGGREGATION_NONE,
                                     KERNEL_ALLOC_FM_MAX,
                                     KERNEL_ALLOC_IL_DEFAULT,
                                     KERNEL_ALLOC_RI_DEFAULT,
                                     OASIS_FILES_PREFIXES,
                                     SUMMARY_MAPPING,
                                     find_exposure_fp)
from oasislmf.utils.exceptions import OasisException
from oasislmf.utils.inputs import str2bool


# A whole CSV field holding a number in scientific notation, e.g. 1.7e+06.
_SCI_NOTATION_FIELD = re.compile(r'(?<![^,\n])[-+]?\d+(?:\.\d+)?e[-+]\d+(?![^,\n])')


# Test tooling: only runs when RunFmTest regenerates expected results (--update-expected),
# which CI never does, so it is excluded from coverage rather than given a test of its own.
def write_expected_file(generated, expected):  # pragma: no cover
    """Copy a generated test output to the expected folder, numbers in plain notation.

    Recent pandas/numpy write float32 columns in their shortest form, which is scientific
    notation for round values (1700000 -> 1.7e+06), while older versions wrote 1700000.0, so
    the expected files changed format with whichever version regenerated them. Each such field
    is rewritten as its float64 repr (1700000.0), which is plain for the values these files
    hold; very large or very small values (2.5e+16, 1e-05) keep the notation repr gives them.
    Only whole, unquoted fields with a lowercase e are matched, so IDs and other text are left
    as they are.
    """
    with open(generated) as f:
        text = f.read()
    text = _SCI_NOTATION_FIELD.sub(lambda m: repr(float(m.group())), text)
    with open(expected, 'w') as f:
        f.write(text)


class RunExposure(ComputationStep):
    """Generates insured losses from preexisting Oasis files with specified
    loss factors (loss % of TIV).
    """
    step_params = [
        {'name': 'exposure_pre_analysis_module', 'required': False, 'is_path': True,
         'pre_exist': True, 'help': 'Exposure Pre-Analysis lookup module path'},
        # No '-a' flag: already taken by kernel_alloc_rule_il below.
        {'name': 'analysis_settings_json', 'is_path': True, 'pre_exist': True,
         'help': 'Analysis settings JSON file path'},
        {'name': 'src_dir', 'flag': '-s', 'is_path': True, 'pre_exist': True, 'help': ''},
        {'name': 'run_dir', 'flag': '-r', 'is_path': True, 'pre_exist': False, 'help': ''},
        {'name': 'check_oed', 'type': str2bool, 'const': True, 'nargs': '?', 'default': True, 'help': 'if True check input oed files'},
        {'name': 'output_file', 'flag': '-f', 'is_path': True, 'pre_exist': False, 'help': '', 'type': str},
        {'name': 'loss_factor', 'flag': '-l', 'type': float, 'nargs': '+', 'help': '', 'default': [1.0]},
        {'name': 'oed_schema_info', 'help': 'Takes a version of OED schema to use in the form "v1.2.3" or a path to an OED schema json'},
        {'name': 'currency_conversion_json', 'is_path': True, 'pre_exist': True, 'help': 'settings to perform currency conversion of oed files'},
        {'name': 'reporting_currency', 'help': 'currency to use in the results reported'},
        {'name': 'kernel_alloc_rule_il', 'flag': '-a', 'default': KERNEL_ALLOC_IL_DEFAULT, 'type': int,
         'help': 'Set the fmcalc allocation rule used in direct insured loss'},
        {'name': 'kernel_alloc_rule_ri', 'flag': '-A', 'default': KERNEL_ALLOC_RI_DEFAULT, 'type': int,
         'help': 'Set the fmcalc allocation rule used in reinsurance'},
        {'name': 'output_level', 'flag': '-o', 'help': 'Keys files output format', 'choices': ['item', 'loc', 'pol', 'acc', 'port'],
         'default': 'item'},
        {'name': 'extra_summary_cols', 'nargs': '+', 'help': 'extra column to include in the summary', 'default': []},
        {'name': 'fmpy_low_memory', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'use memory map instead of RAM to store loss array (may decrease performance but reduce RAM usage drastically)'},
        {'name': 'fmpy_sort_output', 'default': True, 'type': str2bool, 'const': True, 'nargs': '?', 'help': 'order fmpy output by item_id'},
        {'name': 'stream_type', 'flag': '-t', 'default': 2, 'type': int,
         'help': 'Set the IL input stream type, 2 = default loss stream, 1 = deprecated cov/item stream'},
        {'name': 'net_ri', 'default': True},
        {'name': 'include_loss_factor', 'default': True},
        {'name': 'print_summary', 'default': True},
        # 'none' here, not the 'samples' that generation defaults to. A deterministic run exists to
        # show what the terms do to a known loss, and splitting a location's TIV across buildings
        # changes those numbers for reasons that have nothing to do with the policy under test.
        # All three modes work; the other two are opt-in.
        # The default is applied in run(), not here: the platform worker fills every parameter
        # with its default and then sets only do_disaggregation, so a 'none' here would beat it.
        {'name': 'disaggregation', 'type': str, 'default': None, 'choices': DISAGGREGATION_MODES,
         'help': DISAGGREGATION_HELP + " Defaults to 'none' here rather than the 'samples' that "
                 "generation defaults to, so a deterministic run reports the location's own TIV "
                 "unless you ask for the buildings to be separated."},
        {'name': 'do_disaggregation', 'type': str2bool, 'const': True, 'nargs': '?', 'default': None,
         'help': "DEPRECATED, and ignored when --disaggregation is given. Use --disaggregation items to split a location's "
                 "buildings into separate items."},
        {'name': 'intermediary_csv', 'type': str2bool, 'const': True, 'nargs': '?', 'default': False,
         'help': 'if True, intermediary file will be csv instead of more compress format'},
        {'name': 'oed_backend_dtype', 'type': str, 'default': 'pd_dtype',
         'help': "define what type dtype the oed column will be (pd_dtype or pa_dtype)"},
        # Location already in chained command GenerateKeysDeterministic
        {'name': 'oed_accounts_csv', 'flag': '-y', 'is_path': True, 'pre_exist': True, 'help': 'Override path for the source accounts CSV'},
        {'name': 'oed_info_csv', 'flag': '-i', 'is_path': True, 'pre_exist': True, 'help': 'Override path for the reinsurance info CSV'},
        {'name': 'oed_scope_csv', 'is_path': True, 'pre_exist': True, 'help': 'Override path for the reinsurance scope CSV'},
        # -s flag for scope in other files taken for src dir already
        {'name': 'portfolio_complexity', 'type': str2bool, 'const': True, 'nargs': '?', 'default': True,
         'help': 'if True, compute and report portfolio complexity metrics (GUL dimensions always; IL/RI FM structure when present)'},
    ]

    chained_commands = [GenerateKeysDeterministic, ExposurePreAnalysis]

    def get_exposure_data_config(self):
        def _resolve(override, key):
            if override:
                return override
            return find_exposure_fp(self.oasis_files_dir, key, required=False)
        return {
            'location': _resolve(self.oed_location_csv, 'loc'),
            'account': _resolve(self.oed_accounts_csv, 'acc'),
            'ri_info': _resolve(self.oed_info_csv, 'info'),
            'ri_scope': _resolve(self.oed_scope_csv, 'scope'),
            'oed_schema_info': self.oed_schema_info if self.oed_schema_info is not None else self.settings.get('oed_version', None),
            'currency_conversion': self.currency_conversion_json,
            'check_oed': self.check_oed,
            'use_field': True,
            'location_numbers': self.location,
            'portfolio_numbers': self.portfolio,
            'account_numbers': self.account,
            'base_df_engine': self.base_df_engine,
            'exposure_df_engine': self.exposure_df_engine,
            'reporting_currency': self.reporting_currency,
            'backend_dtype': self.oed_backend_dtype,
        }

    def _check_alloc_rules(self):
        alloc_ranges = {
            'kernel_alloc_rule_il': KERNEL_ALLOC_FM_MAX,
            'kernel_alloc_rule_ri': KERNEL_ALLOC_FM_MAX}
        for rule in alloc_ranges:
            alloc_val = getattr(self, rule)
            if (alloc_val < 0) or (alloc_val > alloc_ranges[rule]):
                raise OasisException(f'Error: {rule}={alloc_val} - Not withing valid range [0..{alloc_ranges[rule]}]')

    def run(self):
        tmp_dir = None
        src_dir = self.src_dir if self.src_dir else os.getcwd()

        if self.run_dir:
            run_dir = self.run_dir
        else:
            tmp_dir = tempfile.TemporaryDirectory()
            run_dir = tmp_dir.name

        include_loss_factor = not (len(self.loss_factor) == 1)

        disaggregation = resolve_disaggregation(self.disaggregation, self.do_disaggregation, default=DISAGGREGATION_NONE)

        self._check_alloc_rules()

        self.oasis_files_dir = src_dir
        exposure_data = get_exposure_data(self, add_internal_col=True)

        if not os.path.exists(run_dir):
            os.makedirs(run_dir)

        # 0. Run model's exposure pre-analysis hook, if configured, so 'exposure run'
        # validates and loss-tests the same (post-transform) exposure a real analysis would.
        if self.exposure_pre_analysis_module:
            ExposurePreAnalysis(**{
                **self.kwargs,
                **{"exposure_data": exposure_data, "oasis_files_dir": run_dir},
            }).run()

        il = bool(exposure_data.account)
        ril = all([exposure_data.ri_info, exposure_data.ri_scope, il])

        self.logger.debug('\nRunning deterministic losses (GUL=True, IL={}, RIL={})\n'.format(il, ril))

        # 1. Create Deterministic keys file
        keys_fp = GenerateKeysDeterministic(**{**self.kwargs, **{"exposure_data": exposure_data, "oasis_files_dir": run_dir}}).run()[0]

        # 2. Start Oasis files generation
        GenerateFiles(
            oasis_files_dir=run_dir,
            exposure_data=exposure_data,
            keys_data_path=keys_fp,
            # the resolved mode, not the deprecated boolean, which would warn again downstream
            disaggregation=disaggregation,
            intermediary_csv=self.intermediary_csv,
        ).run()

        # 3. Portfolio complexity report
        if self.portfolio_complexity:
            try:
                complexity = compute_portfolio_complexity(run_dir)
                report_path = os.path.join(run_dir, 'portfolio_complexity.json')
                with open(report_path, 'w') as fh:
                    json.dump(complexity, fh, indent=2)
                self.logger.info(format_complexity_report(complexity))
                self.logger.debug(f'Portfolio complexity metrics written to {report_path}')
            except Exception as exc:
                self.logger.warning(f'Could not compute portfolio complexity metrics: {exc}')

        # 4. Run Deterministic Losses
        losses = GenerateLossesDeterministic(
            exposure_data=exposure_data,
            oasis_files_dir=run_dir,
            output_dir=os.path.join(run_dir, 'output'),
            include_loss_factor=include_loss_factor,
            loss_factor=self.loss_factor,
            net_ri=self.net_ri,
            kernel_alloc_rule_il=self.kernel_alloc_rule_il,
            kernel_alloc_rule_ri=self.kernel_alloc_rule_ri,
            fmpy_low_memory=self.fmpy_low_memory,
            fmpy_sort_output=self.fmpy_sort_output,
            il_stream_type=self.stream_type,
        ).run()

        guls_df = losses['gul']
        ils_df = losses['il']
        rils_df = losses['ri']

        # Read in the summary map
        summaries_df = get_dataframe(src_fp=get_summary_map_fp(run_dir, SUMMARY_MAPPING['fm_map_fn']), lowercase_cols=False)
        # parquet keeps OED ids such as LocNumber as str, convert numeric ones as pandas does when reading csv,
        # so the summaries below keep the same row order (numeric rather than lexicographic)
        for col in summaries_df.select_dtypes(include='object').columns:
            numeric_col = pd.to_numeric(summaries_df[col], errors='coerce')
            if numeric_col.notna().all():
                summaries_df[col] = numeric_col

        guls_df.to_csv(path_or_buf=os.path.join(run_dir, 'guls.csv'), index=False, encoding='utf-8')
        guls_df.rename(columns={'loss': 'loss_gul'}, inplace=True)

        guls_df = guls_df.merge(
            right=summaries_df,
            left_on=["item_id"],
            right_on=["agg_id"]
        )

        if include_loss_factor:
            join_cols = ["event_id", "output_id", "loss_factor_idx"]
        else:
            join_cols = ["event_id", "output_id"]
        all_losses_df = guls_df
        if il:
            ils_df.to_csv(path_or_buf=os.path.join(run_dir, 'ils.csv'), index=False, encoding='utf-8')
            ils_df.rename(columns={'loss': 'loss_il'}, inplace=True)
            all_losses_df = guls_df.merge(
                how='left',
                right=ils_df,
                on=join_cols,
                suffixes=["_gul", "_il"]
            )

        if ril:
            rils_df.to_csv(path_or_buf=os.path.join(run_dir, 'rils.csv'), index=False, encoding='utf-8')
            rils_df.rename(columns={'loss': 'loss_ri'}, inplace=True)
            all_losses_df = all_losses_df.merge(
                how='left',
                right=rils_df,
                on=join_cols
            )

        oed_hierarchy = get_oed_hierarchy()
        portfolio_num = oed_hierarchy['portnum']['ProfileElementName']
        acc_num = oed_hierarchy['accnum']['ProfileElementName']
        loc_num = oed_hierarchy['locnum']['ProfileElementName']
        policy_num = oed_hierarchy['polnum']['ProfileElementName']

        if loc_num in guls_df.columns:
            lowest_id_cols = [portfolio_num, acc_num, loc_num]
        else:  # no location file (ex: cyber, marine)
            lowest_id_cols = [portfolio_num, acc_num]

        if self.output_level == 'port':
            summary_cols = [portfolio_num]
        elif self.output_level == 'acc':
            summary_cols = [portfolio_num, acc_num]
        elif self.output_level == 'pol':
            summary_cols = [portfolio_num, acc_num, policy_num]
        elif self.output_level == 'loc':
            summary_cols = list(lowest_id_cols)
        elif self.output_level == 'item':
            summary_cols = ['output_id'] + lowest_id_cols + [policy_num, 'coverage_type_id']
        elif self.output_level == 'peril_item':
            summary_cols = ['output_id'] + lowest_id_cols + [policy_num, 'coverage_type_id', 'peril_id']

        summary_cols = list(dict.fromkeys(summary_cols + self.extra_summary_cols))
        for col in self.extra_summary_cols:
            if col in calculated_summary_cols:
                all_losses_df = calculated_summary_cols[col](all_losses_df)

        if include_loss_factor:
            group_by_cols = summary_cols + ['loss_factor_idx']
        else:
            group_by_cols = summary_cols

        if not il and not ril:
            all_loss_cols = group_by_cols + ['loss_gul']
            all_losses_df = all_losses_df.loc[:, all_loss_cols]
            all_losses_df.drop_duplicates(keep=False, inplace=True)
        elif not ril:
            all_loss_cols = group_by_cols + ['loss_gul', 'loss_il']
            all_losses_df = all_losses_df.loc[:, all_loss_cols]
            summary_gul_df = pd.DataFrame(
                {'loss_gul': all_losses_df.groupby(group_by_cols)['loss_gul'].sum()}).reset_index()
            summary_il_df = pd.DataFrame(
                {'loss_il': all_losses_df.groupby(group_by_cols)['loss_il'].sum()}).reset_index()
            all_losses_df = summary_gul_df.merge(how='left', right=summary_il_df, on=group_by_cols)
        else:
            all_loss_cols = group_by_cols + ['loss_gul', 'loss_il', 'loss_ri']
            all_losses_df = all_losses_df.loc[:, all_loss_cols]
            summary_gul_df = pd.DataFrame(
                {'loss_gul': all_losses_df.groupby(group_by_cols)['loss_gul'].sum()}).reset_index()
            summary_il_df = pd.DataFrame(
                {'loss_il': all_losses_df.groupby(group_by_cols)['loss_il'].sum()}).reset_index()
            summary_ri_df = pd.DataFrame(
                {'loss_ri': all_losses_df.groupby(group_by_cols)['loss_ri'].sum()}).reset_index()
            all_losses_df = summary_gul_df.merge(how='left', right=summary_il_df, on=group_by_cols)
            all_losses_df = all_losses_df.merge(how='left', right=summary_ri_df, on=group_by_cols)

        # Convert summary cols to strings for formatting. loss_factor_idx is left
        # numeric so that it can still be compared against the loop index below.
        all_losses_df[summary_cols] = all_losses_df[summary_cols].astype(str)

        for i in range(len(self.loss_factor)):

            if include_loss_factor:
                total_gul = all_losses_df[all_losses_df.loss_factor_idx == i].loss_gul.sum()
            else:
                total_gul = all_losses_df.loss_gul.sum()

            if not il and not ril:
                all_loss_cols = all_loss_cols + ['loss_gul']
                all_losses_df = all_losses_df.loc[:, all_loss_cols]
                all_losses_df.drop_duplicates(keep=False, inplace=True)
                header = \
                    'Losses (loss factor={:.2%}; total gul={:,.00f})'.format(
                        self.loss_factor[i],
                        total_gul)
            elif not ril:
                if include_loss_factor:
                    total_il = ils_df[ils_df.loss_factor_idx == i].loss_il.sum()
                else:
                    total_il = ils_df.loss_il.sum()

                header = \
                    'Losses (loss factor={:.2%}; total gul={:,.00f}; total il={:,.00f})'.format(
                        self.loss_factor[i],
                        total_gul, total_il)
            else:
                if include_loss_factor:
                    total_il = ils_df[ils_df.loss_factor_idx == i].loss_il.sum()
                    total_ri_net = rils_df[rils_df.loss_factor_idx == i].loss_ri.sum()
                else:
                    total_il = ils_df.loss_il.sum()
                    total_ri_net = rils_df.loss_ri.sum()
                total_ri_ceded = total_il - total_ri_net
                header = \
                    'Losses (loss factor={:.2%}; total gul={:,.00f}; total il={:,.00f}; total ri ceded={:,.00f})'.format(
                        self.loss_factor[i],
                        total_gul, total_il, total_ri_ceded)

            if self.print_summary:
                cols_to_print = all_loss_cols.copy()
                if include_loss_factor:
                    print_dataframe(
                        all_losses_df[all_losses_df.loss_factor_idx == i],
                        frame_header=header,
                        cols=cols_to_print)
                else:
                    print_dataframe(
                        all_losses_df,
                        frame_header=header,
                        cols=cols_to_print)

        if self.output_file:
            all_losses_df.to_csv(self.output_file, index=False, encoding='utf-8')

        if tmp_dir:
            tmp_dir.cleanup()

        return (il, ril)


class RunFmTest(ComputationStep):
    """Runs an FM test case and validates generated
    losses against expected losses.

    only use 'update_expected' for debugging
    it replaces the expected file with generated
    """

    step_params = [
        {'name': 'test_case_name', 'flag': '-c', 'type': str,
         'help': 'Runs a specific test sub-directory from "test_case_dir". If not set then run all tests found.'},
        {'name': 'list_tests', 'flag': '-l', 'action': 'store_true', 'help': 'List the valid test cases in the test directory rather than running'},
        {'name': 'test_case_dir', 'flag': '-t', 'default': os.getcwd(), 'is_path': True, 'pre_exist': True,
         'help': 'Test directory - should contain test directories containing OED files and expected results'},
        {'name': 'run_dir', 'flag': '-r', 'help': 'Run directory - where files should be generated. If not set temporary files will not be saved.'},
        {'name': 'test_tolerance', 'type': float, 'help': 'Relative tolerance between expected values and results, default is "1e-4" or 0.0001',
         'default': 1e-4},
        {'name': 'model_perils_covered', 'nargs': '+', 'default': ['AA1'],
         'help': 'List of peril covered by the model'},
        {'name': 'fmpy_low_memory', 'default': False, 'type': str2bool, 'const': True, 'nargs': '?',
         'help': 'use memory map instead of RAM to store loss array (may decrease performance but reduce RAM usage drastically)'},
        {'name': 'fmpy_sort_output', 'default': True, 'type': str2bool, 'const': True, 'nargs': '?', 'help': 'order fmpy output by item_id'},
        {'name': 'update_expected', 'default': False},
        {'name': 'expected_output_dir', 'default': "expected"},
        # Pinned to 'items', not RunExposure's 'none' default: the expected results of every unit
        # with NumberOfBuildings > 1 were generated with the buildings split, and a test case means
        # the mode it was written under. 'samples' packs them into the sample dimension instead,
        # which is what a real model run does.
        {'name': 'disaggregation', 'type': str, 'default': DISAGGREGATION_ITEMS,
         'choices': DISAGGREGATION_MODES,
         'help': "How a location's NumberOfBuildings is separated when running the test case."},
        # Running a case under a different disaggregation mode is the reason this exists: the
        # per-item files (items, coverages, the fm structure, the summary maps) describe where the
        # buildings live and so differ by mode on purpose, while loc_summary.csv is the same risk
        # either way. Comparing the full set across modes would report those by-design differences
        # as failures.
        {'name': 'compare_files', 'nargs': '+', 'default': None,
         'help': 'Only compare these files against the expected directory, instead of all of them.'},
    ]

    def search_test_cases(self):
        case_names = []
        for test_case in os.listdir(path=self.test_case_dir):
            if os.path.exists(
                    os.path.join(self.test_case_dir, test_case, self.expected_output_dir)
            ):
                case_names.append(test_case)
        case_names.sort()
        return case_names, len(case_names)

    def _case_dir_is_valid_test(self):
        src_contents = [fn.lower() for fn in os.listdir(self.test_case_dir)]
        return 'location.csv' and 'account.csv' and 'expected' in src_contents

    def run(self):
        # Run test case given on CLI
        if self.test_case_name:
            return self.execute_test_case(self.test_case_name)

        # If 'test_case_dir' is a valid test run that dir directly
        if self._case_dir_is_valid_test():
            return self.execute_test_case('')

        # Search for valid cases in sub-dirs and run all found
        case_names, case_num = self.search_test_cases()

        # If '--list-tests' is selected print found cases and exit
        if self.list_tests:
            for name in case_names:
                self.logger.info(name)
            exit(0)

        if case_num < 1:
            raise OasisException(f'No vaild FM test cases found in "{self.test_case_dir}"')
        else:
            # If test_case not selected run all cases
            self.logger.info(f"Running: {case_num} Tests from '{self.test_case_dir}'")
            self.logger.info(f'Test names: {case_names}')
            failed_tests = []
            exit_status = 0
            for case in case_names:
                test_result = self.execute_test_case(case)

                if not test_result:
                    failed_tests.append(case)
                    exit_status = 1

            if len(failed_tests) == 0:
                self.logger.info("All tests passed")
            else:
                self.logger.info("{} test failed: ".format(len(failed_tests)))
                [self.logger.info(n) for n in failed_tests]
            exit(exit_status)

    def execute_test_case(self, test_case):
        if self.run_dir:
            tmp_dir = None
            run_dir = self.run_dir
        else:
            tmp_dir = tempfile.TemporaryDirectory()
            run_dir = tmp_dir.name

        test_dir = os.path.join(self.test_case_dir, test_case)
        output_level = 'loc'
        loss_factor_fp = os.path.join(test_dir, 'loss_factors.csv')
        loss_factor = []
        include_loss_factor = False

        if os.path.exists(loss_factor_fp):
            loss_factor = []
            include_loss_factor = True
            try:
                with open(loss_factor_fp, 'r') as csvfile:
                    reader = csv.DictReader(csvfile)
                    for row in reader:
                        loss_factor.append(
                            float(row['loss_factor']))
            except Exception as e:
                raise OasisException(f"Failed to read {loss_factor_fp}", e)
        else:
            loss_factor.append(1.0)

        output_file = os.path.join(run_dir, 'loc_summary.csv')
        (il, ril) = RunExposure(
            src_dir=test_dir,
            run_dir=run_dir,
            loss_factor=loss_factor,
            output_level=output_level,
            model_perils_covered=self.model_perils_covered,
            output_file=output_file,
            include_loss_factor=include_loss_factor,
            fmpy_low_memory=self.fmpy_low_memory,
            fmpy_sort_output=self.fmpy_sort_output,
            keys_format='oasis',
            intermediary_csv=True,
            disaggregation=self.disaggregation,
        ).run()

        expected_data_dir = os.path.join(test_dir, self.expected_output_dir)

        if not os.path.exists(expected_data_dir):
            if self.update_expected:
                os.makedirs(expected_data_dir)
            else:
                raise OasisException(
                    'No subfolder named `expected` found in the input directory - '
                    'this subfolder should contain the expected set of GUL + IL '
                    'input files, optionally the RI input files, and the expected '
                    'set of GUL, IL and optionally the RI loss files'
                )

        if self.compare_files:
            files = list(self.compare_files)
        else:
            files = ['keys.csv', 'loc_summary.csv']
            files += [
                '{}.csv'.format(fn)
                for ft, fn in chain(OASIS_FILES_PREFIXES['gul'].items(), OASIS_FILES_PREFIXES['il'].items())
            ]
            files += ['gul_summary_map.csv', 'guls.csv']
            if il:
                files += ['fm_summary_map.csv', 'ils.csv']
            if ril:
                files += ['rils.csv']

        test_result = True
        for f in files:
            generated = os.path.join(run_dir, f)
            expected = os.path.join(expected_data_dir, f)

            if not os.path.exists(expected):
                if self.update_expected and os.path.exists(generated):
                    write_expected_file(generated, expected)
                continue

            try:
                df = pd.read_csv(expected)
                # remove acc_idx from the check to avoid red herring from merge order differences between pandas 2.1 and 2.2
                cols = [col for col in df.columns if col != 'acc_idx']
                pd.testing.assert_frame_equal(
                    pd.read_csv(expected)[cols],
                    pd.read_csv(generated)[cols],
                    check_exact=False,
                    rtol=self.test_tolerance
                )
            except AssertionError:
                if self.update_expected:
                    write_expected_file(generated, expected)
                else:
                    print("Expected:")
                    with open(expected) as f:
                        self.logger.info(f.read())
                    print("Generated:")
                    with open(generated) as f:
                        self.logger.info(f.read())
                    raise OasisException(
                        f'\n FAIL: generated {generated} vs expected {expected}'
                    )
                    test_result = False
        if tmp_dir:
            tmp_dir.cleanup()
        return test_result
