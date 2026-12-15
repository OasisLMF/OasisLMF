"""Bash script generation for the pytools loss calculation pipeline.

This module generates bash scripts that orchestrate the pytools loss calculation
pipeline. The generated scripts coordinate multiple concurrent processes connected
via named pipes (FIFOs) to compute ground-up losses (GUL), insured losses (IL),
reinsurance losses (RI), reinsurance gross losses (RL), and optionally
fully-correlated (FC) and load-balanced (LB) streams.

The high-level flow of a generated bash script is:

    1. **Initialisation** -- set shell options, logging, error traps, and the
       completion-check function.
    2. **Directory and FIFO setup** -- create or clean work, output, and FIFO
       directories; create named pipes for every process/summary combination.
    3. **Consumer commands** (written in reverse pipeline order so readers are
       ready before writers start):
       a. ``do_ord``  -- per-process ORD output consumers (eltpy, pltpy).
       b. ``do_tees`` -- ``tee`` commands that fan summary streams out to
          work folders and ORD FIFOs.
       c. ``do_summarycalcs`` -- ``summarypy`` commands that read per-runtype
          FIFOs and write per-summary FIFOs.
    4. **Main GUL pipeline commands** -- ``evepy | modelpy | gulpy`` (or
       ``gulmc``) piped through ``fmpy`` for IL/RI, writing into the FIFOs
       consumed above.
    5. **Waits** -- ``wait`` on all background PIDs from steps 3-4.
    6. **Kat concatenation** -- ``katpy`` merges per-process binary ORD files
       into single output files.
    7. **Post-wait aggregation** -- ``aalpy`` and ``lecpy`` run over the
       collected work-folder data to produce ALT and EPT/PSEPT outputs.
    8. **Cleanup** -- remove working directories and temporary FIFOs.
    9. **Completion check** -- verify every started process logged a
       successful finish.

Run types:

    * ``gul`` -- ground-up loss
    * ``il``  -- insured (direct) loss
    * ``ri``  -- reinsurance net loss
    * ``rl``  -- reinsurance gross loss
    * ``fc``  -- fully correlated ground-up loss
    * ``lb``  -- load-balanced stream (intermediary between GUL and FM)

Entry points:

    * :func:`genbash`     -- legacy single-call interface that writes a
      complete bash script.
    * :func:`bash_params` -- builds a parameter dict consumed by
      :func:`create_bash_analysis` and :func:`create_bash_outputs`.
"""

import contextlib
import io
import json
import logging
import multiprocessing
import os
import random
import re
import shutil
import string
import sys
import tempfile
from collections import Counter
from functools import partial
from importlib.metadata import entry_points

import pandas as pd

from ..utils.defaults import (EVE_DEFAULT_SHUFFLE, EVE_FISHER_YATES,
                              EVE_NO_SHUFFLE, EVE_ROUND_ROBIN, EVE_STD_SHUFFLE,
                              KERNEL_N_FM_PER_LB, KERNEL_N_GUL_PER_LB,
                              KERNEL_ALLOC_GUL_DEFAULT,
                              KERNEL_ALLOC_IL_DEFAULT, KERNEL_ALLOC_RI_DEFAULT,
                              SERVER_DEFAULT_IP, SERVER_DEFAULT_PORT)
from ..utils.exceptions import OasisException
from ..pytools.getmodel.common import SECTION_MERGE_DEFAULT
from ..utils.ping import platform_progress_configured

logger = logging.getLogger(__name__)


from oasislmf.pytools.common.input_files import read_coverage_buildings
from oasislmf.pytools.common.run_types import (
    RUNTYPE_GROUNDUP_LOSS, RUNTYPE_INSURED_LOSS, RUNTYPE_REINSURANCE_LOSS,
    RUNTYPE_REINSURANCE_GROSS_LOSS, RUNTYPE_FULL_CORRELATION, RUNTYPE_LOAD_BALANCED_LOSS,
    REINSURANCE_RUNTYPES,
)
INTERMEDIATE_INURING_PRIORITY_PREFIX = 'IP'

WAIT_PROCESSING_SWITCHES = {
    'full_uncertainty_aep': '-F',
    'wheatsheaf_aep': '-W',
    'sample_mean_aep': '-S',
    'full_uncertainty_oep': '-f',
    'wheatsheaf_oep': '-w',
    'sample_mean_oep': '-s',
    'wheatsheaf_mean_aep': '-M',
    'wheatsheaf_mean_oep': '-m',
}

ORD_EPT_OUTPUT_SWITCHES = {
    "ept_full_uncertainty_aep": '-F',
    "ept_full_uncertainty_oep": '-f',
    "ept_mean_sample_aep": '-S',
    "ept_mean_sample_oep": '-s',
    "ept_per_sample_mean_aep": '-M',
    "ept_per_sample_mean_oep": '-m',
}

ORD_PSEPT_OUTPUT_SWITCHES = {
    "psept_aep": '-W',
    "psept_oep": '-w',
}

ORD_LECCALC = {**ORD_EPT_OUTPUT_SWITCHES, **ORD_PSEPT_OUTPUT_SWITCHES}

ORD_ALT_OUTPUT_SWITCHES = {
    "alt_period": {
        'executable': 'aalpy',
        'subfolder_flag': '-K',
        'csv_flag': '-a',
        'alct_flag': '-c',
        'alct_confidence_level': '-l',
        'skip_header_flag': '-H',
    }
}

ORD_ALT_MEANONLY_OUTPUT_SWITCHES = {
    "alt_meanonly": {
        'executable': 'aalpy',
        'subfolder_flag': '-K',
        'meanonly_flag': '-M',
        'csv_flag': '-a',
        'skip_header_flag': '-H',
    }
}

ORD_PLT_OUTPUT_SWITCHES = {
    "plt_sample": {
        'table_name': 'splt',
        'kat_flag': '-S',
        'executable': 'pltpy',
        'csv_flag': '-s',
        'skip_header_flag': '-H'
    },
    "plt_quantile": {
        'table_name': 'qplt',
        'kat_flag': '-Q',
        'executable': 'pltpy',
        'csv_flag': '-q',
        'skip_header_flag': '-H'
    },
    "plt_moment": {
        'table_name': 'mplt',
        'kat_flag': '-M',
        'executable': 'pltpy',
        'csv_flag': '-m',
        'skip_header_flag': '-H'
    }
}

ORD_ELT_OUTPUT_SWITCHES = {
    "elt_quantile": {
        'table_name': 'qelt',
        'kat_flag': '-q',
        'executable': 'eltpy',
        'csv_flag': '-q',
        'skip_header_flag': '-H'
    },
    "elt_moment": {
        'table_name': 'melt',
        'kat_flag': '-m',
        'executable': 'eltpy',
        'csv_flag': '-m',
        'skip_header_flag': '-H'
    }
}

ORD_SELT_OUTPUT_SWITCH = {
    "elt_sample": {
        'table_name': 'selt',
        'kat_flag': '-s',
        'executable': 'eltpy',
        'csv_flag': '-s',
        'skip_header_flag': '-H'
    }
}

OUTPUT_SWITCHES = {
    "plt_ord": ORD_PLT_OUTPUT_SWITCHES,
    "elt_ord": ORD_ELT_OUTPUT_SWITCHES,
    "selt_ord": ORD_SELT_OUTPUT_SWITCH
}

EVE_SHUFFLE_OPTIONS = {
    EVE_NO_SHUFFLE: {'eve': '-n ', 'kat_sorting': False},
    EVE_ROUND_ROBIN: {'eve': '', 'kat_sorting': True},
    EVE_FISHER_YATES: {'eve': '-r ', 'kat_sorting': False},
    EVE_STD_SHUFFLE: {'eve': '-R ', 'kat_sorting': False}
}


FIFO_CHECK_FUNC = """
check_fifos() {
    local has_error=0
    for f in "$@"; do
        [ -e "$f" ] || { echo "[ERROR] Expected FIFO not found: $f"; has_error=1; continue; }
        [ -p "$f" ] || { echo "[ERROR] Not a FIFO: $f"; has_error=1; }
    done
    [ "$has_error" -eq 0 ] || false
}"""

TRAP_FUNC = """
touch $LOG_DIR/stderror.err
oasis_exec_monitor.sh $$ $LOG_DIR & pid0=$!

exit_handler(){
   exit_code=$?

   # disable handler
   trap - QUIT HUP INT KILL TERM ERR EXIT

   kill -9 $pid0 2> /dev/null || true
   [ -n "${spid:-}" ] && kill -9 "$spid" 2>/dev/null || true
   if [ "$exit_code" -gt 0 ]; then
       # Error - run process clean up
       echo 'Kernel execution error - exitcode='$exit_code

       set +x
       group_pid=$(ps -p $$ -o pgid --no-headers)
       sess_pid=$(ps -p $$ -o sess --no-headers)
       script_pid=$$
       printf "Script PID:%d, GPID:%s, SPID:%d\n" $script_pid $group_pid $sess_pid >> $LOG_DIR/killout.txt

       ps -jf f -g $sess_pid > $LOG_DIR/subprocess_list
       PIDS_KILL=$(pgrep -a --pgroup $group_pid | awk \'BEGIN { FS = "[ \\t\\n]+" }{ if ($1 >= \'$script_pid\') print}\' | grep -v celery | egrep -v \\.log$  | egrep -v startup.sh$ | sort -n -r)
       echo "$PIDS_KILL" >> $LOG_DIR/killout.txt
       kill -9 $(echo "$PIDS_KILL" | awk \'BEGIN { FS = "[ \\t\\n]+" }{ print $1 }\') 2>/dev/null
       exit $exit_code
   else
       # script successful
       exit 0
   fi
}
trap exit_handler QUIT HUP INT KILL TERM ERR EXIT"""


BASH_TRACE = """
# --- Redirect Bash trace to file ---
bash_logging_supported(){
    local BASH_VER_MAJOR=${BASH_VERSION:0:1}
    local BASH_VER_MINOR=${BASH_VERSION:2:1}

    if [[ "$BASH_VER_MAJOR" -gt 4 ]]; then
        echo 1; exit
    fi
    if [[ $BASH_VER_MAJOR -eq 4 ]] && [[ $BASH_VER_MINOR -gt 3 ]]; then
        echo 1; exit
    fi
    echo 0
}
if [ $(bash_logging_supported) == 1 ]; then
    exec   > >(tee -ia $LOG_DIR/bash.log)
    exec  2> >(tee -ia $LOG_DIR/bash.log >& 2)
    exec 19> $LOG_DIR/bash.log
    export BASH_XTRACEFD="19"
    set -x
else
    echo "WARNING: logging disabled, bash version '$BASH_VERSION' is not supported, minimum requirement is bash v4.4"
fi """

WAIT_FUNC = """
exec_wait(){
    local BASH_VER_MAJOR=${BASH_VERSION:0:1}
    local BASH_VER_MINOR=${BASH_VERSION:2:1}
    if [[ "$BASH_VER_MAJOR" -gt 5 ]] || { [[ "$BASH_VER_MAJOR" -eq 5 ]] && [[ "$BASH_VER_MINOR" -ge 1 ]]; }; then
        local pid_exitcode
        wait -p pid_exitcode "$@"
    else
        wait "$@"
    fi
}"""


def process_range(max_process_id, process_number=None):
    """Creates an iterable for all the process ids, if process number is set
    then an iterable containing only that number is returned.

    This allows for the loss generation to be ran in different processes
    rather than accross multiple cores.

    Args:
        max_process_id: The largest process number
        process_number: If set iterable only containing this number is returned

    Returns:
        iterable containing all the process numbers to process
    """
    if process_number is not None:
        return [process_number]
    else:
        return range(1, max_process_id + 1)


def get_modelcmd(server=False, peril_filter=[]) -> str:
    """Gets the construct model command line argument for the bash script.

    Args:
        server: (bool) if set then enable 'TCP' ipc server/client mode
        peril_filter: (list) list of perils to include (all included if empty)
    """
    py_cmd = 'modelpy'
    if server:
        py_cmd = f'{py_cmd} --data-server'

    if peril_filter:
        py_cmd = f"{py_cmd} --peril-filter {' '.join(peril_filter)}"
    return py_cmd


def get_gulcmd(gulmc, gul_random_generator, gulmc_effective_damageability, gulmc_vuln_cache_size, modelpy_server, peril_filter,
               model_df_engine='oasis_data_manager.df_reader.reader.OasisPandasReader', dynamic_footprint=False,
               section_merge=SECTION_MERGE_DEFAULT):
    """Get the ground-up loss calculation command.

    Args:
        gulmc (bool): if True, return the combined (model+ground up) command name, else use 'modelpy | gulpy' .
        gul_random_generator (int): random number generator to use in gulmc or gulpy
            (0: Mersenne-Twister, 1: Latin Hypercube, 2: Latin Hypercube on Philox4x32-7)
        gulmc_effective_damageability (bool): if True, use the effective damageability to draw loss
            samples instead of the full Monte Carlo method
        gulmc_vuln_cache_size (int): size in MB of the cache for the vulnerability calculations
        modelpy_server (bool): if True, run gulmc against the 'TCP' ipc data server
        peril_filter (list): list of perils to include (all included if empty)
        model_df_engine (str): the dataframe reading engine to use when loading model files
        dynamic_footprint (bool): if True, enable dynamic footprint processing
        section_merge (str): dynamic footprint section merge option, written only when it is not
            the default gulmc already applies

    Returns:
        str: the ground-up loss calculation command
    """
    if gulmc:
        cmd = f"gulmc --random-generator={gul_random_generator} {'--data-server' * modelpy_server} --model-df-engine=\'{model_df_engine}\'"

        if peril_filter:
            cmd += f" --peril-filter {' '.join(peril_filter)}"

        if gulmc_effective_damageability:
            cmd += " --effective-damageability"

        if gulmc_vuln_cache_size:
            cmd += f" --vuln-cache-size {gulmc_vuln_cache_size}"

        if dynamic_footprint:
            cmd += " --dynamic-footprint True"

        if section_merge and section_merge != SECTION_MERGE_DEFAULT:
            cmd += f" --section-merge {section_merge}"
    else:
        cmd = f'gulpy --random-generator={gul_random_generator}'

    return cmd


def get_fmcmd(fmpy_low_memory=False, fmpy_sort_output=False):
    """Build the fmpy (financial module) command string.

    Args:
        fmpy_low_memory (bool): If True, append the ``-l`` flag to enable
            low-memory mode.
        fmpy_sort_output (bool): If True, append the ``--sort-output`` flag
            so that output records are sorted.

    Returns:
        str: The assembled ``fmpy`` command with any requested flags.
    """
    cmd = 'fmpy'
    if fmpy_low_memory:
        cmd += ' -l'
    if fmpy_sort_output:
        cmd += ' --sort-output'
    return cmd


def print_command(command_file, cmd):
    """Writes the supplied command to the end of the generated script

    Args:
        command_file: File to append command to.
        cmd: The command to append
    """
    with io.open(command_file, "a", encoding='utf-8') as myfile:
        myfile.writelines(cmd + "\n")


def ord_enabled(summary_options, ORD_SWITCHES):
    """Checks if ORD leccalc is enabled in a summaries section

    Example:
    {
        "id": 1,
        "ord_output": {
            "ept_full_uncertainty_aep": true,
            "ept_full_uncertainty_oep": true,
            "ept_mean_sample_aep": true,
            "ept_mean_sample_oep": true,
            "ept_per_sample_mean_aep": true,
            "ept_per_sample_mean_oep": true,
            "psept_aep": true,
            "psept_oep": true,
            "return_period_file": true
        }
    }

    Args:
        summary_options (dict): Summaies section from an analysis_settings file
        ORD_SWITCHES (dict): Options from the analysis_settings 'Summaies' section to search

    Returns:
        True is leccalc is enabled, False otherwise.
    """
    ord_options = summary_options.get('ord_output', {})
    for ouput_opt in ord_options:
        if ouput_opt in ORD_SWITCHES and ord_options[ouput_opt]:
            return True
    return False


def do_post_wait_processing(
    runtype,
    analysis_settings,
    filename,
    process_counter,
    work_sub_dir='',
    output_dir='output/',
    stderr_guard=True,
    inuring_priority=None,
    join_summary_info=False,
    server_flags='',
):
    """Write post-wait aggregation commands (aalpy, lecpy) to the bash script.

    These commands run *after* all per-process ``wait`` calls have completed,
    operating on the binary work-folder data produced by ``tee`` during the
    main pipeline.  Specifically this handles:

    * **PALT** (``aalpy``) -- Period Average Loss Table output.
    * **ALT mean-only** (``aalpy``) -- Average Loss Table (mean only) output.
    * **EPT / PSEPT** (``lecpy``) -- Exceedance Probability Table and
      Per-Sample Exceedance Probability Table outputs.

    Args:
        runtype (str): The run type identifier (e.g. ``'gul'``, ``'il'``,
            ``'ri'``, ``'rl'``).
        analysis_settings (dict): The full analysis settings dictionary.
        filename (str): Path to the bash script being generated.
        process_counter (dict): Mutable counter dict tracking background PIDs
            (keys ``lpid_monitor_count``, etc.).
        work_sub_dir (str): Relative path prefix for work sub-directories.
        output_dir (str): Directory where final output files are written.
        stderr_guard (bool): If True, wrap commands in a sub-shell that
            redirects stderr to the log.
        inuring_priority (str or None): Inuring priority label to embed in
            file names, or None / empty for the final priority.
        join_summary_info (bool): If True, append ``join-summary-info``
            commands to enrich outputs with summary metadata.
        server_flags (str): Progress-update flags from :func:`get_server_flags`
            added to each ``aalpy``, ``lecpy`` and ``join-summary-info`` command.
    """
    if '{}_summaries'.format(runtype) not in analysis_settings:
        return []

    if not inuring_priority:
        inuring_priority = ''

    post_wait_cmds = []
    for summary in analysis_settings['{}_summaries'.format(runtype)]:
        if "id" in summary:
            summary_set = summary['id']

            # ORD - PALT
            if ord_enabled(summary, ORD_ALT_OUTPUT_SWITCHES):
                aal_executable = ORD_ALT_OUTPUT_SWITCHES["alt_period"]["executable"]
                aal_subfolder_flag = ORD_ALT_OUTPUT_SWITCHES["alt_period"]["subfolder_flag"]
                cmd = f"{aal_executable}{server_flags} {aal_subfolder_flag}{work_sub_dir}{runtype}_{inuring_priority}S{summary_set}_summary_palt"

                palt_outfile_stem = f"{output_dir}{runtype}_{inuring_priority}S{summary_set}_palt"
                alct_outfile_stem = f"{output_dir}{runtype}_{inuring_priority}S{summary_set}_alct"

                outfile_ext = "csv"
                if summary.get('ord_output', {}).get('parquet_format'):
                    outfile_ext = "parquet"

                if summary.get('ord_output', {}).get('alct_convergence'):
                    aal_alct_flag = ORD_ALT_OUTPUT_SWITCHES["alt_period"]["alct_flag"]
                    cmd = f"{cmd} {aal_alct_flag} {alct_outfile_stem}.{outfile_ext}"
                    if summary.get('ord_output', {}).get('alct_confidence'):
                        aal_alct_confidence_level = ORD_ALT_OUTPUT_SWITCHES["alt_period"]["alct_confidence_level"]
                        cmd = f"{cmd} {aal_alct_confidence_level} {summary.get('ord_output', {}).get('alct_confidence')}"

                aal_csv_flag = ORD_ALT_OUTPUT_SWITCHES["alt_period"]["csv_flag"]
                if outfile_ext == 'parquet':
                    cmd = f"{cmd} -E parquet {aal_csv_flag} {palt_outfile_stem}.parquet"
                else:
                    cmd = f"{cmd} {aal_csv_flag} {palt_outfile_stem}.csv"

                process_counter['lpid_monitor_count'] += 1
                if stderr_guard:
                    cmd = '( {} ) 2>> $LOG_DIR/stderror.err & lpid{}=$!'.format(cmd, process_counter['lpid_monitor_count'])
                else:
                    cmd = '{} & lpid{}=$!'.format(cmd, process_counter['lpid_monitor_count'])
                print_command(filename, cmd)

                if join_summary_info or analysis_settings.get("join_summary_info", False):
                    summary_info_filename = f'{output_dir}{runtype}_S{summary_set}_summary-info.{outfile_ext}'
                    process_counter['jpid_monitor_count'] += 1
                    post_wait_cmds.append(
                        f'join-summary-info{server_flags} -s {summary_info_filename} -d {palt_outfile_stem}.{outfile_ext} -o {palt_outfile_stem}.{outfile_ext} & jpid{process_counter["jpid_monitor_count"]}=$!')
                    if summary.get('ord_output', {}).get('alct_convergence'):
                        process_counter['jpid_monitor_count'] += 1
                        post_wait_cmds.append(
                            f'join-summary-info{server_flags} -s {summary_info_filename} -d {alct_outfile_stem}.{outfile_ext} -o {alct_outfile_stem}.{outfile_ext} & jpid{process_counter["jpid_monitor_count"]}=$!')

            # ORD - aalcalcmeanonly
            if ord_enabled(summary, ORD_ALT_MEANONLY_OUTPUT_SWITCHES):
                aal_executable = ORD_ALT_MEANONLY_OUTPUT_SWITCHES["alt_meanonly"]["executable"]
                aal_subfolder_flag = ORD_ALT_MEANONLY_OUTPUT_SWITCHES["alt_meanonly"]["subfolder_flag"]
                aal_meanonly_flag = ORD_ALT_MEANONLY_OUTPUT_SWITCHES["alt_meanonly"]["meanonly_flag"]
                aal_subfolder = f"{work_sub_dir}{runtype}_{inuring_priority}S{summary_set}_summary_altmeanonly"
                cmd = f"{aal_executable}{server_flags} {aal_subfolder_flag}{aal_subfolder} {aal_meanonly_flag}"
                altmeanonly_outfile_stem = f"{output_dir}{runtype}_{inuring_priority}S{summary_set}_altmeanonly"

                outfile_ext = 'csv'
                if summary.get('ord_output', {}).get('parquet_format'):
                    outfile_ext = 'parquet'

                aal_csv_flag = ORD_ALT_MEANONLY_OUTPUT_SWITCHES["alt_meanonly"]["csv_flag"]
                cmd = f"{cmd} {'-E parquet ' if outfile_ext == 'parquet' else ''}{aal_csv_flag} {altmeanonly_outfile_stem}.{outfile_ext}"

                process_counter['lpid_monitor_count'] += 1
                if stderr_guard:
                    cmd = '( {} ) 2>> $LOG_DIR/stderror.err & lpid{}=$!'.format(cmd, process_counter['lpid_monitor_count'])
                else:
                    cmd = '{} & lpid{}=$!'.format(cmd, process_counter['lpid_monitor_count'])
                print_command(filename, cmd)

                if join_summary_info or analysis_settings.get("join_summary_info", False):
                    summary_info_filename = f'{output_dir}{runtype}_S{summary_set}_summary-info.{outfile_ext}'
                    process_counter['jpid_monitor_count'] += 1
                    post_wait_cmds.append(
                        f'join-summary-info{server_flags} -s {summary_info_filename} -d {altmeanonly_outfile_stem}.{outfile_ext} -o {altmeanonly_outfile_stem}.{outfile_ext} & jpid{process_counter["jpid_monitor_count"]}=$!')

            # ORD - PSEPT,EPT
            if ord_enabled(summary, ORD_LECCALC):

                ord_outputs = summary.get('ord_output', {})
                ept_output = False
                psept_output = False
                lec_executable = "lecpy"

                cmd = f"{lec_executable}{server_flags} {'-r' if ord_outputs.get('return_period_file') else ''}"
                cmd = f"{cmd} -K{work_sub_dir}{runtype}_{inuring_priority}S{summary_set}_summaryleccalc"

                process_counter['lpid_monitor_count'] += 1
                for option, active in sorted(ord_outputs.items()):
                    # Add EPT switches
                    if active and option in ORD_EPT_OUTPUT_SWITCHES:
                        switch = ORD_EPT_OUTPUT_SWITCHES.get(option, '')
                        cmd = '{} {}'.format(cmd, switch)
                        if not ept_output:
                            ept_output = True

                    # Add PSEPT switches
                    if active and option in ORD_PSEPT_OUTPUT_SWITCHES:
                        switch = ORD_PSEPT_OUTPUT_SWITCHES.get(option, '')
                        cmd = '{} {}'.format(cmd, switch)
                        if not psept_output:
                            psept_output = True

                ept_output_flag = '-O'
                psept_output_flag = '-o'
                outfile_ext = 'csv'
                if summary.get('ord_output', {}).get('parquet_format'):
                    cmd = f"{cmd} -E parquet"
                    outfile_ext = 'parquet'

                ept_filename = '{}{}_{}S{}_ept.{}'.format(
                    output_dir, runtype, inuring_priority,
                    summary_set, outfile_ext
                )
                psept_filename = '{}{}_{}S{}_psept.{}'.format(
                    output_dir, runtype, inuring_priority,
                    summary_set, outfile_ext
                )

                if ept_output:
                    cmd = '{} {} {}'.format(
                        cmd, ept_output_flag, ept_filename
                    )

                if psept_output:
                    cmd = '{} {} {}'.format(
                        cmd, psept_output_flag, psept_filename
                    )

                if stderr_guard:
                    cmd = '( {} ) 2>> $LOG_DIR/stderror.err & lpid{}=$!'.format(cmd, process_counter['lpid_monitor_count'])
                else:
                    cmd = '{} & lpid{}=$!'.format(cmd, process_counter['lpid_monitor_count'])
                print_command(filename, cmd)

                if join_summary_info or analysis_settings.get("join_summary_info", False):
                    summary_info_filename = f'{output_dir}{runtype}_S{summary_set}_summary-info.{outfile_ext}'
                    if ept_output:
                        process_counter['jpid_monitor_count'] += 1
                        post_wait_cmds.append(
                            f'join-summary-info{server_flags} -s {summary_info_filename} -d {ept_filename} -o {ept_filename} & jpid{process_counter["jpid_monitor_count"]}=$!')
                    if psept_output:
                        process_counter['jpid_monitor_count'] += 1
                        post_wait_cmds.append(
                            f'join-summary-info{server_flags} -s {summary_info_filename} -d {psept_filename} -o {psept_filename} & jpid{process_counter["jpid_monitor_count"]}=$!')

    return post_wait_cmds


def get_fifo_name(fifo_dir, producer, producer_id, consumer=''):
    """Build the standardised path for a named pipe (FIFO).

    The naming convention is ``<fifo_dir><producer>_<consumer>_P<id>`` when a
    consumer is specified, or ``<fifo_dir><producer>_P<id>`` otherwise.

    Args:
        fifo_dir (str): Base directory for FIFOs (e.g. ``'fifo/'``).
        producer (str): Run type that produces the stream (e.g. ``'gul'``).
        producer_id (int): Process number used as a suffix (``P<id>``).
        consumer (str): Optional consumer identifier appended between the
            producer and the process id.

    Returns:
        str: The fully-qualified FIFO path.
    """
    if consumer:
        return f'{fifo_dir}{producer}_{consumer}_P{producer_id}'
    else:
        return f'{fifo_dir}{producer}_P{producer_id}'


def do_fifo_exec(producer, producer_id, filename, fifo_dir, action='mkfifo', consumer='') -> str:
    """Write a single FIFO create or remove command to the bash script.

    Args:
        producer (str): Run type that produces the stream.
        producer_id (int): Process number for the FIFO name.
        filename (str): Path to the bash script being generated.
        fifo_dir (str): Base directory for FIFOs.
        action (str): Shell command to execute (``'mkfifo'`` to create,
            ``'rm'`` to remove).
        consumer (str): Optional consumer identifier for the FIFO name.

    Returns:
        str: The FIFO path that was operated on.
    """
    fifo_name = get_fifo_name(fifo_dir, producer, producer_id, consumer)
    print_command(filename, f'{action} {fifo_name}')
    return fifo_name


def do_fifos_exec(runtype, max_process_id, filename, fifo_dir, process_number=None, action='mkfifo', consumer='') -> list:
    """Write FIFO create/remove commands for every process in the range.

    Iterates over all process IDs and emits one ``mkfifo`` (or ``rm``)
    command per process for the given run type.

    Args:
        runtype (str): The run type identifier (e.g. ``'gul'``, ``'il'``).
        max_process_id (int): Upper bound of process IDs.
        filename (str): Path to the bash script being generated.
        fifo_dir (str): Base directory for FIFOs.
        process_number (int or None): If set, only that single process ID
            is used instead of the full range.
        action (str): Shell command (``'mkfifo'`` or ``'rm'``).
        consumer (str): Optional consumer identifier for FIFO names.

    Returns:
        list[str]: The FIFO paths that were operated on.
    """
    fifos = [do_fifo_exec(runtype, process_id, filename, fifo_dir, action, consumer)
             for process_id in process_range(max_process_id, process_number)]
    print_command(filename, '')
    return fifos


def do_fifos_rlcombine(runtype, analysis_settings, max_process_id, filename, fifo_dir='fifo/', process_number=None,
                       consumer_prefix=None, action='mkfifo'):
    if runtype != 'rl':
        raise ValueError('rlcombine tool only supported for `rl` runtype')
    summaries = analysis_settings.get(f'{runtype}_summaries')
    if not summaries:
        return []

    if not consumer_prefix:
        consumer_prefix = ''

    fifos = []
    for process_id in process_range(max_process_id, process_number):
        for summary in summaries:
            if 'id' in summary:
                summary_set = summary['id']
                fifos.append(do_fifo_exec(runtype, process_id, filename,
                                          fifo_dir, action,
                                          f'{consumer_prefix}S{summary_set}_rlcombine'))

    print_command(filename, '')
    return fifos


def do_fifos_calc(runtype, analysis_settings, max_process_id, filename, fifo_dir='fifo/', process_number=None,
                  consumer_prefix=None, action='mkfifo', summarypy_low_memory=False):
    """Write FIFO create/remove commands for all summary and ORD output pipes.

    For every (process, summary) pair this creates:

    * A summary FIFO (and its ``.idx`` companion when leccalc or ALT output
      is enabled **and** ``summarypy_low_memory`` is True — only then will
      ``summarypy -m`` open the ``.idx`` writer that the companion consumer
      reads from).
    * One FIFO per active ORD output type (plt, elt, selt).

    Args:
        runtype (str): The run type identifier.
        analysis_settings (dict): The full analysis settings dictionary.
        max_process_id (int): Upper bound of process IDs.
        filename (str): Path to the bash script being generated.
        fifo_dir (str): Base directory for FIFOs.
        process_number (int or None): If set, restrict to a single process.
        consumer_prefix (str or None): Optional prefix prepended to consumer
            names (used for inuring priority labelling).
        action (str): Shell command (``'mkfifo'`` or ``'rm'``).
        summarypy_low_memory (bool): Whether ``summarypy -m`` will be used.
            Gates creation of the ``.idx`` companion FIFO so we don't leave a
            tee consumer blocked on an unwritten pipe (only the legacy ktools
            ``leccalc``/``aalcalc`` binaries consume that pipe; ``lecpy``/
            ``aalpy`` only read ``.bin`` work files).
    """
    summaries = analysis_settings.get('{}_summaries'.format(runtype))
    if not summaries:
        return []

    if not consumer_prefix:
        consumer_prefix = ''

    fifos = []
    for process_id in process_range(max_process_id, process_number):
        for summary in summaries:
            if 'id' in summary:
                summary_set = summary['id']
                fifos.append(do_fifo_exec(runtype, process_id, filename, fifo_dir, action, f'{consumer_prefix}S{summary_set}_summary'))
                if summarypy_low_memory and (ord_enabled(summary, ORD_LECCALC) or ord_enabled(summary, ORD_ALT_OUTPUT_SWITCHES)):
                    idx_fifo = get_fifo_name(fifo_dir, runtype, process_id, f'{consumer_prefix}S{summary_set}_summary') + '.idx'
                    print_command(filename, f'{action} {idx_fifo}')
                    fifos.append(idx_fifo)

                for ord_type, output_switch in OUTPUT_SWITCHES.items():
                    for ord_table in output_switch.keys():
                        if summary.get('ord_output', {}).get(ord_table):
                            fifos.append(do_fifo_exec(runtype, process_id, filename, fifo_dir, action, f'{consumer_prefix}S{summary_set}_{ord_type}'))
                            break
    return fifos


def create_workfolders(
    runtype,
    analysis_settings,
    filename,
    work_dir='work/',
    inuring_priority=None
):
    """Write ``mkdir -p`` commands for work sub-directories needed by summary consumers.

    Creates directories that ``tee`` will write binary summary data into for
    subsequent aggregation by ``lecpy`` (leccalc) and ``aalpy`` (aalcalc).

    Args:
        runtype (str): The run type identifier (e.g. ``'gul'``, ``'il'``).
        analysis_settings (dict): The full analysis settings dictionary.
        filename (str): Path to the bash script being generated.
        work_dir (str): Root working directory (e.g. ``'work/'``).
        inuring_priority (str or None): Inuring priority label to embed in
            directory names, or None / empty for the final priority.
    """
    summaries = analysis_settings.get('{}_summaries'.format(runtype))
    if not summaries:
        return

    if not inuring_priority:
        inuring_priority = ''

    for summary in summaries:
        if 'id' in summary:
            summary_set = summary['id']

            # EDIT: leccalc and ordleccalc share the same summarycalc binary data
            # only create the workfolders once if either option is selected
            if ord_enabled(summary, ORD_LECCALC):
                print_command(
                    filename,
                    'mkdir -p {}{}_{}S{}_summaryleccalc'.format(work_dir, runtype, inuring_priority, summary_set)
                )

            if summary.get('ord_output', {}).get('alt_period'):
                print_command(
                    filename,
                    'mkdir -p {}{}_{}S{}_summary_palt'.format(work_dir, runtype, inuring_priority, summary_set)
                )

            if summary.get('ord_output', {}).get('alt_meanonly'):
                print_command(
                    filename,
                    'mkdir -p {}{}_{}S{}_summary_altmeanonly'.format(work_dir, runtype, inuring_priority, summary_set)
                )


def do_kats(
    runtype,
    analysis_settings,
    max_process_id,
    filename,
    process_counter,
    work_dir='work/kat/',
    output_dir='output/',
    sort_by_event=False,
    process_number=None,
    inuring_priority=None,
    join_summary_info=False,
    server_flags='',
):
    """Write ``katpy`` concatenation commands to merge per-process ORD files.

    After the main pipeline ``wait`` has completed, per-process binary output
    files sit in the kat work directory.  ``katpy`` reads them all and
    produces a single sorted (or unsorted) output file per summary/ORD-table
    combination.

    Args:
        runtype (str): The run type identifier.
        analysis_settings (dict): The full analysis settings dictionary.
        max_process_id (int): Upper bound of process IDs.
        filename (str): Path to the bash script being generated.
        process_counter (dict): Mutable counter dict tracking background PIDs
            (key ``kpid_monitor_count``).
        work_dir (str): Kat work directory containing per-process files.
        output_dir (str): Directory for final concatenated output files.
        sort_by_event (bool): If True, ``katpy`` sorts output by event id.
        process_number (int or None): If set, restrict to a single process.
        inuring_priority (str or None): Inuring priority label for file names.
        join_summary_info (bool): If True, append ``join-summary-info``
            commands after each concatenation.
        server_flags (str): Progress-update flags from :func:`get_server_flags`
            added to each ``katpy`` and ``join-summary-info`` command.

    Returns:
        bool: True if any ``katpy`` commands were emitted, False otherwise.
    """
    summaries = analysis_settings.get('{}_summaries'.format(runtype))
    if not summaries:
        return False

    if not inuring_priority:
        inuring_priority = ''

    anykats = False
    post_wait_cmds = []
    for summary in summaries:
        if 'id' in summary:
            summary_set = summary['id']
            for ord_type, output_switch in OUTPUT_SWITCHES.items():
                for ord_table, v in output_switch.items():
                    if summary.get('ord_output', {}).get(ord_table):

                        anykats = True

                        cmd = f'katpy{server_flags} {v["kat_flag"]}' if sort_by_event else f'katpy{server_flags} -u {v["kat_flag"]}'
                        outfile_flag = '-o'
                        outfile_ext = 'csv'

                        cmd = f'{cmd} -f bin -i'

                        if summary.get('ord_output', {}).get('parquet_format'):
                            outfile_ext = 'parquet'

                        for process_id in process_range(max_process_id, process_number):
                            cmd = f'{cmd} {work_dir}{runtype}_{inuring_priority}S{summary_set}_{ord_table}_P{process_id}'

                        process_counter['kpid_monitor_count'] += 1
                        csv_outfile = f'{output_dir}{runtype}_{inuring_priority}S{summary_set}_{v["table_name"]}.{outfile_ext}'
                        cmd = f'{cmd} {outfile_flag} {csv_outfile}'
                        cmd = f'{cmd} & kpid{process_counter["kpid_monitor_count"]}=$!'
                        print_command(filename, cmd)

                        if join_summary_info or analysis_settings.get("join_summary_info", False):
                            summary_info_filename = f'{output_dir}{runtype}_S{summary_set}_summary-info.{outfile_ext}'
                            process_counter['jpid_monitor_count'] += 1
                            post_wait_cmds.append(
                                f'join-summary-info{server_flags} -s {summary_info_filename} -d {csv_outfile} -o {csv_outfile} & jpid{process_counter["jpid_monitor_count"]}=$!')
    return anykats, post_wait_cmds


def do_summarycalcs(
    runtype,
    analysis_settings,
    process_id,
    filename,
    fifo_dir='fifo/',
    stderr_guard=True,
    num_reinsurance_iterations=0,
    gul_full_correlation=False,
    inuring_priority=None,
    summarypy_low_memory=False,
    rlcombine=False,
):
    """Write a ``summarypy`` command for one process to the bash script.

    Reads the per-process run-type FIFO and fans the stream out to one
    summary FIFO per summary set defined in the analysis settings.

    Args:
        runtype (str): The run type identifier (e.g. ``'gul'``, ``'il'``).
        analysis_settings (dict): The full analysis settings dictionary.
        process_id (int): The process number for this command.
        filename (str): Path to the bash script being generated.
        fifo_dir (str): Base directory for FIFOs.
        stderr_guard (bool): If True, wrap the command in a sub-shell that
            redirects stderr to the log.
        num_reinsurance_iterations (int): Total number of reinsurance
            iterations (used for directory switching).
        gul_full_correlation (bool): If True, read from the
            ``_sumcalc`` FIFO variant used by the full-correlation path.
        inuring_priority (dict or None): Inuring priority dict with keys
            ``'text'`` and ``'level'``, or None for non-reinsurance runs.
        summarypy_low_memory (bool): If True, append the ``-m`` flag to
            ``summarypy`` so it writes a ``.idx`` side-file alongside each
            summary stream. The ``.idx`` is consumed by the legacy ktools
            ``leccalc`` and ``aalcalc`` binaries via the parallel ``tee``
            chain (see ``do_tees``). The Python aggregators (``lecpy``,
            ``aalpy``, ``eltpy``, ``pltpy``) glob ``*.bin`` work files and
            do not read ``.idx`` -- so they don't require this flag.
        rlcombine (bool): If True, write the ``summarypy -s`` streams that ``rlcombine``
            reads for each inuring priority (``rl`` runtype only).

    Raises:
        ValueError: if rlcombine is set for a runtype other than ``rl``
    """
    summaries = analysis_settings.get('{}_summaries'.format(runtype))
    if not summaries:
        return

    if rlcombine and runtype != RUNTYPE_REINSURANCE_GROSS_LOSS:
        raise ValueError('rlcombine only supported for the rl runtype')

    if process_id == 1:
        print_command(filename, '')

    summarycalc_switch = f'-t {runtype}'

    summarycalc_directory_switch = ""
    inuring_priority_text = ''   # Only relevant for reinsurance
    if runtype == RUNTYPE_REINSURANCE_LOSS or runtype == RUNTYPE_REINSURANCE_GROSS_LOSS:
        if inuring_priority.get('level'):
            summarycalc_directory_switch = f"-p {os.path.join('input', 'RI_' + str(inuring_priority['level']))}"
            # Text field for final inuring priority is empty string
            inuring_priority_text = inuring_priority['text']

    input_filename_component = ''
    if gul_full_correlation:
        input_filename_component = '_sumcalc'

    cmd = 'summarypy'

    if rlcombine:
        flag_switch = ' -s'
        output_suffix = 'rlcombine'
    else:
        flag_switch = ' -m' if summarypy_low_memory else ''
        output_suffix = 'summary'

    cmd = f'{cmd}{flag_switch} {summarycalc_switch} {summarycalc_directory_switch}'
    for summary in summaries:
        if 'id' in summary:
            summary_set = summary['id']
            cmd = '{0} -{1} {4}{2}_{5}S{1}_{6}_P{3}'.format(
                cmd, summary_set, runtype, process_id, fifo_dir,
                inuring_priority_text, output_suffix
            )

    cmd = '{0} < {1}{2}{3}_{5}P{4}'.format(
        cmd, fifo_dir, runtype, input_filename_component, process_id,
        inuring_priority_text
    )
    cmd = '( {0} ) 2>> $LOG_DIR/stderror.err  &'.format(cmd) if stderr_guard else '{0} &'.format(cmd)      # Wrap in subshell and pipe stderr to file
    print_command(filename, cmd)


def do_rlcombine(
    analysis_settings,
    process_id,
    filename,
    process_counter,
    combine_levels,
    passthrough_levels,
    fifo_dir='fifo/',
    stderr_guard=True,
    summarypy_low_memory=False,
):
    runtype = RUNTYPE_REINSURANCE_GROSS_LOSS
    summaries = analysis_settings.get('{}_summaries'.format(runtype))
    if not summaries:
        return

    if process_id == 1:
        print_command(filename, '')

    input_index_map = {ip["level"]: i for i, ip in enumerate(combine_levels)}
    static_paths = ' '.join(os.path.join('input', f'RI_{ip["level"]}') for ip in combine_levels)

    for summary in summaries:
        if 'id' not in summary:
            continue

        summary_set = summary['id']
        inputs = ' '.join(get_fifo_name(fifo_dir, runtype, process_id,
                                        f"{ip['text']}S{summary_set}_rlcombine") for ip in combine_levels)

        output = get_fifo_name(fifo_dir, runtype, process_id, f"S{summary_set}_summary")
        cmd = f"rlcombine -i {inputs} -p {static_paths} -o {output}"

        if passthrough_levels:
            intermediates = []
            for ip in passthrough_levels:
                intermediates.append(f"{input_index_map[ip['level']]}=" +
                                     get_fifo_name(fifo_dir, runtype,
                                                   process_id,
                                                   f"{ip['text']}S{summary_set}_summary"))

            cmd = f"{cmd} -I {' '.join(intermediates)}"

        if summarypy_low_memory and (ord_enabled(summary, ORD_LECCALC) or ord_enabled(summary, ORD_ALT_OUTPUT_SWITCHES)):
            cmd = f"{cmd} -m"

        process_counter['pid_monitor_count'] += 1
        if stderr_guard:
            cmd = f'( {cmd} ) 2>> $LOG_DIR/stderror.err & pid{process_counter["pid_monitor_count"]}=$!'
        else:
            cmd = f'{cmd} & pid{process_counter["pid_monitor_count"]}=$!'
        print_command(filename, cmd)


def do_ri_final_output(filename,
                       analysis_settings,
                       num_reinsurance_iterations,
                       output_dir='output/'
                       ):
    final_text = f'{INTERMEDIATE_INURING_PRIORITY_PREFIX}{num_reinsurance_iterations}_'
    final_requested = num_reinsurance_iterations in analysis_settings.get('ri_inuring_priorities', [])

    action = 'cp' if final_requested else 'mv'
    src_prefix = f'{output_dir}{RUNTYPE_REINSURANCE_LOSS}_{final_text}'
    dst_prefix = f'{output_dir}{RUNTYPE_REINSURANCE_LOSS}_'

    print_command(filename, '')
    print_command(filename, f'# --- ri final output {"copy" if final_requested else "rename"}')
    print_command(filename, f'for f in {src_prefix}*; do')
    print_command(filename, f'    if [ -e "$f" ]; then {action} "$f" "{dst_prefix}${{f#{src_prefix}}}"; fi')
    print_command(filename, 'done')


def do_tees(
    runtype,
    analysis_settings,
    process_id,
    filename,
    process_counter,
    fifo_dir='fifo/',
    work_dir='work/',
    inuring_priority=None,
    summarypy_low_memory=False,
):
    """Write ``tee`` commands that fan each summary stream to ORD and work FIFOs.

    For each summary set, a ``tee`` reads from the summary FIFO and
    duplicates the stream to:

    * ORD output FIFOs (for ``eltpy``/``pltpy`` consumers).
    * Work-folder binary files (for ``aalpy``/``lecpy`` post-wait processing).

    When ``summarypy_low_memory`` is True and leccalc or ALT output is
    enabled, a companion ``.idx`` tee is also emitted. Only the legacy ktools
    ``leccalc``/``aalcalc`` binaries consume the ``.idx`` chain; ``lecpy`` and
    ``aalpy`` only glob ``*.bin`` work files and don't need it.

    Args:
        runtype (str): The run type identifier.
        analysis_settings (dict): The full analysis settings dictionary.
        process_id (int): The process number.
        filename (str): Path to the bash script being generated.
        process_counter (dict): Mutable counter dict tracking background PIDs
            (key ``pid_monitor_count``).
        fifo_dir (str): Base directory for FIFOs.
        work_dir (str): Root working directory.
        inuring_priority (str or None): Inuring priority label for file and
            FIFO names, or None / empty for the final priority.
        summarypy_low_memory (bool): Whether ``summarypy -m`` is being used.
            When False the ``.idx`` companion is skipped to avoid leaving a
            tee blocked on a pipe nothing writes to.
    """
    summaries = analysis_settings.get('{}_summaries'.format(runtype))
    if not summaries:
        return

    if not inuring_priority:
        inuring_priority = ''

    if process_id == 1:
        print_command(filename, '')

    for summary in summaries:
        if 'id' in summary:
            process_counter['pid_monitor_count'] += 1
            summary_set = summary['id']

            emit_idx = summarypy_low_memory and (ord_enabled(summary, ORD_LECCALC) or ord_enabled(summary, ORD_ALT_OUTPUT_SWITCHES))

            cmd = f'tee < {get_fifo_name(fifo_dir, runtype, process_id, f"{inuring_priority}S{summary_set}_summary")}'
            if emit_idx:
                cmd_idx = cmd + '.idx'

            for ord_type, output_switch in OUTPUT_SWITCHES.items():
                for ord_table in output_switch.keys():
                    if summary.get('ord_output', {}).get(ord_table):
                        cmd = f'{cmd} {get_fifo_name(fifo_dir, runtype, process_id, f"{inuring_priority}S{summary_set}_{ord_type}")}'
                        break

            if summary.get('ord_output', {}).get('alt_period'):
                aalcalc_ord_out = f'{work_dir}{runtype}_{inuring_priority}S{summary_set}_summary_palt/P{process_id}'
                cmd = f'{cmd} {aalcalc_ord_out}.bin'
                if emit_idx:
                    cmd_idx = f'{cmd_idx} {aalcalc_ord_out}.idx'

            if summary.get('ord_output', {}).get('alt_meanonly'):
                aalcalcmeanonly_ord_out = f'{work_dir}{runtype}_{inuring_priority}S{summary_set}_summary_altmeanonly/P{process_id}'
                cmd = f'{cmd} {aalcalcmeanonly_ord_out}.bin'

            # leccalc and ordleccalc share the same summarycalc binary data
            # only create the workfolders once if either option is selected
            if ord_enabled(summary, ORD_LECCALC):
                leccalc_out = f'{work_dir}{runtype}_{inuring_priority}S{summary_set}_summaryleccalc/P{process_id}'
                cmd = f'{cmd} {leccalc_out}.bin'
                if emit_idx:
                    cmd_idx = f'{cmd_idx} {leccalc_out}.idx'

            cmd = '{} > /dev/null & pid{}=$!'.format(cmd, process_counter['pid_monitor_count'])
            print_command(filename, cmd)
            if emit_idx:
                process_counter['pid_monitor_count'] += 1
                cmd_idx = '{} > /dev/null & pid{}=$!'.format(cmd_idx, process_counter['pid_monitor_count'])
                print_command(filename, cmd_idx)


def do_ord(
    runtype,
    analysis_settings,
    process_id,
    filename,
    process_counter,
    fifo_dir='fifo/',
    work_dir='work/',
    stderr_guard=True,
    inuring_priority=None,
):
    """Write ORD output consumer commands (``eltpy``, ``pltpy``) for one process.

    For each summary set and each active ORD output type, reads from the
    corresponding FIFO and writes per-process binary output files into the
    kat work directory for later concatenation by ``katpy``.

    Args:
        runtype (str): The run type identifier.
        analysis_settings (dict): The full analysis settings dictionary.
        process_id (int): The process number.
        filename (str): Path to the bash script being generated.
        process_counter (dict): Mutable counter dict tracking background PIDs.
        fifo_dir (str): Base directory for FIFOs.
        work_dir (str): Root working directory (kat sub-directory is used).
        stderr_guard (bool): If True, wrap commands in a sub-shell that
            redirects stderr to the log.
        inuring_priority (str or None): Inuring priority label for file and
            FIFO names.
    """
    summaries = analysis_settings.get('{}_summaries'.format(runtype))
    if not summaries:
        return

    if not inuring_priority:
        inuring_priority = ''

    if process_id == 1:
        print_command(filename, '')

    for summary in summaries:
        if 'id' in summary:
            summary_set = summary['id']
            for ord_type, output_switch in OUTPUT_SWITCHES.items():
                cmd = ''
                fifo_out_name = ''

                skip_line = True
                for ord_table, flag_proc in output_switch.items():
                    if summary.get('ord_output', {}).get(ord_table):

                        if process_id != 1 and skip_line:
                            cmd += f' {flag_proc["skip_header_flag"]}'
                            skip_line = False

                        if summary.get('ord_output', {}).get('parquet_format'):
                            cmd += f' {flag_proc["csv_flag"]}'
                        else:
                            cmd += f' {flag_proc["csv_flag"]}'

                        fifo_out_name = get_fifo_name(f'{work_dir}kat/', runtype, process_id, f'{inuring_priority}S{summary_set}_{ord_table}')
                        cmd = f'{cmd} {fifo_out_name}'

                if cmd:
                    fifo_in_name = get_fifo_name(fifo_dir, runtype, process_id, f'{inuring_priority}S{summary_set}_{ord_type}')
                    cmd = f'{cmd} < {fifo_in_name}'
                    process_counter['pid_monitor_count'] += 1

                    # Add binary output flag for ELTpy and PLTpy, will be converted to csv during kats
                    cmd = f'{flag_proc["executable"]} -E bin {cmd}'

                    if stderr_guard:
                        cmd = f'( {cmd} ) 2>> $LOG_DIR/stderror.err & pid{process_counter["pid_monitor_count"]}=$!'
                    else:
                        cmd = f'{cmd} & pid{process_counter["pid_monitor_count"]}=$!'

                    print_command(filename, cmd)


def get_valid_reinsurance_levels(requested_levels, num_reinsurance_iterations):
    """Keep the requested RI levels that exist, without duplicates.

    Args:
        requested_levels (list): RI levels requested in ``ri_inuring_priorities`` or ``rl_inuring_priorities``.
        num_reinsurance_iterations (int): Total number of reinsurance iterations.

    Returns:
        list[int]: Sorted levels between 1 and ``num_reinsurance_iterations``.
    """
    return sorted({int(level) for level in requested_levels if 1 <= int(level) <= num_reinsurance_iterations})


def get_reinsurance_inuring_priorities(analysis_settings,
                                       num_reinsurance_iterations,
                                       perspective='ri', all_layers=False,
                                       include_final=True):
    """Build the list of inuring priority dicts for reinsurance net and gross loss.

    Returns intermediate inuring priorities specified in the analysis settings
    plus the final priority (the full reinsurance iteration count).

    Args:
        analysis_settings (dict): The full analysis settings dictionary,
            checked for the ``'r{i,l}_inuring_priorities'`` key.
        num_reinsurance_iterations (int): Total number of reinsurance
            iterations.
        perspective (str): ``'ri'`` for net loss or ``'rl'`` for the reinsurer's
            loss, selecting ``ri_inuring_priorities`` or ``rl_inuring_priorities``.
        all_layers (bool): If True return every iteration instead of the
            requested inuring priorities.
        include_final (bool): If True add the final iteration when it is not
            already included.

    Returns:
        list[dict]: Each dict has ``'text'`` (file-name prefix) and
        ``'level'`` (iteration number) keys.
    """
    if all_layers:
        intermediate_inuring_priorities = list(range(1, num_reinsurance_iterations + 1))
    else:
        intermediate_inuring_priorities = get_valid_reinsurance_levels(
            analysis_settings.get(f'{perspective}_inuring_priorities', []), num_reinsurance_iterations)

    if include_final and num_reinsurance_iterations not in intermediate_inuring_priorities:
        intermediate_inuring_priorities.append(num_reinsurance_iterations)

    reins_inuring_priorities = [
        {
            'text': INTERMEDIATE_INURING_PRIORITY_PREFIX + str(inuring_priority) + '_',
            'level': inuring_priority
        } for inuring_priority in intermediate_inuring_priorities
    ]

    return reins_inuring_priorities


def get_rl_output_levels(analysis_settings, num_reinsurance_iterations):
    """Build the list of reinsurance gross loss (RL) levels that produce outputs.

    These are the inuring priorities requested in ``rl_inuring_priorities``
    (passed through ``rlcombine`` as ``rl_IP{i}_S{j}``) followed by the final
    combined output (``rl_S{j}``), which has an empty ``'text'`` prefix.

    Each pass-through level is a single RI layer. ``bash_params`` converts an
    OED inuring priority in ``rl_inuring_priorities`` to every layer of that
    priority (for example LOC and ACC treaties at the same priority), so each
    layer is written on its own.

    Args:
        analysis_settings (dict): The full analysis settings dictionary.
        num_reinsurance_iterations (int): Total number of reinsurance
            iterations.

    Returns:
        list[dict]: Each dict has ``'text'`` (file-name prefix) and
        ``'level'`` keys. The final combined output has ``'level'``
        ``num_reinsurance_iterations + 1``.
    """
    passthrough_levels = get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations,
                                                            perspective='rl', include_final=False)
    return passthrough_levels + [{'text': '', 'level': num_reinsurance_iterations + 1}]


def rl(
    analysis_settings,
    max_process_id,
    filename,
    process_counter,
    num_reinsurance_iterations,
    fifo_dir='fifo/',
    work_dir='work/',
    stderr_guard=True,
    process_number=None,
    summarypy_low_memory=False,
):
    """Write all reinsurance gross loss (RL) consumer commands.

    Iterates over each RL inuring priority and emits ``do_ord``, ``do_tees``,
    and ``do_summarycalcs`` commands for every process.

    Args:
        analysis_settings (dict): The full analysis settings dictionary.
        max_process_id (int): Upper bound of process IDs.
        filename (str): Path to the bash script being generated.
        process_counter (dict): Mutable counter dict tracking background PIDs.
        num_reinsurance_iterations (int): Total number of reinsurance
            iterations.
        fifo_dir (str): Base directory for FIFOs.
        work_dir (str): Root working directory.
        stderr_guard (bool): If True, wrap commands in a sub-shell that
            redirects stderr to the log.
        process_number (int or None): If set, restrict to a single process.
        summarypy_low_memory (bool): Enable summarypy ``-m`` (write ``.idx``
            side-files for downstream seek-by-event consumers).
    """
    combine_levels = get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations,
                                                        perspective='rl', all_layers=True)
    passthrough_levels = get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations,
                                                            perspective='rl', include_final=False)

    for inuring_priority in get_rl_output_levels(analysis_settings, num_reinsurance_iterations):
        for process_id in process_range(max_process_id, process_number):
            do_ord(
                RUNTYPE_REINSURANCE_GROSS_LOSS, analysis_settings, process_id,
                filename, process_counter, fifo_dir, work_dir, stderr_guard,
                inuring_priority=inuring_priority['text']
            )

        for process_id in process_range(max_process_id, process_number):
            do_tees(
                RUNTYPE_REINSURANCE_GROSS_LOSS, analysis_settings, process_id,
                filename, process_counter, fifo_dir, work_dir,
                inuring_priority=inuring_priority['text'],
                summarypy_low_memory=summarypy_low_memory,
            )

    for process_id in process_range(max_process_id, process_number):
        do_rlcombine(
            analysis_settings=analysis_settings,
            process_id=process_id,
            filename=filename,
            process_counter=process_counter,
            combine_levels=combine_levels,
            passthrough_levels=passthrough_levels,  # requested IP levels
            fifo_dir=fifo_dir,
            stderr_guard=stderr_guard,
            summarypy_low_memory=summarypy_low_memory,
        )

    for inuring_priority in combine_levels:
        for process_id in process_range(max_process_id, process_number):
            do_summarycalcs(
                runtype=RUNTYPE_REINSURANCE_GROSS_LOSS,
                analysis_settings=analysis_settings,
                process_id=process_id,
                filename=filename,
                fifo_dir=fifo_dir,
                stderr_guard=stderr_guard,
                num_reinsurance_iterations=num_reinsurance_iterations,
                inuring_priority=inuring_priority,
                rlcombine=True
            )


def ri(
    analysis_settings,
    max_process_id,
    filename,
    process_counter,
    num_reinsurance_iterations,
    fifo_dir='fifo/',
    work_dir='work/',
    stderr_guard=True,
    process_number=None,
    summarypy_low_memory=False,
    final_only=False,
):
    """Write all reinsurance net loss (RI) consumer commands.

    Iterates over each RI inuring priority and emits ``do_ord``, ``do_tees``,
    and ``do_summarycalcs`` commands for every process.

    Args:
        analysis_settings (dict): The full analysis settings dictionary.
        max_process_id (int): Upper bound of process IDs.
        filename (str): Path to the bash script being generated.
        process_counter (dict): Mutable counter dict tracking background PIDs.
        num_reinsurance_iterations (int): Total number of reinsurance
            iterations.
        fifo_dir (str): Base directory for FIFOs.
        work_dir (str): Root working directory.
        stderr_guard (bool): If True, wrap commands in a sub-shell that
            redirects stderr to the log.
        process_number (int or None): If set, restrict to a single process.
        summarypy_low_memory (bool): Enable summarypy ``-m`` (write ``.idx``
            side-files for downstream seek-by-event consumers).
        final_only (bool): If True only the final inuring priority is
            consumed, as for fully correlated outputs.
    """
    inuring_priorities = get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations)
    if final_only:
        inuring_priorities = inuring_priorities[-1:]

    for inuring_priority in inuring_priorities:

        for process_id in process_range(max_process_id, process_number):
            do_ord(
                RUNTYPE_REINSURANCE_LOSS, analysis_settings, process_id,
                filename, process_counter, fifo_dir, work_dir, stderr_guard,
                inuring_priority=inuring_priority['text']
            )

        for process_id in process_range(max_process_id, process_number):
            do_tees(
                RUNTYPE_REINSURANCE_LOSS, analysis_settings, process_id,
                filename, process_counter, fifo_dir, work_dir,
                inuring_priority=inuring_priority['text'],
                summarypy_low_memory=summarypy_low_memory,
            )

        # TODO => insert server here

        for process_id in process_range(max_process_id, process_number):
            do_summarycalcs(
                runtype=RUNTYPE_REINSURANCE_LOSS,
                analysis_settings=analysis_settings,
                process_id=process_id,
                filename=filename,
                fifo_dir=fifo_dir,
                stderr_guard=stderr_guard,
                num_reinsurance_iterations=num_reinsurance_iterations,
                inuring_priority=inuring_priority,
                summarypy_low_memory=summarypy_low_memory,
            )


def il(analysis_settings, max_process_id, filename, process_counter, fifo_dir='fifo/', work_dir='work/', stderr_guard=True,
       process_number=None, summarypy_low_memory=False):
    """Write all insured loss (IL) consumer commands.

    Emits ``do_ord``, ``do_tees``, and ``do_summarycalcs`` commands for every
    process in the range.

    Args:
        analysis_settings (dict): The full analysis settings dictionary.
        max_process_id (int): Upper bound of process IDs.
        filename (str): Path to the bash script being generated.
        process_counter (dict): Mutable counter dict tracking background PIDs.
        fifo_dir (str): Base directory for FIFOs.
        work_dir (str): Root working directory.
        stderr_guard (bool): If True, wrap commands in a sub-shell that
            redirects stderr to the log.
        process_number (int or None): If set, restrict to a single process.
        summarypy_low_memory (bool): Enable summarypy ``-m``.
    """
    for process_id in process_range(max_process_id, process_number):
        do_ord(RUNTYPE_INSURED_LOSS, analysis_settings, process_id, filename,
               process_counter, fifo_dir, work_dir, stderr_guard)

    for process_id in process_range(max_process_id, process_number):
        do_tees(RUNTYPE_INSURED_LOSS, analysis_settings, process_id, filename, process_counter, fifo_dir, work_dir,
                summarypy_low_memory=summarypy_low_memory)

    for process_id in process_range(max_process_id, process_number):
        do_summarycalcs(
            runtype=RUNTYPE_INSURED_LOSS,
            analysis_settings=analysis_settings,
            process_id=process_id,
            filename=filename,
            fifo_dir=fifo_dir,
            stderr_guard=stderr_guard,
            summarypy_low_memory=summarypy_low_memory,
        )


def do_gul(
    analysis_settings,
    max_process_id,
    filename,
    process_counter,
    fifo_dir='fifo/',
    work_dir='work/',
    stderr_guard=True,
    process_number=None,
    summarypy_low_memory=False,
):
    """Write all ground-up loss (GUL) consumer commands.

    Emits ``do_ord``, ``do_tees``, and ``do_summarycalcs`` commands for every
    process in the range.

    Args:
        analysis_settings (dict): The full analysis settings dictionary.
        max_process_id (int): Upper bound of process IDs.
        filename (str): Path to the bash script being generated.
        process_counter (dict): Mutable counter dict tracking background PIDs.
        fifo_dir (str): Base directory for FIFOs.
        work_dir (str): Root working directory.
        stderr_guard (bool): If True, wrap commands in a sub-shell that
            redirects stderr to the log.
        process_number (int or None): If set, restrict to a single process.
        summarypy_low_memory (bool): Enable summarypy ``-m``.
    """
    for process_id in process_range(max_process_id, process_number):
        do_ord(RUNTYPE_GROUNDUP_LOSS, analysis_settings, process_id, filename,
               process_counter, fifo_dir, work_dir, stderr_guard)

    for process_id in process_range(max_process_id, process_number):
        do_tees(RUNTYPE_GROUNDUP_LOSS, analysis_settings, process_id, filename, process_counter, fifo_dir, work_dir,
                summarypy_low_memory=summarypy_low_memory)

    for process_id in process_range(max_process_id, process_number):
        do_summarycalcs(
            runtype=RUNTYPE_GROUNDUP_LOSS,
            analysis_settings=analysis_settings,
            process_id=process_id,
            filename=filename,
            fifo_dir=fifo_dir,
            stderr_guard=stderr_guard,
            summarypy_low_memory=summarypy_low_memory,
        )


def do_waits(wait_variable, wait_count, filename):
    """Add waits to the script

    Args:
        wait_variable (str): The type of wait
        wait_count (int): The number of processes to wait for
        filename (str): Script to add waits to
    """
    if wait_count > 0:
        cmd = 'exec_wait'
        for pid in range(1, wait_count + 1):
            cmd = '{} ${}{}'.format(cmd, wait_variable, pid)

        print_command(filename, cmd)
        print_command(filename, '')


def do_pwaits(filename, process_counter):
    """Add pwaits to the script"""
    do_waits('pid', process_counter['pid_monitor_count'], filename)


def do_awaits(filename, process_counter):
    """Add awaits to the script"""
    do_waits('apid', process_counter['apid_monitor_count'], filename)


def do_lwaits(filename, process_counter):
    """Add lwaits to the script"""
    do_waits('lpid', process_counter['lpid_monitor_count'], filename)


def do_kwaits(filename, process_counter):
    """Add kwaits to the script"""
    do_waits('kpid', process_counter['kpid_monitor_count'], filename)


def do_jwaits(filename, process_counter):
    """Add jwaits to the script (join-summary-info processes)"""
    do_waits('jpid', process_counter['jpid_monitor_count'], filename)


def get_getmodel_cmd(
        number_of_samples,
        gul_threshold,
        use_random_number_file,
        gul_alloc_rule,
        item_output,
        process_id,
        max_process_id,
        correlated_output,
        eve_shuffle_flag,
        modelpy_server=False,
        peril_filter=[],
        gulmc=False,
        gul_random_generator=2,
        gulmc_effective_damageability=False,
        gulmc_vuln_cache_size=200,
        model_df_engine='oasis_data_manager.df_reader.reader.OasisPandasReader',
        dynamic_footprint=False,
        section_merge=SECTION_MERGE_DEFAULT,
        **kwargs):
    """Gets the GUL pipeline command (gulpy/gulmc) for a single process

    Args:
        number_of_samples (int): The number of samples to run
        gul_threshold (float): The GUL threshold to use
        use_random_number_file (bool): flag to use the random number file
        gul_alloc_rule (int): back allocation rule for gulcalc
        item_output (str): The item output
        process_id (int): The number of this process, passed to evepy as the partition to run
        max_process_id (int): The total number of processes, passed to evepy as the partition count
        correlated_output (str): Redirection appended to the command when correlated output is
            requested, empty otherwise
        eve_shuffle_flag (str): The event shuffling rule
        modelpy_server (bool): if True, run against the 'TCP' ipc data server
        peril_filter (list): list of perils to include (all included if empty)
        gulmc (bool): if True, use the combined gulmc command, else 'modelpy | gulpy'
        gul_random_generator (int): random number generator to use in gulmc or gulpy
            (0: Mersenne-Twister, 1: Latin Hypercube, 2: Latin Hypercube on Philox4x32-7)
        gulmc_effective_damageability (bool): if True, use the effective damageability to draw loss
            samples instead of the full Monte Carlo method
        gulmc_vuln_cache_size (int): size in MB of the cache for the vulnerability calculations
        model_df_engine (str): The engine to use when loading dataframes
        dynamic_footprint (bool): if True, enable dynamic footprint processing
        section_merge (str): dynamic footprint section merge option, passed to gulmc (modelpy
            cannot run a dynamic footprint)
        **kwargs: additional keyword arguments, accepted and ignored so that callers can forward
            the whole bash_params dict

    Returns:
        The generated getmodel command
    """
    # events
    cmd = f'evepy {eve_shuffle_flag}{process_id} {max_process_id} | '

    # ground up
    if gulmc is True:
        gulcmd = get_gulcmd(
            gulmc, gul_random_generator, gulmc_effective_damageability,
            gulmc_vuln_cache_size, modelpy_server, peril_filter, model_df_engine=model_df_engine,
            dynamic_footprint=dynamic_footprint, section_merge=section_merge
        )
        cmd += f'{gulcmd} -S{number_of_samples} -L{gul_threshold}'

    else:
        modelcmd = get_modelcmd(modelpy_server, peril_filter)
        gulcmd = get_gulcmd(gulmc, gul_random_generator, False, 0, False, 0, model_df_engine=model_df_engine)
        cmd += f'{modelcmd} | {gulcmd} -S{number_of_samples} -L{gul_threshold}'

    cmd = '{} -a{}'.format(cmd, gul_alloc_rule)
    cmd = '{} {}'.format(cmd, item_output)

    return cmd


def add_pid_to_shell_command(cmd, process_counter):
    """Add a variable to the end of a command in order to track the ID of the process executing it.
    Each time this function is called, the counter `process_counter` is incremented.

    Args:
        cmd (str): the command whose process ID is to be stored in a variable.
        process_counter (Counter or dict): the number of process IDs that are being tracked.

    Returns:
        cmd (str): the updated command string.
    """
    process_counter["pid_monitor_count"] += 1
    cmd = f'{cmd} pid{process_counter["pid_monitor_count"]}=$!'

    return cmd


def get_main_cmd_ri_stream(
    cmd,
    process_id,
    il_output,
    il_alloc_rule,
    ri_alloc_rule,
    num_reinsurance_iterations,
    fifo_dir='fifo/',
    stderr_guard=True,
    from_file=False,
    fmpy_low_memory=False,
    fmpy_sort_output=False,
    step_flag='',
    process_counter=None,
    ri_inuring_priorities=None,
    rl_inuring_priorities=None
):
    """Gets the fmpy command for the reinsurance stream

    Args:
        cmd (str): either gulcalc command stream or correlated output file
        process_id (int): ID corresponding to thread
        il_output (bool): If insured loss outputs required
        il_alloc_rule (int): insured loss allocation rule for fmcalc
        ri_alloc_rule (int): reinsurance allocation rule for fmcalc
        num_reinsurance_iterations (int): number of reinsurance iterations
        fifo_dir (str): path to fifo directory
        stderr_guard (bool): send stderr output to log file
        from_file (bool): must be true if cmd is a file and false if it can be piped
        fmpy_low_memory (bool): use memory map instead of RAM to store the loss array
        fmpy_sort_output (bool): order fmpy output by item_id
        step_flag (str): step policy flag appended to the first fmpy call
        process_counter (Counter or dict): if given, the process ID of the command is tracked in it
        ri_inuring_priorities (dict): Inuring priorities where net output has been requested
        rl_inuring_priorities (dict): Inuring priorities where gross output has been requested

    Returns:
        str: the assembled reinsurance stream command
    """
    if from_file:
        main_cmd = f'{get_fmcmd(fmpy_low_memory, fmpy_sort_output)} -a{il_alloc_rule}{step_flag} < {cmd}'
    else:
        main_cmd = f'{cmd} | {get_fmcmd(fmpy_low_memory, fmpy_sort_output)} -a{il_alloc_rule}{step_flag}'

    if il_output:
        main_cmd += f" | tee {get_fifo_name(fifo_dir, RUNTYPE_INSURED_LOSS, process_id)}"

    for i in range(1, num_reinsurance_iterations + 1):
        main_cmd += f" | {get_fmcmd(fmpy_low_memory, fmpy_sort_output)} -a{ri_alloc_rule} -p {os.path.join('input', 'RI_' + str(i))}"
        if rl_inuring_priorities:   # If rl output is requested then produce gross output at all inuring priorities
            main_cmd += f" -o {get_fifo_name(fifo_dir, RUNTYPE_REINSURANCE_GROSS_LOSS, process_id, consumer=rl_inuring_priorities[i].rstrip('_'))}"
        if i < num_reinsurance_iterations:   # Net output required to process next inuring priority
            main_cmd += ' -n -'
        if i in ri_inuring_priorities.keys():
            if i == num_reinsurance_iterations:   # Final inuring priority always produces net output if ri output requested
                ri_fifo_name = get_fifo_name(fifo_dir, RUNTYPE_REINSURANCE_LOSS, process_id,
                                             consumer=ri_inuring_priorities[i].rstrip('_'))
                main_cmd += f" -n - > {ri_fifo_name}"
            else:
                main_cmd += f" | tee {get_fifo_name(fifo_dir, RUNTYPE_REINSURANCE_LOSS, process_id, consumer=ri_inuring_priorities[i].rstrip('_'))}"

    main_cmd = f'( {main_cmd} ) 2>> $LOG_DIR/stderror.err' if stderr_guard else f'{main_cmd}'
    main_cmd = f'( {main_cmd} ) &'

    if process_counter is not None:
        main_cmd = add_pid_to_shell_command(main_cmd, process_counter)

    return main_cmd


def get_main_cmd_il_stream(
    cmd,
    process_id,
    il_alloc_rule,
    fifo_dir='fifo/',
    stderr_guard=True,
    from_file=False,
    fmpy_low_memory=False,
    fmpy_sort_output=False,
    step_flag='',
    process_counter=None,
):
    """Gets the fmpy command for the insured losses stream

    Args:
        cmd (str): either gulcalc command stream or correlated output file
        process_id (int): ID corresponding to thread
        il_alloc_rule (int): insured loss allocation rule for fmcalc
        fifo_dir (str): path to fifo directory
        stderr_guard (bool): send stderr output to log file
        from_file (bool): must be true if cmd is a file and false if it can be piped
        fmpy_low_memory (bool): use memory map instead of RAM to store the loss array
        fmpy_sort_output (bool): order fmpy output by item_id
        step_flag (str): step policy flag appended to the fmpy call
        process_counter (Counter or dict): if given, the process ID of the command is tracked in it

    Returns:
        generated fmcalc command as str
    """
    il_fifo_name = get_fifo_name(fifo_dir, RUNTYPE_INSURED_LOSS, process_id)

    if from_file:
        main_cmd = f'{get_fmcmd(fmpy_low_memory, fmpy_sort_output)} -a{il_alloc_rule}{step_flag} < {cmd} > {il_fifo_name}'
    else:
        # need extra space at the end to pass test
        main_cmd = f'{cmd} | {get_fmcmd(fmpy_low_memory, fmpy_sort_output)} -a{il_alloc_rule}{step_flag} > {il_fifo_name} '

    main_cmd = f'( {main_cmd} ) 2>> $LOG_DIR/stderror.err' if stderr_guard else f'{main_cmd}'
    main_cmd = f'( {main_cmd} ) &'

    if process_counter is not None:
        main_cmd = add_pid_to_shell_command(main_cmd, process_counter)

    return main_cmd


def get_main_cmd_gul_stream(
    cmd,
    process_id,
    fifo_dir='fifo/',
    stderr_guard=True,
    consumer='',
    process_counter=None,
):
    """Gets the command to output ground up losses

    Args:
        cmd (str): either gulcalc command stream or correlated output file
        process_id (int): ID corresponding to thread
        fifo_dir (str): path to fifo directory
        stderr_guard (bool): send stderr output to log file
        consumer (str): optional name of the consumer of the stream
        process_counter (Counter or dict): if given, the process ID of the command is tracked in it

    Returns:
        generated command as str
    """
    gul_fifo_name = get_fifo_name(fifo_dir, RUNTYPE_GROUNDUP_LOSS, process_id, consumer)
    main_cmd = f'{cmd} > {gul_fifo_name} '
    main_cmd = f'( {main_cmd} ) 2>> $LOG_DIR/stderror.err' if stderr_guard else f'{main_cmd}'
    main_cmd = f'( {main_cmd} ) & '

    if process_counter is not None:
        main_cmd = add_pid_to_shell_command(main_cmd, process_counter)

    return main_cmd


def kernel_env(environ=None):
    """Environment for the kernel scripts: os.environ with the running Python's bin directory on PATH.

    The kernel tools (evepy, gulmc, fmpy, oasis_exec_monitor.sh, ...) are installed next to the python running
    oasislmf. Calling a venv's oasislmf by its full path without activating the venv left them off PATH, so every
    command in run_kernel.sh failed and the run hung (#2285). The directory is only added if PATH doesn't
    already contain it, so an activated environment runs exactly as before.
    """
    env = dict(os.environ if environ is None else environ)
    bin_dir = os.path.dirname(sys.executable)
    path_dirs = env.get('PATH', '').split(os.pathsep) if env.get('PATH') else []
    if bin_dir and bin_dir not in path_dirs:
        env['PATH'] = os.pathsep.join([bin_dir] + path_dirs)
    return env


def resolve_custom_gulcalc_cmd(custom_gulcalc_cmd, analysis_settings, path=None):
    """The custom GUL binary this run will use, or None for the built-in pipeline.

    Factored out so a caller can ask *whether* a run is a complex model without building the
    command for it. The answer is frequently not what was configured: a model that sets none of
    gulmc/gulpy/modelpy is picked up by probing PATH for ``<supplier>_<model>_gulcalc``, so a
    check of ``model_custom_gulcalc`` alone misses the common case.

    Args:
        custom_gulcalc_cmd (str or None): explicit custom GUL binary name, or None to infer.
        analysis_settings (dict): used to infer the name from model_supplier_id / model_name_id.
        path (str or None): the PATH to search; defaults to the one the kernel scripts run with
            (see ``kernel_env``), so a binary next to the running python is found.

    Returns:
        str or None: the binary name, or None when the built-in pipeline will run.

    Raises:
        OasisException: if ``custom_gulcalc_cmd`` is explicitly set but not found on PATH.
    """
    if path is None:
        path = kernel_env()['PATH']
    # If `given_gulcalc_cmd` is set then always run as a complex model
    # and raise an exception when not found in PATH
    if custom_gulcalc_cmd:
        if not shutil.which(custom_gulcalc_cmd, path=path):
            raise OasisException(
                'Run error: Custom Gulcalc command "{}" explicitly set but not found in path.'.format(custom_gulcalc_cmd)
            )
        return custom_gulcalc_cmd

    # when not set then fallback to previous behaviour:
    # Check if a custom binary `<supplier>_<model>_gulcalc` exists in PATH
    inferred_gulcalc_cmd = "{}_{}_gulcalc".format(
        analysis_settings.get('model_supplier_id'),
        analysis_settings.get('model_name_id'))
    return inferred_gulcalc_cmd if shutil.which(inferred_gulcalc_cmd, path=path) else None


# splits a line of a kernel script into words: whitespace and the shell operators | & ; ( ) < >
_SHELL_WORD_SEPARATORS = re.compile(r'[\s|&;()<>]+')


def check_kernel_commands_on_path(script_path, path):
    """Raise before a kernel script starts if an oasislmf command it calls is not on its PATH.

    bash doesn't stop at a missing command: it logs "command not found" and carries on, the
    processes at the other ends of that command's FIFOs block forever, and when the missing
    command is ``oasis_exec_monitor.sh`` nothing is left to kill the run, so it hangs (#2285).

    Only commands oasislmf installs are checked (its console scripts and the watchdog), and only
    those this script calls: a gulpy run doesn't need gulmc. System tools such as ``tee`` and
    ``awk``, and commands given by full path, are left to the shell. Comment lines are skipped,
    since the scripts carry commented-out commands such as ``#fmpy ... --create-financial-structure-files``.

    Args:
        script_path (str): the generated kernel script.
        path (str): the PATH the script will run with, i.e. ``kernel_env()['PATH']``.

    Raises:
        OasisException: if any of those commands is not found on ``path``.
    """
    oasis_commands = {ep.name for ep in entry_points(group='console_scripts') if ep.value.startswith('oasislmf.')}
    oasis_commands.add('oasis_exec_monitor.sh')

    words = set()
    with open(script_path) as script:
        for line in script:
            if not line.lstrip().startswith('#'):
                words.update(_SHELL_WORD_SEPARATORS.split(line))

    missing = sorted(cmd for cmd in words & oasis_commands if shutil.which(cmd, path=path) is None)
    if missing:
        raise OasisException(
            f"Run error: {script_path} calls {', '.join(missing)}, not found on its PATH, so the run would hang. "
            f"oasislmf installs these with the Python running it, normally in {os.path.dirname(sys.executable)}. "
            f"Check that oasislmf is fully installed in this environment, or add the directory that holds them to PATH. "
            f"PATH searched: {path}"
        )


# where a complex model's maintainer finds what building packing asks of their gulcalc
PACKING_SUPPORT_DOC_HINT = (
    "See 'Models with their own ground-up binary', under 'samples: buildings in the sample dimension' "
    "on the Disaggregation page of the OasisLMF documentation."
)


def check_custom_gulcalc_can_read_inputs(input_dir, custom_gulcalc_cmd, supports_packing):
    """Refuse building-packed inputs for a custom gulcalc that has not declared it reads them.

    It would emit one block per item and understate every loss by NumberOfBuildings, with no
    error. Called where the gulcalc is finally chosen as well as before the loss step, because a
    supplier_model_runner.py can pass its own, which no setting names.
    """
    if not custom_gulcalc_cmd or supports_packing:
        return
    counts = read_coverage_buildings(input_dir)
    if counts.shape[0] and int(abs(counts['n_building']).max()) > 1:
        raise OasisException(
            f"These inputs are building-packed, but this run uses the custom gulcalc "
            f"'{custom_gulcalc_cmd}', which has not declared that it understands them. It "
            f"would emit one block per item and understate every loss by NumberOfBuildings, "
            f"with no error. Regenerate with --disaggregation items, or set "
            f"custom_gulcalc_supports_packing if this gulcalc does handle packed streams. "
            f"{PACKING_SUPPORT_DOC_HINT}"
        )


def get_complex_model_cmd(custom_gulcalc_cmd, analysis_settings):
    """Return a custom GUL command function for complex (third-party) models.

    If ``custom_gulcalc_cmd`` is explicitly provided it must exist in
    ``PATH``; otherwise the function infers a command name from
    ``<supplier>_<model>_gulcalc`` and checks for its presence.

    Args:
        custom_gulcalc_cmd (str or None): Explicit custom GUL binary name,
            or None to attempt auto-detection.
        analysis_settings (dict): The full analysis settings dictionary
            (used to infer the binary name via ``model_supplier_id`` and
            ``model_name_id``).

    Returns:
        callable or None: A function with the same signature as
        :func:`get_getmodel_cmd` that builds the custom GUL command string,
        or None if no custom binary was found.

    Raises:
        OasisException: If ``custom_gulcalc_cmd`` is explicitly set but
            cannot be found on ``PATH``.
    """
    custom_gulcalc_cmd = resolve_custom_gulcalc_cmd(custom_gulcalc_cmd, analysis_settings)

    if custom_gulcalc_cmd:
        def custom_get_getmodel_cmd(
            number_of_samples,
            gul_threshold,
            use_random_number_file,
            item_output,
            process_id,
            max_process_id,
            gul_alloc_rule,
            stderr_guard,
            **kwargs
        ):
            cmd = "{} -e {} {} -a {} -p {}".format(
                custom_gulcalc_cmd,
                process_id,
                max_process_id,
                os.path.abspath("analysis_settings.json"),
                "input")
            cmd = '{}{}'.format(cmd, item_output)
            if stderr_guard:
                cmd = '({}) 2>> $LOG_DIR/gul_stderror.err'.format(cmd)

            return cmd
    else:
        custom_get_getmodel_cmd = None
    return custom_get_getmodel_cmd


def do_computes(outputs):
    """Execute a list of deferred compute operations.

    Each entry in *outputs* is a dict with keys ``'compute_fun'``,
    ``'compute_args'``, and ``'loss_type'``.  The function calls
    ``compute_fun(**compute_args)`` for every entry, preceded by a
    comment header identifying the loss type.

    Args:
        outputs (list[dict]): Deferred compute descriptors built up by the
            caller (e.g. :func:`create_bash_analysis`).
    """
    if len(outputs) == 0:
        return

    for output in outputs:
        filename = output['compute_args']['filename']
        print_command(filename, '')
        print_command(
            filename,
            '# --- Do {} loss computes ---'.format(output['loss_type'])
        )
        output['compute_fun'](**output['compute_args'])


def get_main_cmd_lb(num_lb, num_in_per_lb, num_out_per_lb, get_input_stream_name, get_output_stream_name, stderr_guard):
    """Yield ``load_balancer`` commands that redistribute streams across FIFOs.

    Each load balancer reads from *num_in_per_lb* input FIFOs and writes to
    *num_out_per_lb* output FIFOs.  Process IDs are assigned sequentially
    across all load balancers.

    Args:
        num_lb (int): Number of load balancer processes.
        num_in_per_lb (int): Number of input FIFOs per load balancer.
        num_out_per_lb (int): Number of output FIFOs per load balancer.
        get_input_stream_name (callable): Function accepting ``producer_id``
            and returning the input FIFO path.
        get_output_stream_name (callable): Function accepting ``producer_id``
            and returning the output FIFO path.
        stderr_guard (bool): If True, wrap commands in a sub-shell that
            redirects stderr to the log.

    Yields:
        str: A shell command string for each load balancer process.
    """
    in_id = 1
    out_id = 1
    for _ in range(num_lb):
        lb_in_l = []
        for _ in range(num_in_per_lb):
            lb_in_fifo_name = get_input_stream_name(producer_id=in_id)
            in_id += 1
            lb_in_l.append(lb_in_fifo_name)
        lb_in = ' '.join(lb_in_l)

        lb_out_l = []
        for _ in range(num_out_per_lb):
            lb_out_fifo_name = get_output_stream_name(producer_id=out_id)
            out_id += 1
            lb_out_l.append(lb_out_fifo_name)
        lb_out = ' '.join(lb_out_l)

        lb_main_cmd = f"load_balancer -i {lb_in} -o {lb_out}"
        lb_main_cmd = f'( {lb_main_cmd} ) 2>> $LOG_DIR/stderror.err &' if stderr_guard else f'{lb_main_cmd} &'
        yield lb_main_cmd


def get_pla_cmd(pla, secondary_factor, uniform_factor):
    """Determine whether Post Loss Amplification should be implemented and issue
    plapy command.

    Args:
        pla (bool): flag to apply post loss amplification
        secondary_factor (float): secondary factor to apply to post loss
          amplification
        uniform_factor (float): uniform factor to apply across all losses

    Returns:
        pla_cmd (str): post loss amplification command
    """
    pla_cmd = ' | plapy' * pla
    if pla:
        if uniform_factor > 0:
            pla_cmd += f' -F {uniform_factor}'
        elif secondary_factor != 1:
            pla_cmd += f' -f {secondary_factor}'
    return pla_cmd


def get_inuring_priority_levels(ip_to_level):
    """Expand the inuring priority to output level mapping into every RI level of each priority.

    RI levels are numbered in inuring priority order, so the levels of a priority are the ones
    after the last level of the previous priority, up to and including its own last level. A
    priority with contracts at several risk levels (for example LOC and ACC) has several levels.

    Args:
        ip_to_level (dict): ``{inuring_priority: last_level}``, as in
            ``ri_inuring_priority_output_levels.json``.

    Returns:
        dict: ``{inuring_priority: [level, ...]}`` with levels in ascending order.
    """
    ip_to_levels = {}
    previous_level = 0
    for ip in sorted(ip_to_level):
        last_level = ip_to_level[ip]
        ip_to_levels[ip] = list(range(previous_level + 1, last_level + 1))
        previous_level = last_level
    return ip_to_levels


def get_valid_inuring_priorities(ip_to_level, request_ip, runtype):
    request_ip = [int(p) for p in request_ip]
    valid_ip = [p for p in request_ip if p in ip_to_level]
    invalid_ip = [p for p in request_ip if p not in ip_to_level]

    warning_msg = f'{runtype}_inuring_priorities requested but were not valid so ignored: '
    if invalid_ip:
        warning_msg += ', '.join([str(p) for p in invalid_ip])
        logger.warning(warning_msg)
    return valid_ip


def bash_params(
    analysis_settings,
    max_process_id=-1,
    number_of_processes=-1,
    num_reinsurance_iterations=0,
    model_storage_json=None,
    fifo_tmp_dir=True,
    gul_alloc_rule=None,
    il_alloc_rule=None,
    ri_alloc_rule=None,
    num_gul_per_lb=None,
    num_fm_per_lb=None,
    stderr_guard=True,
    bash_trace=False,
    filename='run_kools.sh',
    _get_getmodel_cmd=None,
    custom_gulcalc_cmd=None,
    custom_gulcalc_log_start=None,
    custom_gulcalc_log_finish=None,
    custom_args={},
    fmpy_low_memory=False,
    fmpy_sort_output=False,
    summarypy_low_memory=False,
    event_shuffle=None,
    gulmc=True,
    gul_random_generator=2,
    gulmc_effective_damageability=False,
    gulmc_vuln_cache_size=200,

    # new options
    process_number=None,
    remove_working_files=True,
    model_run_dir='',
    model_py_server=False,
    join_summary_info=False,
    peril_filter=[],
    exposure_df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader",
    model_df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader",
    dynamic_footprint=False,
    section_merge=SECTION_MERGE_DEFAULT,
    log_level=None,
    **kwargs
):
    """Build the parameter dict consumed by :func:`create_bash_analysis` and :func:`create_bash_outputs`.

    Validates analysis settings (checking output/summary coherence, reinsurance
    iteration requirements), resolves default allocation and event-shuffle rules,
    sets up directory paths (FIFO, work, output), and determines the
    full-correlation and complex-model flags.

    Args:
        analysis_settings (dict): The full analysis settings dictionary.
        max_process_id (int): Number of parallel processes (defaults to CPU
            count when ``<= 0``).
        number_of_processes (int): Alias used elsewhere (defaults to CPU
            count when ``<= 0``).
        num_reinsurance_iterations (int): Number of reinsurance iterations.
        model_storage_json (dict or None): Optional model storage metadata.
        fifo_tmp_dir (bool): If True, create FIFOs under ``/tmp/``.
        gul_alloc_rule (int or None): GUL allocation rule override.
        il_alloc_rule (int or None): IL allocation rule override.
        ri_alloc_rule (int or None): RI allocation rule override.
        num_gul_per_lb (int or None): GUL streams per load balancer.
        num_fm_per_lb (int or None): FM streams per load balancer.
        stderr_guard (bool): Wrap commands with stderr redirection.
        bash_trace (bool): Enable bash ``-x`` tracing.
        filename (str): Output script filename.
        _get_getmodel_cmd (callable or None): Custom GUL command builder.
        custom_gulcalc_cmd (str or None): Explicit custom GUL binary name.
        custom_gulcalc_log_start (str or None): Custom log-start marker.
        custom_gulcalc_log_finish (str or None): Custom log-finish marker.
        custom_args (dict): Extra arguments forwarded to downstream functions.
        fmpy_low_memory (bool): Enable low-memory mode in ``fmpy``.
        fmpy_sort_output (bool): Sort ``fmpy`` output.
        summarypy_low_memory (bool): Pass ``-m`` to ``summarypy`` so it writes a ``.idx``
            side-file, consumed by the legacy ktools leccalc/aalcalc binaries.
        event_shuffle (int or None): Event shuffle rule override.
        gulmc (bool): Use ``gulmc`` (Monte Carlo sampler).
        gul_random_generator (int): Random number generator selector.
        gulmc_effective_damageability (bool): Enable effective damageability.
        gulmc_vuln_cache_size (int): Vulnerability cache size for ``gulmc``.
        process_number (int or None): Single chunk number (distributed mode).
        remove_working_files (bool): Clean up work dirs after completion.
        model_run_dir (str): Root directory for the model run.
        model_py_server (bool): Launch a ``servedata`` server.
        join_summary_info (bool): Append summary metadata to outputs.
        peril_filter (list): Peril filter list.
        exposure_df_engine (str): DataFrame engine for exposure data.
        model_df_engine (str): DataFrame engine for model data.
        section_merge (str): Dynamic footprint section merge option for ``gulmc``.
        dynamic_footprint (bool): Enable dynamic footprint mode.
        log_level (int or None): Enable logging of pytools subprocesses.
        **kwargs: additional keyword arguments, accepted and ignored so that callers can forward a
            whole computation-step parameter dict.

    Returns:
        dict: Parameter dictionary ready for unpacking into
        :func:`create_bash_analysis` and :func:`create_bash_outputs`.

    Raises:
        OasisException: If no valid output settings are found or an unknown
            event shuffle rule is specified.
    """
    bash_params = {}
    bash_params['max_process_id'] = max_process_id if max_process_id > 0 else multiprocessing.cpu_count()
    bash_params['number_of_processes'] = number_of_processes if number_of_processes > 0 else multiprocessing.cpu_count()
    bash_params['process_counter'] = Counter()
    bash_params['num_reinsurance_iterations'] = num_reinsurance_iterations
    bash_params['fifo_tmp_dir'] = fifo_tmp_dir
    bash_params['bash_trace'] = bash_trace
    bash_params['filename'] = filename
    bash_params['custom_args'] = custom_args
    bash_params['gulmc'] = gulmc
    bash_params['gul_random_generator'] = gul_random_generator
    bash_params['gulmc_effective_damageability'] = gulmc_effective_damageability
    bash_params['gulmc_vuln_cache_size'] = gulmc_vuln_cache_size
    bash_params['fmpy_low_memory'] = fmpy_low_memory
    bash_params['fmpy_sort_output'] = fmpy_sort_output
    bash_params['summarypy_low_memory'] = summarypy_low_memory
    bash_params['process_number'] = process_number
    bash_params['remove_working_files'] = remove_working_files
    bash_params['model_run_dir'] = model_run_dir

    # Convert ri_inuring_priorities from OED InuringPriority values to RI output level indices.
    # The mapping file produced during input generation records, for each OED InuringPriority, the
    # index of the last RI layer (output level) belonging to that priority.
    # We shadow analysis_settings with a shallow copy so the caller's dict is never mutated —
    # this means repeated bash_params() calls with the same dict remain safe (idempotent).
    if analysis_settings.get('ri_inuring_priorities') or analysis_settings.get('rl_inuring_priorities'):
        mapping_fp = os.path.join(model_run_dir, 'input', 'ri_inuring_priority_output_levels.json')
        if os.path.exists(mapping_fp):
            with io.open(mapping_fp, encoding='utf-8') as _f:
                _ip_to_level = {int(k): int(v) for k, v in json.load(_f).items()}
            if analysis_settings.get('ri_inuring_priorities'):
                valid_ips = get_valid_inuring_priorities(_ip_to_level, analysis_settings['ri_inuring_priorities'], 'ri')
                analysis_settings = {
                    **analysis_settings,
                    'ri_inuring_priorities': [
                        _ip_to_level[int(p)] for p in valid_ips
                    ],
                }

            # rl outputs every RI level of a priority, each on its own, as the reinsurer's loss of
            # a level only covers that level's contracts.
            if analysis_settings.get('rl_inuring_priorities'):
                valid_ips = get_valid_inuring_priorities(_ip_to_level, analysis_settings['rl_inuring_priorities'], 'rl')
                _ip_to_levels = get_inuring_priority_levels(_ip_to_level)
                analysis_settings = {
                    **analysis_settings,
                    'rl_inuring_priorities': [
                        level for p in valid_ips for level in _ip_to_levels[int(p)]
                    ],
                }

    # Drop RI levels outside 1..num_reinsurance_iterations and duplicates. Without the mapping file
    # (older input directories), the requested values are used as RI levels as they are.
    for perspective in ('ri', 'rl'):
        requested_levels = analysis_settings.get(f'{perspective}_inuring_priorities')
        if requested_levels:
            valid_levels = get_valid_reinsurance_levels(requested_levels, num_reinsurance_iterations)
            invalid_levels = sorted({int(p) for p in requested_levels} - set(valid_levels))
            if invalid_levels:
                logger.warning(f'{perspective}_inuring_priorities requested outside the {num_reinsurance_iterations} '
                               f'reinsurance levels so ignored: {", ".join(str(p) for p in invalid_levels)}')
            analysis_settings = {**analysis_settings, f'{perspective}_inuring_priorities': valid_levels}

    if model_storage_json:
        bash_params['model_storage_json'] = model_storage_json

    bash_params['gul_threshold'] = analysis_settings.get('gul_threshold', 0)
    bash_params['number_of_samples'] = analysis_settings.get('number_of_samples', 0)
    bash_params["static_path"] = os.path.join(model_run_dir, "static/")

    bash_params["model_py_server"] = model_py_server
    bash_params['join_summary_info'] = join_summary_info
    bash_params["peril_filter"] = peril_filter

    # set complex model gulcalc command
    if not _get_getmodel_cmd and custom_gulcalc_cmd:
        bash_params['_get_getmodel_cmd'] = get_complex_model_cmd(custom_gulcalc_cmd, analysis_settings)
    else:
        bash_params['_get_getmodel_cmd'] = _get_getmodel_cmd

    # Set custom gulcalc log statment checks,
    bash_params['custom_gulcalc_log_start'] = custom_gulcalc_log_start or analysis_settings.get('model_custom_gulcalc_log_start')
    bash_params['custom_gulcalc_log_finish'] = custom_gulcalc_log_finish or analysis_settings.get('model_custom_gulcalc_log_finish')

    # Set fifo dirs
    if fifo_tmp_dir:
        bash_params['fifo_queue_dir'] = os.path.join(
            os.environ.get('OASIS_TMPDIR', tempfile.gettempdir()),
            ''.join(random.choice(string.ascii_letters + string.digits) for _ in range(10)),
            'fifo') + '/'
    else:
        bash_params['fifo_queue_dir'] = os.path.join(model_run_dir, 'fifo/')

    # set work dir
    if process_number:
        work_base_dir = f'{process_number}.work/'
    else:
        work_base_dir = 'work/'

    # set dirs
    bash_params['stderr_guard'] = stderr_guard
    bash_params['work_dir'] = os.path.join(model_run_dir, work_base_dir)
    bash_params['work_kat_dir'] = os.path.join(model_run_dir, os.path.join(work_base_dir, 'kat/'))
    bash_params['work_full_correlation_dir'] = os.path.join(model_run_dir, os.path.join(work_base_dir, 'full_correlation/'))
    bash_params['work_full_correlation_kat_dir'] = os.path.join(model_run_dir, os.path.join(work_base_dir, 'full_correlation/kat/'))
    bash_params['output_dir'] = os.path.join(model_run_dir, 'output/')
    bash_params['output_full_correlation_dir'] = os.path.join(model_run_dir, 'output/full_correlation/')
    bash_params['fifo_full_correlation_dir'] = os.path.join(bash_params['fifo_queue_dir'], 'full_correlation/')

    # Set default alloc/shuffle rules if missing
    bash_params['gul_alloc_rule'] = gul_alloc_rule if isinstance(gul_alloc_rule, int) else KERNEL_ALLOC_GUL_DEFAULT
    bash_params['il_alloc_rule'] = il_alloc_rule if isinstance(il_alloc_rule, int) else KERNEL_ALLOC_IL_DEFAULT
    bash_params['ri_alloc_rule'] = ri_alloc_rule if isinstance(ri_alloc_rule, int) else KERNEL_ALLOC_RI_DEFAULT
    bash_params['num_gul_per_lb'] = num_gul_per_lb if isinstance(num_gul_per_lb, int) else KERNEL_N_GUL_PER_LB
    bash_params['num_fm_per_lb'] = num_fm_per_lb if isinstance(num_fm_per_lb, int) else KERNEL_N_FM_PER_LB

    # Get event shuffle flags
    event_shuffle_rule = event_shuffle if isinstance(event_shuffle, int) else EVE_DEFAULT_SHUFFLE
    bash_params['event_shuffle'] = event_shuffle_rule
    if event_shuffle_rule in EVE_SHUFFLE_OPTIONS:
        bash_params['eve_shuffle_flag'] = EVE_SHUFFLE_OPTIONS[event_shuffle_rule]['eve']
        bash_params['kat_sort_by_event'] = EVE_SHUFFLE_OPTIONS[event_shuffle_rule]['kat_sorting']
    else:
        raise OasisException(f'Error: Unknown event shuffle rule "{event_shuffle}" expected value between [0..{EVE_STD_SHUFFLE}]')

    # set random num file option
    use_random_number_file = False
    if 'model_settings' in analysis_settings and analysis_settings['model_settings'].get('use_random_number_file'):
        use_random_number_file = True
    bash_params['use_random_number_file'] = use_random_number_file

    # set full_correlation option
    full_correlation = False
    if 'full_correlation' in analysis_settings:
        if _get_getmodel_cmd is None:
            full_correlation = analysis_settings['full_correlation']
            if full_correlation and gulmc:
                full_correlation = False
                logger.info("full_correlation has been disable as it isn't compatible with gulmc, see oasislmf correlation documentation.")
    bash_params['full_correlation'] = full_correlation

    # Output depends on being enabled AND having at least one summaries section
    # checking output settings coherence
    for mod in ['gul', 'il', 'ri', 'rl']:
        if analysis_settings.get(f'{mod}_output') and not analysis_settings.get(f'{mod}_summaries'):
            logger.warning(f'{mod}_output set to True but there is no {mod}_summaries')
            analysis_settings[f'{mod}_output'] = False

    # additional check for ri and rl, must have num_reinsurance_iterations
    if not num_reinsurance_iterations:
        for runtype in REINSURANCE_RUNTYPES:
            if analysis_settings.get(f'{runtype}_output', False):
                logger.warning(f'{runtype}_output set to True but there are no reinsurance layers')
                analysis_settings[f'{runtype}_output'] = False

    if not any(analysis_settings.get(f'{mod}_output') for mod in ['gul', 'il', 'ri', 'rl']):
        raise OasisException('No valid output settings')

    # Get perfecting values from 'analysis_settings' settings)
    bash_params['analysis_settings'] = analysis_settings
    bash_params['gul_output'] = analysis_settings.get('gul_output', False)
    bash_params['il_output'] = analysis_settings.get('il_output', False)
    bash_params['ri_output'] = analysis_settings.get('ri_output', False)
    bash_params['rl_output'] = analysis_settings.get('rl_output', False)
    bash_params['need_summary_fifo_for_gul'] = bash_params['gul_output'] and (
        bash_params['il_output'] or bash_params['ri_output'] or bash_params['rl_output']
    )

    # rl (reinsurer's loss) has no fully correlated output yet, see #2311
    if bash_params['full_correlation'] and bash_params['rl_output']:
        logger.warning('full_correlation outputs are not produced for rl_output (reinsurer\'s loss)')

    bash_params['exposure_df_engine'] = exposure_df_engine
    bash_params['model_df_engine'] = model_df_engine
    bash_params['dynamic_footprint'] = dynamic_footprint
    bash_params['section_merge'] = section_merge
    bash_params['log_level'] = log_level

    return bash_params


@contextlib.contextmanager
def bash_wrapper(
    filename,
    bash_trace,
    stderr_guard,
    log_sub_dir=None,
    process_number=None,
):
    """Context manager that wraps the script body with header and footer boilerplate.

    On entry, writes the bash shebang, shell options (``set -euET``), log
    directory setup, optional bash tracing and the error-trap function.

    On exit (after the ``yield``), writes the footer: when `process_number`
    is set, a chunk-validation block that verifies no output files are
    empty. Checking that every pytool process finished is done in Python
    after the script exits (see `runner.py`'s
    `_ensure_pytool_logs_complete`).

    Args:
        filename (str): Path to the bash script being generated.
        bash_trace (bool): If True, enable bash ``-x`` tracing.
        stderr_guard (bool): If True, install the error trap.
        log_sub_dir (str or None): Sub-directory under ``log/`` for chunk
            mode logging.
        process_number (int or None): Chunk number when running in
            distributed mode.

    Yields:
        None: Control is yielded to the caller to write the script body.
    """
    # Header
    print_command(filename, '#!/bin/bash')
    print_command(filename, 'SCRIPT=$(readlink -f "$0") && cd $(dirname "$SCRIPT")')
    print_command(filename, '')
    print_command(filename, '# --- Script Init ---')
    print_command(filename, 'set -euET -o pipefail')
    print_command(filename, 'shopt -s inherit_errexit 2>/dev/null || echo "WARNING: Unable to set inherit_errexit. Possibly unsupported by this shell, Subprocess failures may not be detected."')

    print_command(filename, '')
    if log_sub_dir:
        print_command(filename, f'LOG_DIR=log/{log_sub_dir}')
    else:
        print_command(filename, 'LOG_DIR=log')

    print_command(filename, 'mkdir -p $LOG_DIR')
    print_command(filename, 'rm -R -f $LOG_DIR/*')
    # Isolate this script's pytool logs (evepy/gulmc/fmpy/summarypy/...) into
    # $LOG_DIR instead of every concurrently-running chunk on the same host
    # writing into one shared flat './log' - see oasislmf/pytools/utils.py's
    # redirect_logging().
    print_command(filename, 'export OASIS_PYTOOLS_LOG_DIR=$LOG_DIR')
    print_command(filename, '')

    # Trap func and logging
    if bash_trace:
        print_command(filename, BASH_TRACE)
    if stderr_guard:
        print_command(filename, TRAP_FUNC)
    print_command(filename, FIFO_CHECK_FUNC)
    print_command(filename, WAIT_FUNC)

    # Script content
    yield

    # Script footer
    if stderr_guard and process_number:
        # check stderror.err before exit (fallback check in case of short run)
        print_command(filename, 'if [ -s $LOG_DIR/stderror.err ]; then')
        print_command(
            filename, '    if grep -qvE "(^[[:space:]]*$|.+:[0-9]+: [A-Za-z]+Warning:|^[[:space:]]+warnings\\.warn)" $LOG_DIR/stderror.err; then')
        print_command(filename, '        echo "Error detected in $LOG_DIR/stderror.err"')
        print_command(filename, '        exit 1')
        print_command(filename, '    fi')
        print_command(filename, 'fi')
        # check for empty work bin files
        print_command(filename, f'CHUNK_BINS=(`find {process_number}.work -name \'P{process_number}.bin\' | sort -r`)')
        print_command(filename, 'echo " === Checking analysis output chunks === "')
        print_command(filename, 'for b in "${CHUNK_BINS[@]}"; do')
        print_command(filename, '    wc -c $b')
        print_command(filename, 'done')
        print_command(filename, '')
        print_command(filename, '# exit error if empty')
        print_command(filename, 'for b in "${CHUNK_BINS[@]}"; do')
        print_command(filename, '    if [ ! -s $b ]; then')
        print_command(filename, '        echo "Chunk output error: File \'$b\' is empty"')
        print_command(filename, '        exit 1')
        print_command(filename, '    fi')
        print_command(filename, 'done')
        print_command(filename, 'echo "Chunk output check [OK]"')


def create_bash_analysis(
    process_counter,
    max_process_id,
    num_reinsurance_iterations,
    fifo_tmp_dir,
    bash_trace,
    filename,
    _get_getmodel_cmd,
    custom_args,
    fmpy_low_memory,
    fmpy_sort_output,
    summarypy_low_memory,
    process_number,
    remove_working_files,
    model_run_dir,
    fifo_queue_dir,
    fifo_full_correlation_dir,
    stderr_guard,
    work_dir,
    work_kat_dir,
    work_full_correlation_dir,
    work_full_correlation_kat_dir,
    output_dir,
    output_full_correlation_dir,
    gul_alloc_rule,
    il_alloc_rule,
    ri_alloc_rule,
    num_gul_per_lb,
    num_fm_per_lb,
    event_shuffle,
    eve_shuffle_flag,
    kat_sort_by_event,
    gul_threshold,
    number_of_samples,
    use_random_number_file,
    full_correlation,
    gul_output,
    il_output,
    ri_output,
    rl_output,
    need_summary_fifo_for_gul,
    analysis_settings,
    gulmc,
    gul_random_generator,
    gulmc_effective_damageability,
    gulmc_vuln_cache_size,
    model_py_server,
    peril_filter,
    model_df_engine='oasis_data_manager.df_reader.reader.OasisPandasReader',
    dynamic_footprint=False,
    section_merge=SECTION_MERGE_DEFAULT,
    log_level=None,
    **kwargs
):
    """Write the main analysis section of the bash script.

    This is the core function that assembles the calculation pipeline.  It:

    1. Sets up output, FIFO, and work directories.
    2. Creates FIFOs for every (process, summary, ORD-type) combination.
    3. Creates work-folder directories for post-wait aggregation.
    4. Writes consumer commands in reverse pipeline order (ORD consumers,
       tees, summarycalcs) so readers are ready before writers.
    5. Writes the main GUL pipeline commands (``evepy | modelpy | gulpy/gulmc``
       piped through ``fmpy`` for IL/RI), optionally with load balancers.
    6. Adds ``wait`` calls for all background processes.
    7. Cleans up FIFOs.

    All parameters are typically supplied by unpacking the dict returned from
    :func:`bash_params`.

    Returns:
        int: The number of ``gulmc`` processes written, each of which reports ``gul_ready``
            once it has loaded the model.
    """
    process_counter = process_counter or Counter()
    custom_args = custom_args or {}

    # WORKAROUND: Disable load balancer if chunk number is set
    # remove this limit when fixed -- need to support the load balancer + analysis chunks
    if process_number is not None:
        num_gul_per_lb = 0
        num_fm_per_lb = 0

    print_command(filename, '# --- Setup run dirs ---')
    print_command(filename, '')
    print_command(filename, "find output -type f -not -name '*summary-info*' -not -name '*.json' -exec rm -R -f {} +")
    if full_correlation:
        print_command(filename, 'mkdir -p {}'.format(output_full_correlation_dir))

    print_command(filename, '')
    if not fifo_tmp_dir:

        if not process_number:
            print_command(filename, 'rm -R -f {}*'.format(fifo_queue_dir))
        else:
            print_command(
                filename, f"find {fifo_queue_dir} -regextype posix-extended -regex '.*/[^/]*_P{process_number}([^0-9].*)?$' -exec rm -f {{}} +")

        if full_correlation:
            print_command(filename, 'mkdir -p {}'.format(fifo_full_correlation_dir))

    # if not process_number:
    print_command(filename, 'rm -R -f {}*'.format(work_dir))
    # else:
    #    print_command(filename, f"find {work_dir} \\( -name '*P{process_number}[^0-9]*' -o -name '*P{process_number}' \\)" + " -exec rm -R -f {} +")

    print_command(filename, 'mkdir -p {}'.format(work_kat_dir))
    if full_correlation:
        print_command(filename, 'mkdir -p {}'.format(work_full_correlation_dir))
        print_command(
            filename, 'mkdir -p {}'.format(work_full_correlation_kat_dir)
        )

    if model_py_server:
        print_command(filename, '# --- run data server ---')
        servedata_cmd = f"servedata {kwargs['static_path']} {max_process_id}"
        if section_merge and section_merge != SECTION_MERGE_DEFAULT:
            servedata_cmd += f" --section-merge {section_merge}"
        print_command(command_file=filename, cmd=f"{servedata_cmd} &")
        # print_command(command_file=filename, cmd="while ! nc -vz localhost 8080 < /dev/null > /dev/null 2>&1; do")
        # print_command(command_file=filename, cmd="  printf '.'")
        # print_command(command_file=filename, cmd="  sleep 2")
        # print_command(command_file=filename, cmd="done")

    print_command(filename, '')

    if il_output or ri_output or rl_output:
        print_command(
            filename, f'#{get_fmcmd()} -a{il_alloc_rule} --create-financial-structure-files'
        )
    if ri_output or rl_output:
        for i in range(1, num_reinsurance_iterations + 1):
            print_command(
                filename, f"#{get_fmcmd()} -a{ri_alloc_rule} --create-financial-structure-files -p {os.path.join('input', 'RI_' + str(i))}")

    # Create FIFOS under /tmp/* (Windows support)
    if fifo_tmp_dir:

        # workaround to match bash tests
        if not process_number:
            if fifo_queue_dir.endswith('fifo/'):
                print_command(filename, 'rm -R -f {}'.format(fifo_queue_dir[:-5]))
            else:
                print_command(filename, 'rm -R -f {}'.format(fifo_queue_dir))

        print_command(filename, 'mkdir -p {}'.format(fifo_queue_dir))
        if full_correlation:
            print_command(filename, 'mkdir -p {}'.format(fifo_full_correlation_dir))

    # Create workfolders
    if gul_output:
        create_workfolders(RUNTYPE_GROUNDUP_LOSS, analysis_settings, filename, work_dir)
        if full_correlation:
            create_workfolders(
                RUNTYPE_GROUNDUP_LOSS, analysis_settings,
                filename, work_full_correlation_dir
            )

    if il_output:
        create_workfolders(RUNTYPE_INSURED_LOSS, analysis_settings, filename, work_dir)
        if full_correlation:
            create_workfolders(
                RUNTYPE_INSURED_LOSS, analysis_settings,
                filename, work_full_correlation_dir
            )

    if ri_output:
        for inuring_priority in get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations):
            create_workfolders(
                RUNTYPE_REINSURANCE_LOSS, analysis_settings, filename, work_dir,
                inuring_priority=inuring_priority['text']
            )
        if full_correlation:
            # fully correlated outputs are only produced for the final inuring priority
            final_inuring_priority = get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations)[-1]
            create_workfolders(
                RUNTYPE_REINSURANCE_LOSS, analysis_settings,
                filename, work_full_correlation_dir,
                inuring_priority=final_inuring_priority['text']
            )
    if rl_output:
        for inuring_priority in get_rl_output_levels(analysis_settings, num_reinsurance_iterations):
            create_workfolders(
                RUNTYPE_REINSURANCE_GROSS_LOSS, analysis_settings, filename,
                work_dir, inuring_priority=inuring_priority['text']
            )
    print_command(filename, '')

    # infer number of calc block and FIFO to create, (no load balancer for old stream option)
    if num_gul_per_lb and num_fm_per_lb and (il_output or ri_output or rl_output):
        block_process_size = num_gul_per_lb + (num_fm_per_lb * (2 if ri_output or rl_output else 1))
        num_lb = (max_process_id - 1) // block_process_size + 1
        num_gul_output = num_lb * num_gul_per_lb
        num_fm_output = num_lb * num_fm_per_lb
    else:
        num_lb = 0
        num_gul_output = num_fm_output = max_process_id

    # --- Create FIFOs ---
    # Build the list of FIFO directories (standard + full-correlation if enabled)
    fifo_dirs = [fifo_queue_dir]
    fifo_list = []
    if full_correlation:
        fifo_dirs.append(fifo_full_correlation_dir)
        if (il_output or ri_output) and (gul_output or not num_lb):
            # create fifo for il or ri full correlation compute
            fifo_list += do_fifos_exec(RUNTYPE_GROUNDUP_LOSS, num_gul_output, filename, fifo_full_correlation_dir,
                                       process_number, consumer=RUNTYPE_FULL_CORRELATION)

    for fifo_dir in fifo_dirs:
        # create fifos for Summarycalc
        if gul_output:
            fifo_list += do_fifos_exec(RUNTYPE_GROUNDUP_LOSS, num_gul_output, filename, fifo_dir, process_number)
            fifo_list += do_fifos_calc(RUNTYPE_GROUNDUP_LOSS, analysis_settings, num_gul_output, filename, fifo_dir, process_number,
                                       summarypy_low_memory=summarypy_low_memory)
        if il_output:
            fifo_list += do_fifos_exec(RUNTYPE_INSURED_LOSS, num_fm_output, filename, fifo_dir, process_number)
            fifo_list += do_fifos_calc(RUNTYPE_INSURED_LOSS, analysis_settings, num_fm_output, filename, fifo_dir, process_number,
                                       summarypy_low_memory=summarypy_low_memory)
        if ri_output:
            ri_inuring_priorities = get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations)
            if fifo_dir == fifo_full_correlation_dir:
                # fully correlated outputs are only produced for the final inuring priority
                ri_inuring_priorities = ri_inuring_priorities[-1:]
            for inuring_priority in ri_inuring_priorities:
                fifo_list += do_fifos_exec(
                    RUNTYPE_REINSURANCE_LOSS, num_fm_output, filename,
                    fifo_dir, process_number,
                    consumer=inuring_priority['text'].rstrip('_')
                )
                fifo_list += do_fifos_calc(
                    RUNTYPE_REINSURANCE_LOSS, analysis_settings, num_fm_output,
                    filename, fifo_dir, process_number,
                    consumer_prefix=inuring_priority['text'],
                    summarypy_low_memory=summarypy_low_memory,
                )
        if rl_output and fifo_dir != fifo_full_correlation_dir:  # rl has no fully correlated output
            for inuring_priority in get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations,
                                                                       perspective='rl', all_layers=True):
                fifo_list += do_fifos_exec(
                    RUNTYPE_REINSURANCE_GROSS_LOSS, num_fm_output, filename,
                    fifo_dir, process_number,
                    consumer=inuring_priority['text'].rstrip('_')
                )

                fifo_list += do_fifos_rlcombine(
                    RUNTYPE_REINSURANCE_GROSS_LOSS, analysis_settings,
                    num_fm_output, filename, fifo_dir, process_number,
                    consumer_prefix=inuring_priority['text']
                )

            # outputs only need the requested layers and the final combined output
            for inuring_priority in get_rl_output_levels(analysis_settings, num_reinsurance_iterations):
                fifo_list += do_fifos_calc(
                    RUNTYPE_REINSURANCE_GROSS_LOSS, analysis_settings,
                    num_fm_output, filename, fifo_dir, process_number,
                    consumer_prefix=inuring_priority['text'],
                    summarypy_low_memory=summarypy_low_memory,
                )

        # create fifos for Load balancer
        if num_lb:
            fifo_list += do_fifos_exec(RUNTYPE_GROUNDUP_LOSS, num_gul_output, filename, fifo_dir, process_number, consumer=RUNTYPE_LOAD_BALANCED_LOSS)
            fifo_list += do_fifos_exec(RUNTYPE_LOAD_BALANCED_LOSS, num_fm_output, filename, fifo_dir, process_number, consumer=RUNTYPE_INSURED_LOSS)

    print_command(filename, '')
    dirs = [(fifo_queue_dir, work_dir)]
    if full_correlation:
        dirs.append((fifo_full_correlation_dir, work_full_correlation_dir))

    # --- Build deferred consumer commands (ORD, tee, summarycalc) ---
    # These are written in reverse pipeline order so readers are ready
    # before writers start producing data.
    compute_outputs = []
    for (_fifo_dir, _work_dir) in dirs:
        if rl_output and _fifo_dir != fifo_full_correlation_dir:  # rl has no fully correlated output
            rl_computes = {
                'loss_type': 'reinsurance gross',
                'compute_fun': rl,
                'compute_args': {
                    'analysis_settings': analysis_settings,
                    'max_process_id': num_fm_output,
                    'filename': filename,
                    'process_counter': process_counter,
                    'num_reinsurance_iterations': num_reinsurance_iterations,
                    'fifo_dir': _fifo_dir,
                    'work_dir': _work_dir,
                    'stderr_guard': stderr_guard,
                    'process_number': process_number,
                    'summarypy_low_memory': summarypy_low_memory,
                }
            }
            compute_outputs.append(rl_computes)

        if ri_output:
            ri_computes = {
                'loss_type': 'reinsurance',
                'compute_fun': ri,
                'compute_args': {
                    'analysis_settings': analysis_settings,
                    'max_process_id': num_fm_output,
                    'filename': filename,
                    'process_counter': process_counter,
                    'num_reinsurance_iterations': num_reinsurance_iterations,
                    'fifo_dir': _fifo_dir,
                    'work_dir': _work_dir,
                    'stderr_guard': stderr_guard,
                    'process_number': process_number,
                    'summarypy_low_memory': summarypy_low_memory,
                    'final_only': _fifo_dir == fifo_full_correlation_dir,
                }
            }
            compute_outputs.append(ri_computes)

        if il_output:
            il_computes = {
                'loss_type': 'insured',
                'compute_fun': il,
                'compute_args': {
                    'analysis_settings': analysis_settings,
                    'max_process_id': num_fm_output,
                    'filename': filename,
                    'process_counter': process_counter,
                    'fifo_dir': _fifo_dir,
                    'work_dir': _work_dir,
                    'stderr_guard': stderr_guard,
                    'process_number': process_number,
                    'summarypy_low_memory': summarypy_low_memory,
                }
            }
            compute_outputs.append(il_computes)

        if gul_output:
            gul_computes = {
                'loss_type': 'ground up',
                'compute_fun': do_gul,
                'compute_args': {
                    'analysis_settings': analysis_settings,
                    'max_process_id': num_gul_output,
                    'filename': filename,
                    'process_counter': process_counter,
                    'fifo_dir': _fifo_dir,
                    'work_dir': _work_dir,
                    'stderr_guard': stderr_guard,
                    'process_number': process_number,
                    'summarypy_low_memory': summarypy_low_memory,
                }
            }
            compute_outputs.append(gul_computes)

    # set compute log level through env variable
    if log_level is not None:
        print_command(filename, f'export OASIS_PYTOOLS_LOG_LEVEL={log_level}')

    do_computes(compute_outputs)

    print_command(filename, '')

    # --- Build main GUL pipeline commands ---
    # Accumulate (command, from_file) pairs per FIFO directory.
    # Each entry is either a getmodel pipeline command string or a FIFO path
    # to read from (when a load balancer is used).
    get_gul_stream_cmds = {}

    gul_processes = len(process_range(num_gul_output, process_number)) if gulmc and _get_getmodel_cmd is None else 0
    if has_local_progress_server(kwargs):
        port_arg = f" {kwargs['socket_server_port']}" if kwargs.get("socket_server_port") is not None else ""
        if gul_processes:
            port_arg += f" --gul-processes {gul_processes}"
        print_command(filename, f"socket-server {kwargs['socket_server_size']}{port_arg} > /dev/null & spid=$!")

    # WARNING: this probably wont work well with the load balancer (needs guard/ edit)
    # for gul_id in range(1, num_gul_output + 1):
    for gul_id in process_range(num_gul_output, process_number):
        getmodel_args = {
            'number_of_samples': number_of_samples,
            'gul_threshold': gul_threshold,
            'use_random_number_file': use_random_number_file,
            'gul_alloc_rule': gul_alloc_rule,
            'process_id': gul_id,
            'max_process_id': num_gul_output,
            'stderr_guard': stderr_guard,
            'eve_shuffle_flag': eve_shuffle_flag,
            'gulmc': gulmc,
            'gul_random_generator': gul_random_generator,
            'gulmc_effective_damageability': gulmc_effective_damageability,
            'gulmc_vuln_cache_size': gulmc_vuln_cache_size,
            'modelpy_server': model_py_server,
            'peril_filter': peril_filter,
            "model_df_engine": model_df_engine,
            'dynamic_footprint': dynamic_footprint,
            'section_merge': section_merge,
        }

        # Establish whether items to amplifications map file is present
        pla = os.path.isfile(
            os.path.join(os.getcwd(), 'input/amplifications.bin')
        )

        # GUL coverage
        gul_fifo_name = get_fifo_name(fifo_queue_dir, RUNTYPE_GROUNDUP_LOSS, gul_id)
        getmodel_args['item_output'] = ''
        getmodel_args['item_output'] = getmodel_args['item_output'] + get_pla_cmd(
            analysis_settings.get('pla', False),
            analysis_settings.get('pla_secondary_factor', 1),
            analysis_settings.get('pla_uniform_factor', 0)
        )
        if need_summary_fifo_for_gul:
            getmodel_args['item_output'] = '{} | tee {}'.format(getmodel_args['item_output'], gul_fifo_name)
        _get_getmodel_cmd = (_get_getmodel_cmd or get_getmodel_cmd)

        # gulcalc output file for fully correlated output (rl has no fully correlated output, see #2311)
        if full_correlation and (gul_output or il_output or ri_output):
            fc_gul_fifo_name = get_fifo_name(fifo_full_correlation_dir, RUNTYPE_GROUNDUP_LOSS, gul_id)
            if gul_output and (il_output or ri_output):  # need both stream for summary and tream for il
                getmodel_args['correlated_output'] = get_fifo_name(fifo_full_correlation_dir, RUNTYPE_GROUNDUP_LOSS, gul_id,
                                                                   consumer=RUNTYPE_FULL_CORRELATION)
                if num_lb:
                    tee_output = get_fifo_name(fifo_full_correlation_dir, RUNTYPE_GROUNDUP_LOSS, gul_id,
                                               consumer=RUNTYPE_LOAD_BALANCED_LOSS)
                    tee_cmd = f"tee < {getmodel_args['correlated_output']} {fc_gul_fifo_name} > {tee_output} &"
                    print_command(filename, add_server_call(tee_cmd, kwargs.get("analysis_pk", None),
                                                            kwargs.get("socket_server_port")))

                else:
                    tee_output = get_fifo_name(fifo_full_correlation_dir, RUNTYPE_GROUNDUP_LOSS, gul_id,
                                               consumer=RUNTYPE_INSURED_LOSS)
                    tee_cmd = f"tee < {getmodel_args['correlated_output']} {fc_gul_fifo_name} "
                    get_gul_stream_cmds.setdefault(fifo_full_correlation_dir, []).append((tee_cmd, False))

            elif gul_output:  # only gul direct correlated_output to summary
                getmodel_args['correlated_output'] = fc_gul_fifo_name
            else:
                if num_lb:
                    getmodel_args['correlated_output'] = get_fifo_name(fifo_full_correlation_dir, RUNTYPE_GROUNDUP_LOSS, gul_id,
                                                                       consumer=RUNTYPE_LOAD_BALANCED_LOSS)

                else:
                    getmodel_args['correlated_output'] = get_fifo_name(fifo_full_correlation_dir, RUNTYPE_GROUNDUP_LOSS, gul_id,
                                                                       consumer=RUNTYPE_FULL_CORRELATION)
                    get_gul_stream_cmds.setdefault(fifo_full_correlation_dir, []).append((getmodel_args['correlated_output'], True))

        else:
            getmodel_args['correlated_output'] = ''

        getmodel_args.update(custom_args)
        getmodel_cmd = _get_getmodel_cmd(**getmodel_args)

        if num_lb:  # print main_cmd_gul_stream, get_gul_stream_cmds will be updated after by the main lb block
            main_cmd_gul_stream = get_main_cmd_gul_stream(
                getmodel_cmd, gul_id, fifo_queue_dir, stderr_guard, RUNTYPE_LOAD_BALANCED_LOSS
            )
            print_command(filename, add_server_call(main_cmd_gul_stream, kwargs.get("analysis_pk", None),
                                                    kwargs.get("socket_server_port")))
        else:
            get_gul_stream_cmds.setdefault(fifo_queue_dir, []).append((getmodel_cmd, False))

    if num_lb:  # create load balancer cmds
        for fifo_dir in fifo_dirs:
            get_gul_stream_cmds[fifo_dir] = [
                (get_fifo_name(fifo_dir, RUNTYPE_LOAD_BALANCED_LOSS, fm_id, RUNTYPE_INSURED_LOSS), True) for
                fm_id in range(1, num_fm_output + 1)]

            # print the load balancing command
            get_input_stream_name = partial(get_fifo_name,
                                            fifo_dir=fifo_dir,
                                            producer=RUNTYPE_GROUNDUP_LOSS,
                                            consumer=RUNTYPE_LOAD_BALANCED_LOSS)
            get_output_stream_name = partial(get_fifo_name,
                                             fifo_dir=fifo_dir,
                                             producer=RUNTYPE_LOAD_BALANCED_LOSS,
                                             consumer=RUNTYPE_INSURED_LOSS)
            for lb_main_cmd in get_main_cmd_lb(num_lb, num_gul_per_lb, num_fm_per_lb, get_input_stream_name,
                                               get_output_stream_name, stderr_guard):
                print_command(filename, add_server_call(lb_main_cmd, kwargs.get("analysis_pk", None),
                                                        kwargs.get("socket_server_port")))

    # Establish whether step policies present
    step_flag = ''
    try:
        pd.read_csv(
            os.path.join(os.getcwd(), 'input/fm_profile.csv')
        )['step_id']
    except (OSError, FileNotFoundError, KeyError):
        pass
    else:
        step_flag = ' -S'

    # --- Verify all FIFOs exist and are pipes before starting main pipeline ---
    print_command(filename, '')
    print_command(filename, '# --- Verify FIFO pipes ---')
    print_command(filename, 'check_fifos \\\n    ' + ' \\\n    '.join(fifo_list))
    print_command(filename, '')

    # --- Route GUL streams to downstream pipelines (RI, IL, or GUL-only) ---
    for fifo_dir, gul_streams in get_gul_stream_cmds.items():
        for i, (getmodel_cmd, from_file) in enumerate(gul_streams):

            # THIS NEEDS EDIT - temp workaround for dist work chunk
            if process_number is not None:
                process_id = process_number
            else:
                process_id = i + 1
            #######################################################

            rl_stream = rl_output and fifo_dir != fifo_full_correlation_dir  # rl has no fully correlated output
            if ri_output or rl_stream:
                ri_inuring_priorities = get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations)
                if fifo_dir == fifo_full_correlation_dir:
                    # fully correlated outputs are only produced for the final inuring priority
                    ri_inuring_priorities = ri_inuring_priorities[-1:]
                main_cmd = get_main_cmd_ri_stream(
                    getmodel_cmd,
                    process_id,
                    il_output,
                    il_alloc_rule,
                    ri_alloc_rule,
                    num_reinsurance_iterations,
                    fifo_dir,
                    stderr_guard,
                    from_file,
                    fmpy_low_memory,
                    fmpy_sort_output,
                    step_flag,
                    process_counter=process_counter,
                    ri_inuring_priorities={ip['level']: ip['text'] for ip in ri_inuring_priorities if ip['level'] and ri_output},
                    rl_inuring_priorities={ip['level']: ip['text'] for ip in get_reinsurance_inuring_priorities(
                        analysis_settings, num_reinsurance_iterations, perspective='rl', all_layers=True) if rl_stream}
                )
                print_command(filename, add_server_call(main_cmd, kwargs.get("analysis_pk", None),
                                                        kwargs.get("socket_server_port")))

            elif il_output:
                main_cmd = get_main_cmd_il_stream(
                    getmodel_cmd, process_id, il_alloc_rule, fifo_dir,
                    stderr_guard,
                    from_file,
                    fmpy_low_memory,
                    fmpy_sort_output,
                    step_flag,
                    process_counter=process_counter
                )
                print_command(filename, add_server_call(main_cmd, kwargs.get("analysis_pk", None),
                                                        kwargs.get("socket_server_port")))

            else:
                main_cmd = get_main_cmd_gul_stream(
                    cmd=getmodel_cmd,
                    process_id=process_id,
                    fifo_dir=fifo_dir,
                    stderr_guard=stderr_guard,
                    process_counter=process_counter,
                )
                print_command(filename, add_server_call(main_cmd, kwargs.get("analysis_pk", None),
                                                        kwargs.get("socket_server_port")))

    # --- Wait for all background pipeline processes ---
    print_command(filename, '')
    do_pwaits(filename, process_counter)
    return gul_processes


def create_bash_outputs(
    process_counter,
    fifo_tmp_dir,
    filename,
    remove_working_files,
    fifo_queue_dir,
    stderr_guard,
    work_dir,
    work_full_correlation_dir,
    output_dir,
    output_full_correlation_dir,
    full_correlation,
    gul_output,
    il_output,
    ri_output,
    rl_output,
    analysis_settings,
    num_reinsurance_iterations,
    num_gul_per_lb,
    num_fm_per_lb,
    max_process_id,
    work_kat_dir,
    kat_sort_by_event,
    work_full_correlation_kat_dir,
    join_summary_info,
    **kwargs
):
    """Write the output-aggregation and cleanup section of the bash script.

    This function runs *after* the main analysis ``wait`` and handles:

    1. **Kat concatenation** -- ``katpy`` merges per-process binary ORD files
       into single output files for each run type.
    2. **Post-wait aggregation** -- ``aalpy`` (PALT/ALT) and ``lecpy``
       (EPT/PSEPT) run over collected work-folder data.
    3. **Cleanup** -- removes working directories and temporary FIFOs.

    Each ``katpy``, ``aalpy``, ``lecpy`` and ``join-summary-info`` reports to the
    progress server when it finishes (see :func:`get_server_flags`). With a local
    progress server, the section starts by sending it the number of these
    processes and ends by telling it the run is done.

    All parameters are typically supplied by unpacking the dict returned from
    :func:`bash_params`.

    Returns:
        int: The number of ``katpy``, ``aalpy``, ``lecpy`` and ``join-summary-info`` processes written.
    """
    if max_process_id is not None:
        num_gul_per_lb = 0
        num_fm_per_lb = 0

    server_flags = get_server_flags(kwargs.get("analysis_pk", None), kwargs.get("socket_server_port"))
    processes_before = process_counter['kpid_monitor_count'] + process_counter['lpid_monitor_count']
    joins_before = process_counter['jpid_monitor_count']
    local_progress = has_local_progress_server(kwargs)
    if local_progress:
        section_fd, section_file = tempfile.mkstemp(suffix=".sh")
        os.close(section_fd)
    else:
        section_file = filename

    # infer number of calc block and FIFO to create, (no load balancer for old stream option)
    if num_gul_per_lb and num_fm_per_lb and (il_output or ri_output):
        block_process_size = num_gul_per_lb + (num_fm_per_lb * (2 if ri_output else 1))
        num_lb = (max_process_id - 1) // block_process_size + 1
        num_gul_output = num_lb * num_gul_per_lb
        num_fm_output = num_lb * num_fm_per_lb
    else:
        num_lb = 0
        num_gul_output = num_fm_output = max_process_id

    # Post wait cmds for do_kats
    post_wait_cmds = []

    # Output Kats
    if rl_output:
        print_command(section_file, '')
        print_command(section_file, '# --- Do reinsurance gross loss kats ---')
        print_command(section_file, '')
        for inuring_priority in get_rl_output_levels(analysis_settings, num_reinsurance_iterations):
            _, cmds = do_kats(
                RUNTYPE_REINSURANCE_GROSS_LOSS, analysis_settings,
                num_fm_output, section_file, process_counter, work_kat_dir,
                output_dir, kat_sort_by_event,
                inuring_priority=inuring_priority['text'], join_summary_info=join_summary_info, server_flags=server_flags
            )
            post_wait_cmds.extend(cmds)

    if ri_output:
        print_command(section_file, '')
        print_command(section_file, '# --- Do reinsurance loss kats ---')
        print_command(section_file, '')
        for inuring_priority in get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations):
            _, cmds = do_kats(
                RUNTYPE_REINSURANCE_LOSS, analysis_settings, num_fm_output,
                section_file, process_counter, work_kat_dir, output_dir, kat_sort_by_event,
                inuring_priority=inuring_priority['text'], join_summary_info=join_summary_info, server_flags=server_flags
            )
            post_wait_cmds.extend(cmds)
        if full_correlation:
            print_command(section_file, '')
            print_command(
                section_file,
                '# --- Do reinsurance loss kats for fully correlated output ---'
            )
            print_command(section_file, '')
            final_inuring_priority = get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations)[-1]
            _, cmds = do_kats(
                RUNTYPE_REINSURANCE_LOSS, analysis_settings, num_fm_output,
                section_file, process_counter, work_full_correlation_kat_dir,
                output_full_correlation_dir, kat_sort_by_event,
                inuring_priority=final_inuring_priority['text'], join_summary_info=join_summary_info, server_flags=server_flags
            )
            post_wait_cmds.extend(cmds)

    if il_output:
        print_command(section_file, '')
        print_command(section_file, '# --- Do insured loss kats ---')
        print_command(section_file, '')
        _, cmds = do_kats(
            RUNTYPE_INSURED_LOSS, analysis_settings, num_fm_output, section_file,
            process_counter, work_kat_dir, output_dir, kat_sort_by_event, join_summary_info=join_summary_info, server_flags=server_flags
        )
        post_wait_cmds.extend(cmds)
        if full_correlation:
            print_command(section_file, '')
            print_command(
                section_file,
                '# --- Do insured loss kats for fully correlated output ---'
            )
            print_command(section_file, '')
            _, cmds = do_kats(
                RUNTYPE_INSURED_LOSS, analysis_settings, num_fm_output,
                section_file, process_counter, work_full_correlation_kat_dir,
                output_full_correlation_dir, kat_sort_by_event, join_summary_info=join_summary_info, server_flags=server_flags
            )
            post_wait_cmds.extend(cmds)

    if gul_output:
        print_command(section_file, '')
        print_command(section_file, '# --- Do ground up loss kats ---')
        print_command(section_file, '')
        _, cmds = do_kats(
            RUNTYPE_GROUNDUP_LOSS, analysis_settings, num_gul_output, section_file,
            process_counter, work_kat_dir, output_dir, kat_sort_by_event, join_summary_info=join_summary_info, server_flags=server_flags
        )
        post_wait_cmds.extend(cmds)
        if full_correlation:
            print_command(section_file, '')
            print_command(
                section_file,
                '# --- Do ground up loss kats for fully correlated output ---'
            )
            print_command(section_file, '')
            _, cmds = do_kats(
                RUNTYPE_GROUNDUP_LOSS, analysis_settings, num_gul_output,
                section_file, process_counter, work_full_correlation_kat_dir,
                output_full_correlation_dir, kat_sort_by_event, join_summary_info=join_summary_info, server_flags=server_flags
            )
            post_wait_cmds.extend(cmds)

    do_kwaits(section_file, process_counter)

    for cmd in post_wait_cmds:
        print_command(section_file, cmd)
    do_jwaits(section_file, process_counter)
    kat_joins = process_counter['jpid_monitor_count'] - joins_before
    process_counter['jpid_monitor_count'] = 0
    post_wait_cmds = []

    # Output calcs
    print_command(section_file, '')
    if rl_output:
        for inuring_priority in get_rl_output_levels(analysis_settings, num_reinsurance_iterations):
            post_wait_cmds.extend(do_post_wait_processing(
                RUNTYPE_REINSURANCE_GROSS_LOSS, analysis_settings, section_file,
                process_counter, '', output_dir, stderr_guard,
                inuring_priority=inuring_priority['text'], join_summary_info=join_summary_info, server_flags=server_flags,
            ))
    if ri_output:
        for inuring_priority in get_reinsurance_inuring_priorities(analysis_settings,
                                                                   num_reinsurance_iterations):
            post_wait_cmds.extend(do_post_wait_processing(
                RUNTYPE_REINSURANCE_LOSS, analysis_settings, section_file,
                process_counter, '', output_dir, stderr_guard,
                inuring_priority=inuring_priority['text'], join_summary_info=join_summary_info, server_flags=server_flags,
            ))
    if il_output:
        post_wait_cmds.extend(do_post_wait_processing(
            RUNTYPE_INSURED_LOSS, analysis_settings, section_file, process_counter, '',
            output_dir, stderr_guard, join_summary_info=join_summary_info, server_flags=server_flags
        ))
    if gul_output:
        post_wait_cmds.extend(do_post_wait_processing(
            RUNTYPE_GROUNDUP_LOSS, analysis_settings, section_file, process_counter, '',
            output_dir, stderr_guard, join_summary_info=join_summary_info, server_flags=server_flags
        ))

    if full_correlation:
        work_sub_dir = re.sub('^work/', '', work_full_correlation_dir)
        if ri_output:
            final_inuring_priority = get_reinsurance_inuring_priorities(analysis_settings, num_reinsurance_iterations)[-1]
            post_wait_cmds.extend(do_post_wait_processing(
                RUNTYPE_REINSURANCE_LOSS, analysis_settings, section_file, process_counter,
                work_sub_dir, output_full_correlation_dir, stderr_guard,
                inuring_priority=final_inuring_priority['text'], join_summary_info=join_summary_info, server_flags=server_flags,
            ))
        if il_output:
            post_wait_cmds.extend(do_post_wait_processing(
                RUNTYPE_INSURED_LOSS, analysis_settings, section_file, process_counter,
                work_sub_dir, output_full_correlation_dir, stderr_guard, join_summary_info=join_summary_info, server_flags=server_flags,
            ))
        if gul_output:
            post_wait_cmds.extend(do_post_wait_processing(
                RUNTYPE_GROUNDUP_LOSS, analysis_settings, section_file, process_counter,
                work_sub_dir, output_full_correlation_dir, stderr_guard, join_summary_info=join_summary_info, server_flags=server_flags,
            ))

    do_awaits(section_file, process_counter)  # waits for aalcalc
    do_lwaits(section_file, process_counter)  # waits for leccalc

    for cmd in post_wait_cmds:
        print_command(section_file, cmd)
    do_jwaits(section_file, process_counter)

    if ri_output:
        do_ri_final_output(section_file, analysis_settings, num_reinsurance_iterations, output_dir)
        if full_correlation:
            do_ri_final_output(section_file, analysis_settings, num_reinsurance_iterations, output_full_correlation_dir)

    if remove_working_files:
        print_command(section_file, '')
        print_command(section_file, '# --- removing working files')
        print_command(section_file, 'rm -R -f {}'.format(os.path.join(work_dir, '*')))

        if fifo_tmp_dir:
            # workaround to match bash tests
            if fifo_queue_dir.endswith('fifo/'):
                print_command(section_file, 'rm -R -f {}'.format(fifo_queue_dir[:-5]))
            else:
                print_command(section_file, 'rm -R -f {}'.format(fifo_queue_dir))
        else:
            print_command(section_file, 'rm -R -f {}'.format(os.path.join(fifo_queue_dir, '*')))

    outputs_total = (process_counter['kpid_monitor_count'] + process_counter['lpid_monitor_count'] - processes_before
                     + kat_joins + process_counter['jpid_monitor_count'])
    if local_progress:
        port = kwargs.get("socket_server_port")
        print_command(filename, progress_server_message({'outputs_total': outputs_total}, port))
        with io.open(section_file, "r", encoding='utf-8') as section, io.open(filename, "a", encoding='utf-8') as script:
            shutil.copyfileobj(section, script)
        os.remove(section_file)
        print_command(filename, progress_server_message({'outputs_done': 1}, port))
        # Give the server time to draw the final counts before it is killed
        print_command(filename, 'for _ in $(seq 30); do kill -0 "${spid:-}" 2>/dev/null || break; sleep 0.1; done')
        print_command(filename, 'kill -9 "${spid:-}" 2>/dev/null || true')

    return outputs_total


def has_local_progress_server(params):
    """Whether the script runs a local progress server: progress updates are on and this is not a platform run."""
    return bool(params.get("socket_server_size")) and params.get("analysis_pk") is None


def progress_server_message(payload, socket_server_port=None):
    """Bash command that sends a JSON message to the local progress server.

    It uses bash's ``/dev/tcp`` so no process is started, and never fails the script
    if the server cannot be reached.

    Args:
        payload (dict): The message to send.
        socket_server_port (int or None): Port of the local progress server. Defaults to
            ``OASIS_SOCKET_SERVER_PORT`` or SERVER_DEFAULT_PORT at run time.

    Returns:
        str: The command.
    """
    host = f"${{OASIS_SOCKET_SERVER_IP:-{SERVER_DEFAULT_IP}}}"
    port = socket_server_port if socket_server_port is not None else f"${{OASIS_SOCKET_SERVER_PORT:-{SERVER_DEFAULT_PORT}}}"
    return f"{{ printf '%s\\n' '{json.dumps(payload)}' > /dev/tcp/{host}/{port}; }} 2>/dev/null || true"


# ========================================================================== #
# COMPATIBILITY ONLY - used to support older model runners
# ========================================================================== #

def genbash(
    max_process_id,
    analysis_settings,
    num_reinsurance_iterations=0,
    fifo_tmp_dir=True,
    gul_alloc_rule=None,
    il_alloc_rule=None,
    ri_alloc_rule=None,
    num_gul_per_lb=None,
    num_fm_per_lb=None,
    stderr_guard=True,
    bash_trace=False,
    filename='run_kools.sh',
    _get_getmodel_cmd=None,
    custom_gulcalc_log_start=None,
    custom_gulcalc_log_finish=None,
    custom_args={},
    fmpy_low_memory=False,
    fmpy_sort_output=False,
    summarypy_low_memory=False,
    event_shuffle=None,
    gulmc=True,
    gul_random_generator=2,
    gulmc_effective_damageability=False,
    gulmc_vuln_cache_size=200,
    model_py_server=False,
    peril_filter=[],
    join_summary_info=False,
    base_df_engine='oasis_data_manager.df_reader.reader.OasisPandasReader',
    model_df_engine=None,
    dynamic_footprint=False,
    section_merge=SECTION_MERGE_DEFAULT,
    analysis_pk=None,
    socket_server_size=None,
    socket_server_port=None,
    log_level=None
):
    """Generates a bash script containing pytools calculation instructions for an
    Oasis model.

    Args:
        max_process_id (int): The number of processes to create
        analysis_settings (dict): The analysis settings
        num_reinsurance_iterations (int): The number of reinsurance iterations
        fifo_tmp_dir (bool): When set to True, Create and use FIFO quese in `/tmp/[A-Z,0-9]/fifo`, if False run in './fifo'
        gul_alloc_rule (Int): Allocation rule (None or 1) for gulcalc, if not set default to coverage stream
        il_alloc_rule (Int): Allocation rule (0, 1 or 2) for fmcalc
        ri_alloc_rule (Int): Allocation rule (0, 1 or 2) for fmcalc
        num_gul_per_lb (int): number of gul streams per load balancer
        num_fm_per_lb (int): number of fm streams per load balancer
        stderr_guard (bool): Wrap commands with stderr redirection.
        bash_trace (bool): Enable bash ``-x`` tracing.
        filename (str): The output file name
        _get_getmodel_cmd (callable): Method for getting the getmodel command, by default
            ``GenerateLossesCmd.get_getmodel_cmd`` is used.
        custom_gulcalc_log_start (str or None): Log message produced when the custom gulcalc
            binary process starts.
        custom_gulcalc_log_finish (str or None): Log message produced when the custom gulcalc
            binary process ends.
        custom_args (dict): Extra arguments forwarded to downstream functions.
        fmpy_low_memory (bool): use memory map instead of RAM to store the loss array.
        fmpy_sort_output (bool): order fmpy output by item_id.
        summarypy_low_memory (bool): Pass ``-m`` to ``summarypy`` so it writes a ``.idx``
            side-file, consumed by the legacy ktools leccalc/aalcalc binaries.
        event_shuffle (int or None): Event shuffle rule override.
        gulmc (bool): use the full Monte Carlo gulcalc python version.
        gul_random_generator (int): random number generator to use in gulmc or gulpy
            (0: Mersenne-Twister, 1: Latin Hypercube, 2: Latin Hypercube on Philox4x32-7).
        gulmc_effective_damageability (bool): use the effective damageability to draw loss samples
            instead of the full Monte Carlo method.
        gulmc_vuln_cache_size (int): size in MB of the cache for the vulnerability calculations.
        model_py_server (bool): run the data server for modelpy.
        peril_filter (list): list of perils to include (all included if empty).
        join_summary_info (bool): join summary id information to outputcalc csvs.
        base_df_engine (str): The engine to use when loading dataframes.
        model_df_engine (str): The engine to use when loading model dataframes.
        dynamic_footprint (bool): Enable dynamic footprint mode.
        section_merge (str): Dynamic footprint section merge option for ``gulmc``.
        analysis_pk (int or None): analysis primary key reported with progress pings. When set,
            no local socket-server is started.
        socket_server_size (int or None): total number of events, passed to the local
            socket-server that reports run progress.
        socket_server_port (int or None): port the local socket-server listens on.
        log_level (int or None): Enable logging of pytools subprocesses.

    Returns:
        dict: The run's progress totals: ``gul_processes``, the number of GUL processes that report
            ``gul_ready`` (from :func:`create_bash_analysis`), and ``outputs_total``, the number of
            output processes that report completion (from :func:`create_bash_outputs`).
    """
    model_df_engine = model_df_engine or base_df_engine

    params = bash_params(
        max_process_id=max_process_id,
        analysis_settings=analysis_settings,
        num_reinsurance_iterations=num_reinsurance_iterations,
        fifo_tmp_dir=fifo_tmp_dir,
        gul_alloc_rule=gul_alloc_rule,
        il_alloc_rule=il_alloc_rule,
        ri_alloc_rule=ri_alloc_rule,
        num_gul_per_lb=num_gul_per_lb,
        num_fm_per_lb=num_fm_per_lb,
        stderr_guard=stderr_guard,
        bash_trace=bash_trace,
        filename=filename,
        _get_getmodel_cmd=_get_getmodel_cmd,
        custom_gulcalc_log_start=custom_gulcalc_log_start,
        custom_gulcalc_log_finish=custom_gulcalc_log_finish,
        custom_args=custom_args,
        fmpy_low_memory=fmpy_low_memory,
        fmpy_sort_output=fmpy_sort_output,
        summarypy_low_memory=summarypy_low_memory,
        event_shuffle=event_shuffle,
        gulmc=gulmc,
        gul_random_generator=gul_random_generator,
        gulmc_effective_damageability=gulmc_effective_damageability,
        gulmc_vuln_cache_size=gulmc_vuln_cache_size,
        model_py_server=model_py_server,
        peril_filter=peril_filter,
        join_summary_info=join_summary_info,
        model_df_engine=model_df_engine,
        dynamic_footprint=dynamic_footprint,
        section_merge=section_merge,
        log_level=log_level
    )

    # remove the file if it already exists
    if os.path.exists(filename):
        os.remove(filename)

    params['analysis_pk'] = analysis_pk
    params['socket_server_size'] = socket_server_size
    params['socket_server_port'] = socket_server_port

    with bash_wrapper(filename, bash_trace, stderr_guard):
        gul_processes = create_bash_analysis(**params)
        outputs_total = create_bash_outputs(**params)
    return {'gul_processes': gul_processes, 'outputs_total': outputs_total}


def add_server_call(call, analysis_pk=None, socket_server_port=None):
    """Inject WebSocket/HTTP or socket-server flags into a GUL command string.

    If ``analysis_pk`` is provided and either the environment variables
    ``OASIS_WEBSOCKET_URL``/``OASIS_WEBSOCKET_PORT`` (websocket mode) or
    ``OASIS_ANALYSIS_STATUS_URL`` (HTTP mode) are set, the ``gulmc``/``gulpy``
    invocation within *call*, and any ``modelpy`` feeding ``gulpy``, is
    augmented with ``--socket-server`` and ``--analysis-pk`` flags.  Otherwise, the ``--socket-server`` flag is set
    to ``IP:port`` when a port is known.

    Args:
        call (str): The full pipeline command string.
        analysis_pk (int or None): Analysis primary key for WebSocket mode.
        socket_server_port (int or None): Pre-checked available port to use.

    Returns:
        str: The (possibly modified) command string.
    """
    if '| gul' not in call:
        return call
    server_flags = get_server_flags(analysis_pk, socket_server_port)
    if not server_flags:
        return call
    return re.sub(r'(\bgulmc\b|\bgulpy\b|\bmodelpy\b)', lambda m: f"{m.group(1)}{server_flags}", call)


def has_platform_progress(analysis_pk):
    """Whether progress updates for this run go to the platform: it has an ``analysis_pk`` and a platform target is set.

    Args:
        analysis_pk (int or None): Analysis primary key for platform runs.

    Returns:
        bool: True if updates go to the platform.
    """
    return analysis_pk is not None and platform_progress_configured()


def get_server_flags(analysis_pk=None, socket_server_port=None):
    """Progress-update flags for a pytool command, with a leading space, or '' if there is nowhere to report to.

    With an ``analysis_pk`` and either ``OASIS_WEBSOCKET_URL``/``OASIS_WEBSOCKET_PORT`` or
    ``OASIS_ANALYSIS_STATUS_URL`` set, updates go to the platform. Otherwise, with a
    ``socket_server_port``, they go to the local socket server on that port.

    Args:
        analysis_pk (int or None): Analysis primary key for platform runs.
        socket_server_port (int or None): Port of the local socket server.

    Returns:
        str: The flags to insert after the tool name.
    """
    if has_platform_progress(analysis_pk):
        return f" --socket-server='True' --analysis-pk='{analysis_pk}'"
    if socket_server_port is not None:
        return f" --socket-server='{socket_server_port}'"
    return ""
