import glob
import logging
import os
import shutil
import subprocess
import json
import re
import time

from ..utils.exceptions import OasisException
from ..utils.log import oasis_log
from ..utils.ping import oasis_ping
from .bash import (bash_wrapper, check_custom_gulcalc_can_read_inputs, create_bash_analysis,
                   create_bash_outputs, genbash, genbash_params, has_platform_progress, write_bash_script)
from .orchestrator.kernel import command as orchestrator_command
from .orchestrator.kernel import run_plan
from .orchestrator.plan import Unsupported, plan_from_bash_params
from .resource_monitor import MONITORED_TOOLS, ResourceMonitor

logger = logging.getLogger(__name__)

ORCHESTRATOR_FALLBACK_WARNING = 'The orchestrator cannot run this analysis (%s): running the kernel with the bash script instead'


def orchestrator_plan(params, script):
    """The orchestrator's plan of the run ``params`` describes, or None when it must run with bash.

    Args:
        params (dict): bash_params of the run.
        script (str): the script bash runs; the run directory is its directory, as the script ``cd``s there.

    Returns:
        Plan | None: the plan; None after logging a warning with the reason when the planner raises ``Unsupported``.
    """
    try:
        return plan_from_bash_params(params, run_dir=os.path.dirname(os.path.abspath(script)))
    except Unsupported as exc:
        logger.warning(ORCHESTRATOR_FALLBACK_WARNING, exc.reason)
        return None


def _snapshot_log_dir(log_dir):
    """(path -> (size, mtime)) for every regular file under log_dir."""
    snapshot = {}
    for root, _dirs, files in os.walk(log_dir):
        for name in files:
            path = os.path.join(root, name)
            try:
                st = os.stat(path)
            except OSError:
                # file replaced/removed between listing and stat - not settled
                continue
            snapshot[path] = (st.st_size, st.st_mtime)
    return snapshot


def _wait_for_log_writers(log_dir, timeout=30, poll_interval=0.5, stable_seconds=10.0):
    """Block until files under log_dir stop changing, or timeout elapses.

    Only called once `_find_incomplete_pytool_logs` has already found something
    missing its "finish" marker - so this exists purely to give a genuinely
    still-running (but not yet finished) worker a chance to catch up, not as
    a blanket tax on every run. It does not raise on its own timeout: the
    caller always re-checks completeness afterward and raises with the
    specific tool/files still missing, which is a more useful error than a
    generic "timed out waiting" here.

    bash's `wait` only reaps the direct child PIDs it captured with `$!`.
    A pytool (e.g. gulmc, fmpy) that internally forks worker processes for
    parallel computation can leave those workers running past that point,
    still writing to their log files, since they are reparented rather than
    tracked by the script's `wait` calls. Without this check, callers that
    archive `log_dir` immediately after `run_analysis`/`run_outputs` returns
    can capture a snapshot with truncated log files.

    Settled means every file's (size, mtime) has been unchanged for at least
    `stable_seconds`. This needs no special permissions and works regardless
    of which host/process is writing, but a short window gives false
    positives whenever a writer has a quiet gap (e.g. it is still computing
    between log lines), so `stable_seconds` should comfortably exceed that.
    """
    log_dir = os.path.abspath(log_dir)
    logging.debug("Waiting for writers under %s to finish", log_dir)
    deadline = time.time() + timeout
    previous = _snapshot_log_dir(log_dir)
    stable_since = None
    attempt = 0
    while time.time() < deadline:
        attempt += 1
        time.sleep(poll_interval)
        current = _snapshot_log_dir(log_dir)

        if current == previous:
            stable_since = stable_since or time.time() - poll_interval
            if time.time() - stable_since >= stable_seconds:
                logging.debug("Files under %s settled after %d attempt(s)", log_dir, attempt)
                return
        else:
            stable_since = None

        logging.debug("Attempt %d: files under %s not yet settled", attempt, log_dir)
        previous = current
    logging.warning(
        "Timed out after %.1fs waiting for files under %s to stop changing",
        timeout, log_dir,
    )


def _find_incomplete_custom_gulcalc(log_dir, log_start, log_finish):
    """Return how many custom gulcalc processes logged `log_start` but not `log_finish`.

    Custom gulcalc binaries write to `gul_stderror.err` in log_dir rather than
    to a pytool log, so they are counted by line markers instead, matched as
    plain substrings. The file holds raw stderr from a third-party
    binary, so bytes that are not valid UTF-8 are replaced rather than failing
    the check. Returns 0 when either marker is unset or the file does not exist.
    """
    path = os.path.join(log_dir, 'gul_stderror.err')
    if not (log_start and log_finish and os.path.isfile(path)):
        return 0
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
    except OSError:
        logging.warning("Could not read %s to count custom gulcalc processes", path)
        return 0
    started = sum(log_start in line for line in lines)
    finished = sum(log_finish in line for line in lines)
    return max(started - finished, 0)


def _find_incomplete_pytool_logs(log_dir, custom_gulcalc_log_start=None, custom_gulcalc_log_finish=None):
    """Return {tool: [path, ...]} for every pytool log under log_dir missing its 'finish' marker.

    Empty dict means every log file found reached "finish" (see
    oasislmf/pytools/utils.py's `redirect_logging`, which writes 'finishing
    process' on a clean exit) - i.e. nothing here needs waiting or raising on.
    When both custom gulcalc markers are given, lost custom gulcalc processes
    are reported under 'gulcalc', with `gul_stderror.err` listed once per lost
    process.
    """
    lost = {}
    for tool in sorted(MONITORED_TOOLS):
        log_files = glob.glob(os.path.join(log_dir, f'{tool}_[0-9]*.log'))
        if not log_files:
            continue
        missing = []
        for path in log_files:
            try:
                with open(path) as f:
                    content = f.read()
            except OSError:
                missing.append(path)
                continue
            if 'finish' not in content:
                missing.append(path)
        if missing:
            lost[tool] = missing
    lost_gulcalc = _find_incomplete_custom_gulcalc(log_dir, custom_gulcalc_log_start, custom_gulcalc_log_finish)
    if lost_gulcalc:
        lost['gulcalc'] = [os.path.join(log_dir, 'gul_stderror.err')] * lost_gulcalc
    return lost


def _ensure_pytool_logs_complete(log_dir, custom_gulcalc_log_start=None, custom_gulcalc_log_finish=None):
    """Check log_dir is complete; if not, wait for stragglers and check again.

    Cheap in the common case: if every pytool log already has its "finish"
    marker by the time the bash script's tracked process has exited, this
    returns immediately with no polling at all. Only when something is
    actually missing does it fall back to `_wait_for_log_writers` (to give a
    genuinely still-running, reparented worker a chance to catch up) and
    re-check - raising `OasisException`, naming exactly which tool/files are
    still incomplete, only if it's still missing after that.

    Args:
        log_dir (str): Directory holding the script's pytool logs.
        custom_gulcalc_log_start (str or None): Line a custom gulcalc binary
            writes to `gul_stderror.err` when it starts.
        custom_gulcalc_log_finish (str or None): Line a custom gulcalc binary
            writes to `gul_stderror.err` when it finishes.
    """
    lost = _find_incomplete_pytool_logs(log_dir, custom_gulcalc_log_start, custom_gulcalc_log_finish)
    if not lost:
        return

    logging.warning(
        "Incomplete pytool logs found under %s before any wait: %s - waiting for stragglers to finish",
        log_dir, lost,
    )
    _wait_for_log_writers(log_dir)
    lost = _find_incomplete_pytool_logs(log_dir, custom_gulcalc_log_start, custom_gulcalc_log_finish)
    if lost:
        summary = ", ".join(f"{tool} ({len(paths)} lost)" for tool, paths in lost.items())
        raise OasisException(
            "Incomplete pytool logs found under {}: {}. Details: {}".format(log_dir, summary, lost)
        )


@oasis_log()
def run(analysis_settings,
        number_of_processes=-1,
        set_alloc_rule_gul=None,
        set_alloc_rule_il=None,
        set_alloc_rule_ri=None,
        run_debug=False,
        custom_gulcalc_cmd=None,
        custom_gulcalc_log_start=None,
        custom_gulcalc_log_finish=None,
        custom_get_getmodel_cmd=None,
        custom_gulcalc_supports_packing=False,
        filename='run_kernel.sh',
        df_engine='oasis_data_manager.df_reader.reader.OasisPandasReader',
        model_df_engine=None,
        dynamic_footprint=False,
        resource_monitor_interval=1,
        disable_resource_report=False,
        log_level=None,
        orchestrator=False,
        **kwargs
        ):
    """Run the whole kernel (analysis then outputs) for ``analysis_settings`` in the directory of ``filename``.

    A bash script is generated at ``filename`` by ``genbash`` and executed. With ``orchestrator`` set, the script is
    still written (the record of the run, read by ``rerun``), but the run is made by the orchestrator from the same
    parameters (``orchestrator.kernel.run_plan``), unless the planner does not support it (for example a custom
    gulcalc or getmodel command): then a warning gives the reason and the script is run as without the option.

    Raises:
        subprocess.CalledProcessError: the kernel failed, or its pytool logs are incomplete.
    """
    model_df_engine = model_df_engine or df_engine

    #  MOVED into bash_params #########################################
    #  keep here for the moment and refactor after testing
    #
    #  Example:
    #  from .bash import get_complex_model_cmd
    #  <var> = get_complex_model_cmd(custom_gulcalc_cmd, analysis_settings)
    #
    # If `given_gulcalc_cmd` is set then always run as a complex model
    # and raise an exception when not found in PATH
    if custom_gulcalc_cmd:
        if not shutil.which(custom_gulcalc_cmd):
            raise OasisException(
                'Run error: Custom Gulcalc command "{}" explicitly set but not found in path.'.format(custom_gulcalc_cmd)
            )
    # when not set then fallback to previous behaviour:
    # Check if a custom binary `<supplier>_<model>_gulcalc` exists in PATH
    else:
        inferred_gulcalc_cmd = "{}_{}_gulcalc".format(
            analysis_settings.get('model_supplier_id'),
            analysis_settings.get('model_name_id'))
        if shutil.which(inferred_gulcalc_cmd):
            custom_gulcalc_cmd = inferred_gulcalc_cmd

    check_custom_gulcalc_can_read_inputs(
        'input', custom_gulcalc_cmd or (custom_get_getmodel_cmd and 'custom_get_getmodel_cmd'),
        custom_gulcalc_supports_packing)

    # TODO: should be integrated into bash.py
    if custom_gulcalc_cmd:
        if not custom_get_getmodel_cmd:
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
                    cmd = '({}) 2>> log/gul_stderror.err'.format(cmd)

                return cmd

    ###########################################################

    genbash_args = dict(
        gul_alloc_rule=set_alloc_rule_gul,
        il_alloc_rule=set_alloc_rule_il,
        ri_alloc_rule=set_alloc_rule_ri,
        bash_trace=run_debug,
        filename=filename,
        _get_getmodel_cmd=custom_get_getmodel_cmd,
        custom_gulcalc_log_start=custom_gulcalc_log_start,
        custom_gulcalc_log_finish=custom_gulcalc_log_finish,
        model_df_engine=model_df_engine,
        dynamic_footprint=dynamic_footprint,
        log_level=log_level,
        **kwargs,
    )
    plan = params = None
    if orchestrator:
        params = genbash_params(number_of_processes, analysis_settings, **genbash_args)
        plan = orchestrator_plan(params, filename)

    # Calls run_analysis + run_outputs in a single script
    if params is None:
        progress_totals = genbash(number_of_processes, analysis_settings, **genbash_args)
    else:
        progress_totals = write_bash_script(params)
    if plan is None and has_platform_progress(kwargs.get('analysis_pk')):
        oasis_ping({'analysis_pk': kwargs['analysis_pk'], **progress_totals})
    monitor = ResourceMonitor(
        output_dir='log',
        poll_interval=resource_monitor_interval,
        enabled=not disable_resource_report,
    )
    if plan is not None:
        cmd = orchestrator_command('all', filename)
        stdout = run_plan(plan, params, 'all', 'log', filename, monitor=monitor).encode('utf-8')
    else:
        cmd = ['bash', filename]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
        monitor.start(proc.pid)
        stdout, _ = proc.communicate()
        monitor.stop()
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, cmd, output=stdout)
    logging.info(stdout.decode('utf-8'))
    try:
        _ensure_pytool_logs_complete(
            os.path.join(os.path.dirname(os.path.abspath(filename)), 'log'),
            custom_gulcalc_log_start or analysis_settings.get('model_custom_gulcalc_log_start'),
            custom_gulcalc_log_finish or analysis_settings.get('model_custom_gulcalc_log_finish'),
        )
    except OasisException as e:
        # Callers such as GenerateLosses dump the run logs and call rerun() on CalledProcessError.
        raise subprocess.CalledProcessError(
            1, cmd, output=stdout + f'\n[ERROR] {e}\n'.encode('utf-8')
        ) from e


# matches a trailing output redirect (e.g. `> /path/to/fifo` or `2>> log/err`)
STALE_REDIRECT_RE = re.compile(r'\s*\d*>>?\s*\S+$')


def rerun():
    """A function to find where an error was made and to rerun that part of the script without
    NumBa to give better error messages
    """
    try:
        with open("event_error.json", "r") as f:
            event_error = json.load(f).get("event_id")
    except FileNotFoundError:
        return

    env = os.environ.copy()
    env['NUMBA_DISABLE_JIT'] = "1"
    eve_cmd = f"printf 'event_id\n {event_error}\n' | csvtobin eve"
    kernel_pipeline = ''

    with open("run_kernel.sh", "r") as bash_script:
        for line in bash_script:
            if "( ( eve" in line:
                kernel_pipeline = re.split(r'\||\)', line)
                break

    gul_cmd = [cmd.strip() for cmd in kernel_pipeline if cmd.strip().startswith(('gul'))].pop(0)
    fm_cmds = [cmd.strip() for cmd in kernel_pipeline if cmd.strip().startswith(('fm'))]

    # strip a trailing output redirect from the extracted command (e.g. to a fifo whose
    # reader has already exited in the main run) before pointing it at our own output file
    gul_cmd = STALE_REDIRECT_RE.sub('', gul_cmd).strip()

    pipe_output = "/tmp/il_P1"
    summary_output = "/tmp/il_S1_summary_P1"
    gul_output = f"{event_error}_gul.bin"

    gul_pipe = f"{eve_cmd} | {gul_cmd} -o {gul_output}"
    with open("gul_errors.log", "w") as error_log:
        subprocess.run(gul_pipe, shell=True, env=env, stderr=error_log)

    fm_input = gul_output
    for i in range(len(fm_cmds)):
        fm_cmd = STALE_REDIRECT_RE.sub('', fm_cmds[i]).strip()
        fm_output = f"{event_error}_fm{i + 1}.bin"
        fm_pipe = f"{fm_cmd} -o {fm_output} -i {fm_input}"
        with open("fm_errors.log", "a") as error_log:
            subprocess.run(fm_pipe, shell=True, env=env, stderr=error_log)
        fm_input = fm_output

    summary_pipe = f"summarypy -t il -m -1 {summary_output} < {fm_input}"
    with open("summary_errors.log", "w") as error_log:
        subprocess.run(summary_pipe, shell=True, env=env, stderr=error_log)


@oasis_log()
def run_analysis(**params):
    """Run the analysis of every partition, or of partition ``process_number`` alone, from ``bash_params``.

    The analysis script is written at ``params['filename']`` and executed. With ``params['orchestrator']`` set and a
    run the planner supports, the script is written but the orchestrator runs the analysis instead, with the same work
    files (``orchestrator.kernel``, mode ``analysis``); otherwise a warning gives the reason and the script is run.

    Returns:
        tuple: ``(params['fifo_queue_dir'], run log text)``.

    Raises:
        subprocess.CalledProcessError: the kernel failed.
    """
    resource_monitor_interval = params.pop('resource_monitor_interval', 1.0)
    disable_resource_report = params.pop('disable_resource_report', False)
    plan = orchestrator_plan(params, params['filename']) if params.pop('orchestrator', False) else None

    with bash_wrapper(params['filename'],
                      params['bash_trace'],
                      params['stderr_guard'],
                      log_sub_dir=params.get("process_number", None),
                      process_number=params.get("process_number", None)):
        gul_processes = create_bash_analysis(**params)
    if plan is None and has_platform_progress(params.get('analysis_pk')):
        oasis_ping({'analysis_pk': params['analysis_pk'], 'gul_processes': gul_processes})

    process_number = params.get('process_number')
    run_dir = os.path.dirname(params['filename'])
    log_root = os.path.join(run_dir, 'log')
    monitor_dir = os.path.join(log_root, str(process_number)) if process_number else log_root
    monitor = ResourceMonitor(output_dir=monitor_dir, poll_interval=resource_monitor_interval, generate_report=False,
                              enabled=not disable_resource_report)
    if plan is not None:
        log_dir = os.path.join('log', str(process_number)) if process_number else 'log'
        bash_trace = run_plan(plan, params, 'analysis', log_dir, params['filename'], monitor=monitor)
        logging.debug("run_analysis: orchestrator run finished, checking log completeness in %s", monitor_dir)
        check_start = time.time()
    else:
        proc = subprocess.Popen(['bash', params['filename']], stdout=subprocess.PIPE)
        monitor.start(proc.pid)
        stdout, _ = proc.communicate()
        monitor.stop()
        logging.debug("run_analysis: bash script (pid=%s) exited with code %s, checking log completeness in %s",
                      proc.pid, proc.returncode, monitor_dir)
        check_start = time.time()

        # Check for bash errors
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, ['bash', params['filename']], output=stdout)

        bash_trace = stdout.decode('utf-8')
    logging.info(bash_trace)

    # Check and wait for loggers to complete
    _ensure_pytool_logs_complete(
        monitor_dir,
        params.get('custom_gulcalc_log_start'),
        params.get('custom_gulcalc_log_finish'),
    )
    logging.debug("run_analysis: log completeness check for %s took %.2fs", monitor_dir, time.time() - check_start)
    return params['fifo_queue_dir'], bash_trace


@oasis_log()
def run_outputs(**params):
    """Run the output stage (katpy, aalpy, lecpy over ``work/``, then cleanup) from ``bash_params``.

    The outputs script is written at ``params['filename']`` and executed. With ``params['orchestrator']`` set and a
    run the planner supports, the script is written but the orchestrator runs the output jobs instead
    (``orchestrator.kernel``, mode ``outputs``); otherwise a warning gives the reason and the script is run.

    Returns:
        str: the run log text.

    Raises:
        subprocess.CalledProcessError: the kernel failed.
    """
    resource_monitor_interval = params.pop('resource_monitor_interval', 1.0)
    disable_resource_report = params.pop('disable_resource_report', False)
    plan = orchestrator_plan(params, params['filename']) if params.pop('orchestrator', False) else None

    with bash_wrapper(params['filename'], params['bash_trace'], params['stderr_guard'],
                      log_sub_dir='out'):
        outputs_total = create_bash_outputs(**params)
    if plan is None and has_platform_progress(params.get('analysis_pk')):
        oasis_ping({'analysis_pk': params['analysis_pk'], 'outputs_total': outputs_total})

    run_dir = os.path.dirname(params['filename'])
    log_root = os.path.join(run_dir, 'log')
    monitor = ResourceMonitor(output_dir=os.path.join(log_root, 'out'), poll_interval=resource_monitor_interval,
                              log_root=log_root, enabled=not disable_resource_report)
    out_log_dir = os.path.join(log_root, 'out')
    if plan is not None:
        bash_trace = run_plan(plan, params, 'outputs', os.path.join('log', 'out'), params['filename'], monitor=monitor)
        logging.debug("run_outputs: orchestrator run finished, checking log completeness in %s", out_log_dir)
        check_start = time.time()
    else:
        proc = subprocess.Popen(['bash', params['filename']], stdout=subprocess.PIPE)
        monitor.start(proc.pid)
        stdout, _ = proc.communicate()
        monitor.stop()
        logging.debug("run_outputs: bash script (pid=%s) exited with code %s, checking log completeness in %s",
                      proc.pid, proc.returncode, out_log_dir)
        check_start = time.time()

        # Check for bash errors
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, ['bash', params['filename']], output=stdout)

        bash_trace = stdout.decode('utf-8')
    logging.info(bash_trace)

    # Check and wait for loggers to complete
    _ensure_pytool_logs_complete(out_log_dir)
    logging.debug("run_outputs: log completeness check for %s took %.2fs", out_log_dir, time.time() - check_start)
    return bash_trace
