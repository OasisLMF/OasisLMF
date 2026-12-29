"""Run a kernel step from ``bash_params`` with the orchestrator, in place of the script ``genbash`` would run.

``execution/runner.py`` calls ``run_plan`` for the three kernel steps when the ``orchestrator`` option is on and the
planner supports the run (``plan.plan_from_bash_params`` raises ``Unsupported`` otherwise):

* ``all`` (``runner.run``, the whole ``generate-losses``): every chunk, then the output jobs;
* ``analysis`` (``runner.run_analysis``, ``generate-losses-chunk``): every chunk, or with ``process_number`` only that
  one, into ``<process_number>.work/``; no output jobs;
* ``outputs`` (``runner.run_outputs``, ``generate-losses-output``): the output jobs only, over the work files the
  analysis left in ``work/``.

Each step does what its bash script does around the pipelines: it empties its log directory (``bash_wrapper``),
the analysis removes the previous output files and work files as ``create_bash_analysis`` does, and the work files
are removed after the outputs when ``remove_working_files`` is set, as ``create_bash_outputs`` does. The work files
have the names bash gives them, so a chunk run by bash and one run by the orchestrator are interchangeable.

Logs go where the script's would: the workers' stdout and stderr to ``<log_dir>/orchestrator_worker_<n>.out`` and
``.err``, the log records and Python warnings of the stages to a pytools-style log file per worker,
``<log_dir>/orchestrator_worker_<n>_<pid>_<uuid>.log`` at ``log_level`` (``worker.py``), the pytools logs of the output
jobs (``OASIS_PYTOOLS_LOG_DIR``) to ``<log_dir>``, and a run log, the counterpart of the script's stdout, to
``<log_dir>/orchestrator.log``. The workers' log files are not named after ``MONITORED_TOOLS``, so the runner's
pytools-log completeness check does not apply to them; a worker that fails fails the run itself. A failure is
appended to ``<log_dir>/stderror.err``, where the script's error trap writes, and raised as
``subprocess.CalledProcessError`` as a failed script is.

bash's stderr guard (``stderr_guard`` in bash_params, off with ``kernel_disable_guard``) is mirrored with the pool
executor: the workers' stderr (``orchestrator_worker_<n>.err``) is appended to ``stderror.err`` as the guarded
commands' ``2>> $LOG_DIR/stderror.err`` appends theirs, and a line that is not a Python warning fails the run
(``pool.stderr_errors``). A distributed chunk also fails, as its script does, when one of its ``P<k>.bin`` work files
is empty. The inline executor runs in this process and has no stderr of its own to check.

The pool is sized by the resource manager (``resources.ResourceManager``) by default: it starts two workers and grows
or shrinks the pool from measured memory and CPU, never above ``n_workers``; its decisions are in the run log. The
events are split into ``max_process_id`` chunks as bash's partitions, so the files are bash's whatever the pool size;
``chunk_factor`` splits a whole run more finely.

Progress is reported while the chunks run as ``gulmc --socket-server`` reports it in the script
(``progress.ProgressReporter``): pings to the platform when bash_params has an ``analysis_pk`` and a platform target
is configured (``platform_progress_configured``), the local progress bar when it has a ``socket_server_size``, else
nothing. With a platform target configured, the run also announces its ``gul_processes`` and ``outputs_total`` and
sends ``gul_ready`` and one ``outputs_complete`` per output job, as the script's tools do.
"""
import fnmatch
import glob
import importlib
import os
import shutil
import subprocess
import time

from oasislmf.utils.defaults import SERVER_UPDATE_TIME
from oasislmf.utils.ping import oasis_ping, platform_progress_configured

from .chunks import read_events
from .outputs import jobs_for_chunks
from .progress import ProgressReporter, platform_totals
from .resources import GB, ResourceManager

EXECUTORS = {'inline': 'oasislmf.execution.orchestrator.inline', 'pool': 'oasislmf.execution.orchestrator.pool'}
MODES = ('all', 'analysis', 'outputs')
EVENTS_FILE = os.path.join('input', 'events.bin')
RUN_LOG = 'orchestrator.log'
STDERR_LOG = 'stderror.err'
KEPT_OUTPUTS = ('*summary-info*', '*.json')
RUN_PLAN = 'oasislmf.execution.orchestrator.kernel.run_plan'


def get_executor(name):
    """Import and return the executor module registered under ``name`` in ``EXECUTORS``; the others are not imported.

    Args:
        name (str): ``inline`` or ``pool``.

    Returns:
        module: a module exposing ``run_chunks``.

    Raises:
        ValueError: ``name`` is not a key of ``EXECUTORS``.
    """
    if name not in EXECUTORS:
        raise ValueError(f'unknown executor {name!r}, expected one of {sorted(EXECUTORS)}')
    return importlib.import_module(EXECUTORS[name])


def command(mode, script):
    """The command a ``CalledProcessError`` of an orchestrated step names, in place of ``['bash', script]``.

    The step runs in this process, not as a command: it is named by the function that ran it, so that nobody looks
    for an executable of that name.
    """
    return [RUN_PLAN, mode, script]


def _in_run_dir(run_dir, path):
    """``path``, taken in ``run_dir`` unless absolute."""
    return path if os.path.isabs(path) else os.path.join(run_dir, path)


def empty_dir(path, create=True):
    """Remove everything inside ``path`` (``rm -R -f path/*``); create ``path`` if it does not exist and ``create``."""
    if os.path.isdir(path):
        for name in os.listdir(path):
            entry = os.path.join(path, name)
            if os.path.isdir(entry) and not os.path.islink(entry):
                shutil.rmtree(entry)
            else:
                os.remove(entry)
    elif create:
        os.makedirs(path, exist_ok=True)


def remove_previous_outputs(output_dir):
    """Remove the files under ``output_dir`` but the summary-info and JSON ones, as the analysis script does.

    That is ``find output -type f -not -name '*summary-info*' -not -name '*.json' -exec rm -R -f {} +``.
    """
    for root, _dirs, files in os.walk(output_dir):
        for name in files:
            if not any(fnmatch.fnmatch(name, pattern) for pattern in KEPT_OUTPUTS):
                os.remove(os.path.join(root, name))


def _log_env(log_dir, log_level):
    """``os.environ`` plus the pytools log directory and level the workers and output jobs log at."""
    env = dict(os.environ)
    env['OASIS_PYTOOLS_LOG_DIR'] = log_dir
    if log_level is not None:
        env['OASIS_PYTOOLS_LOG_LEVEL'] = str(log_level)
    return env


def append_worker_stderr(log_dir):
    """Append the workers' stderr files to ``<log_dir>/stderror.err``, in worker order."""
    paths = sorted(glob.glob(os.path.join(log_dir, 'orchestrator_worker_*.err')),
                   key=lambda path: int(os.path.basename(path).split('_')[-1].split('.')[0]))
    with open(os.path.join(log_dir, STDERR_LOG), 'ab') as out:
        for path in paths:
            with open(path, 'rb') as f:
                shutil.copyfileobj(f, out)


def empty_chunk_outputs(run_dir, process_number):
    """The empty ``P<k>.bin`` files under ``<k>.work``, the files the chunk script requires to be non-empty."""
    name = f'P{process_number}.bin'
    empty = []
    for root, _dirs, files in os.walk(os.path.join(run_dir, f'{process_number}.work')):
        if name in files and os.path.getsize(os.path.join(root, name)) == 0:
            empty.append(os.path.relpath(os.path.join(root, name), run_dir))
    return sorted(empty)


def _manager_lines(summary):
    """The run log's lines on the resource manager: every decision and warning, then the measurements."""
    if not summary:
        return []
    lines = [f"resource manager: {d['text']}" for d in summary['decisions']]
    lines += [f'resource manager warning: {w}' for w in summary['warnings']]
    peaks = summary['worker_peak_bytes'].values()
    lines.append(f"resource manager: at most {summary['max_live_workers']} live workers of {summary['max_workers']}, "
                 f"margin {(summary['margin_bytes'] or 0) / GB:.2f} GB, estimate {summary['estimate_bytes'] / GB:.2f} GB per worker, "
                 f"worker peak {max(peaks, default=0) / GB:.2f} GB, {summary['samples']} samples")
    return lines


def _run_log(plan, mode, stats, chunk_numbers, n_workers, error=None, n_chunks=None, manager=None):
    """The lines of the run log."""
    sizing = f'at most {n_workers} workers (resource manager)' if manager is not None else f'{n_workers} workers'
    lines = [f'orchestrator: {mode}, executor {stats.get("executor", "pool") if stats else "pool"}, {sizing}, '
             f'chunks {chunk_numbers} of {plan.n_chunks if n_chunks is None else n_chunks}']
    if stats:
        for chunk in stats.get('chunks', []):
            lines.append(f"chunk {chunk['chunk']}: {chunk['events']} events, {chunk['seconds']:.2f} s, worker {chunk.get('worker', 0)}")
        for job in stats.get('jobs', []):
            lines.append(f"output job {job['tool']} {' '.join(job['outputs'])}: {job['seconds']:.2f} s, worker {job.get('worker', 0)}")
        lines.append(f"done: {stats.get('events', 0)} events, {len(stats.get('jobs', []))} output jobs, "
                     f"{stats.get('wall_seconds', 0.0):.2f} s (setup {stats.get('setup_seconds', 0.0):.2f} s, "
                     f"output jobs {stats.get('output_seconds', 0.0):.2f} s)")
    if manager is not None:
        lines += _manager_lines(manager.summary())
    if error is not None:
        lines.append(f'FAILED: {error}')
    return '\n'.join(lines) + '\n'


def _failure(plan, mode, stats, chunk_numbers, n_workers, message, log_dir, script, t_start, n_chunks=None, manager=None):
    """Write a failed run's run log and ``stderror.err`` line; the ``CalledProcessError`` to raise."""
    text = _run_log(plan, mode, stats, chunk_numbers, n_workers, error=message, n_chunks=n_chunks, manager=manager)
    with open(os.path.join(log_dir, RUN_LOG), 'w') as f:
        f.write(text)
    with open(os.path.join(log_dir, STDERR_LOG), 'a') as f:
        f.write(f'orchestrator {mode} failed after {time.perf_counter() - t_start:.2f} s\n{message}\n')
    return subprocess.CalledProcessError(1, command(mode, script), output=text.encode('utf-8'))


def chunk_count(plan, mode, n_events, n_workers, chunk_factor):
    """The number of chunks K the events of a step are split into.

    The plan's partition count (``max_process_id``), so that every work file is named and filled as bash's, except
    for a whole run (mode ``all``, no ``process_number``) with ``chunk_factor`` above 1: then ``chunk_factor`` chunks
    per worker, ``min(n_events, chunk_factor * n_workers)``, but never fewer than the plan's. Nothing outside the run
    reads its work files, and the output jobs are given the new count (``outputs.jobs_for_chunks``).
    """
    if mode != 'all' or plan.process_number is not None or chunk_factor <= 1:
        return plan.n_chunks
    return max(plan.n_chunks, min(n_events, int(chunk_factor * n_workers)))


def run_plan(plan, bash_params, mode, log_dir, script, executor='pool', n_workers=None, progress_interval=SERVER_UPDATE_TIME,
             monitor=None, resource_manager=True, chunk_factor=1, manager_options=None):
    """Run one kernel step of a plan, with the side effects its bash script has.

    Args:
        plan (Plan): from ``plan_from_bash_params(bash_params)``; its ``spec.run_dir`` is the directory the script
            would run in, and relative paths are taken in it.
        bash_params (dict): the dict the plan was made from; ``work_dir``, ``work_kat_dir``, ``output_dir``,
            ``remove_working_files``, ``analysis_pk``, ``socket_server_size``, ``log_level``, ``stderr_guard`` and
            ``process_number`` are read.
        mode (str): ``all``, ``analysis`` or ``outputs`` (see the module docstring).
        log_dir (str): the step's log directory (``log``, ``log/<process_number>`` or ``log/out``), relative to the
            run directory or absolute.
        script (str): the script bash would have run, named in errors.
        executor (str): ``pool`` (default) or ``inline``.
        n_workers (int, optional): worker processes; by default one per chunk computed (``max_process_id``, or 1 for
            a single distributed chunk), and for the outputs step one per partition. With the resource manager, the
            hard maximum.
        progress_interval (float): seconds between two progress reports of a worker.
        monitor (ResourceMonitor, optional): started with this process's id once the log directory is emptied, and
            stopped when the run ends.
        resource_manager (bool): with the pool executor, size the pool from measured memory and CPU
            (``resources.ResourceManager``) instead of starting n_workers workers; its decisions are in the run log.
        chunk_factor (int): for a whole run (mode ``all``), split the events into this many chunks per worker
            (``chunk_count``); 1, the default, keeps bash's partitions and so bash's work and output files byte for byte.
        manager_options (dict, optional): keyword arguments of ``ResourceManager`` (``initial_workers``, ``margin``...).

    Returns:
        str: the run log, also written to ``<log_dir>/orchestrator.log``.

    Raises:
        subprocess.CalledProcessError: the run failed; the reason is in its output and in ``<log_dir>/stderror.err``.
        OSError: ``input/events.bin`` cannot be read, or an output file cannot be renamed once the run is done.
    """
    if mode not in MODES:
        raise ValueError(f'unknown mode {mode!r}, expected one of {MODES}')
    executor_module = get_executor(executor)
    run_dir = os.path.abspath(plan.spec.run_dir)
    log_dir = os.path.abspath(_in_run_dir(run_dir, log_dir))
    empty_dir(log_dir)
    open(os.path.join(log_dir, STDERR_LOG), 'a').close()

    run_chunks = mode in ('all', 'analysis')
    run_outputs = mode in ('all', 'outputs')
    chunk_numbers = plan.chunk_numbers if run_chunks else []
    if n_workers is None:
        n_workers = len(chunk_numbers) if run_chunks else plan.n_chunks
    work_dir = _in_run_dir(run_dir, bash_params.get('work_dir', 'work/'))
    if run_chunks:
        remove_previous_outputs(_in_run_dir(run_dir, bash_params.get('output_dir', 'output/')))
        empty_dir(work_dir)
        os.makedirs(_in_run_dir(run_dir, bash_params.get('work_kat_dir', 'work/kat/')), exist_ok=True)

    stderr_guard = bool(bash_params.get('stderr_guard', True))
    n_chunks = plan.n_chunks
    chunks = []
    output_jobs = plan.output_jobs if run_outputs else []
    if run_chunks:
        events = read_events(os.path.join(run_dir, EVENTS_FILE))
        n_chunks = chunk_count(plan, mode, len(events), max(n_workers, 1), chunk_factor)
        chunks = plan.make_chunks(events, n_chunks)
        if n_chunks != plan.n_chunks:
            chunk_numbers = list(range(1, n_chunks + 1))
            output_jobs = jobs_for_chunks(output_jobs, n_chunks)
    manager = None
    if resource_manager and executor == 'pool':
        manager = ResourceManager(max(n_workers, 1), **(manager_options or {}))
    options = {
        'output_jobs': output_jobs,
        'chunk_numbers': chunk_numbers,
        'env': _log_env(log_dir, bash_params.get('log_level')),
        'log_dir': log_dir,
        'progress_interval': progress_interval,
        'stderr_guard': stderr_guard,
    }
    if manager is not None:
        options['resource_manager'] = manager
    run_log_path = os.path.join(log_dir, RUN_LOG)
    analysis_pk = bash_params.get('analysis_pk')
    platform = analysis_pk is not None and platform_progress_configured()
    bar_total = bash_params.get('socket_server_size') if run_chunks else None
    if platform:
        oasis_ping({'analysis_pk': analysis_pk, **platform_totals(mode, len(output_jobs))})
    t_start = time.perf_counter()
    if monitor is not None:
        monitor.start(os.getpid())
    try:
        with ProgressReporter(analysis_pk=analysis_pk if platform else None, bar_total=bar_total) as reporter:
            options['progress'] = lambda done, _total: reporter.update(done)
            if platform:
                options['milestone'] = reporter.milestone
            # No taps: nothing is written to out_dir; the plan's files go under the run directory.
            stats = executor_module.run_chunks(plan.spec, chunks, out_dir=log_dir, taps=[], n_workers=max(n_workers, 1), **options)
    except Exception as exc:
        if stderr_guard:
            append_worker_stderr(log_dir)
        raise _failure(plan, mode, None, chunk_numbers, n_workers, f'{type(exc).__name__}: {exc}', log_dir, script,
                       t_start, n_chunks, manager) from exc
    finally:
        if monitor is not None:
            monitor.stop()

    if stderr_guard:
        append_worker_stderr(log_dir)
        process_number = bash_params.get('process_number')
        if mode == 'analysis' and process_number:
            empty = empty_chunk_outputs(run_dir, process_number)
            if empty:
                raise _failure(plan, mode, stats, chunk_numbers, n_workers, f"Chunk output error: File '{empty[0]}' is empty",
                               log_dir, script, t_start, n_chunks, manager)

    if run_outputs:
        plan.apply_output_renames(run_dir)
    if run_outputs and bash_params.get('remove_working_files'):
        empty_dir(work_dir, create=False)
    text = _run_log(plan, mode, stats, chunk_numbers, n_workers, n_chunks=n_chunks, manager=manager)
    with open(run_log_path, 'w') as f:
        f.write(text)
    return text
