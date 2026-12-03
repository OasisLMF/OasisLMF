"""A file lock around Numba's on-disk cache saves, for processes that compile the same functions at the same time.

Numba saves a new compiled variant by loading the function's ``.nbi`` index, taking the first unused ``.<n>.nbc``
data file name, writing the index back and then the data file. Two processes adding different variants of the same
function at once pick the same name: one variant's data overwrites the other's, and the index then maps a signature
to code compiled for another one (e.g. ``mv_read`` returning a float32 where an int32 was asked for).

``lock_cache_saves`` makes every save of the calling process hold an exclusive lock on ``<index>.lock``, next to the
function's index, so it excludes any other process doing the same, whatever started it. Processes that need it call
it themselves (the orchestrator's pool workers, the warmup's pool workers); a pytool started as a command takes it
when ``CACHE_LOCK_ENV`` is ``1`` in its environment (``lock_cache_saves_if_requested``, called by
``pytools.utils.pytool_logging``), which ``oasislmf warmup`` sets for every process it starts.

The lock is released if its holder dies (``flock`` on POSIX, ``msvcrt.locking`` on Windows). A process that loads a
function while another saves it sees at worst a cache miss: Numba writes data files to a temporary file and
renames it.
"""
import contextlib
import os

from numba.core.caching import IndexDataCacheFile

if os.name == 'nt':
    import msvcrt
else:
    import fcntl

CACHE_LOCK_ENV = 'OASIS_NUMBA_CACHE_LOCK'

_unlocked_cache_save = IndexDataCacheFile.save


@contextlib.contextmanager
def _index_file_lock(index_path):
    """Hold an exclusive lock on ``<index_path>.lock``, across processes that share nothing but the file system."""
    with open(f'{index_path}.lock', 'a+b') as lock_file:
        if os.name == 'nt':
            lock_file.seek(0)
            # LK_LOCK gives up after 10 one-second retries; loop to block as flock does.
            while True:
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    continue
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)


def _file_locked_cache_save(self, key, data):
    """``IndexDataCacheFile.save`` holding a lock file next to the function's index."""
    with _index_file_lock(self._index_path):
        _unlocked_cache_save(self, key, data)


def lock_cache_saves():
    """Make this process's Numba cache saves take a lock file next to each function's ``.nbi`` index.

    Idempotent; also usable as a ``ProcessPoolExecutor`` initializer.
    """
    IndexDataCacheFile.save = _file_locked_cache_save


def lock_cache_saves_if_requested():
    """Call ``lock_cache_saves`` when the environment variable ``CACHE_LOCK_ENV`` is ``1``."""
    if os.environ.get(CACHE_LOCK_ENV) == '1':
        lock_cache_saves()
