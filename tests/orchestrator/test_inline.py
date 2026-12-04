import json
import os

import numpy as np
import pytest

from oasislmf.execution.orchestrator import cli, inline
from oasislmf.execution.orchestrator.chain import Chain
from oasislmf.execution.orchestrator.chunks import ChunkWriter, make_chunks
from tests.bash_support import bash_available
from tests.orchestrator.tools.compare_streams import compare_dirs_bytes

from .fakes import (FACTORIES, TAPS, TREE_FACTORIES, FakeFm, FakeGul, check_fake_outputs, expected_streams, expected_tree_files,
                    fake_headers, make_spec, make_tree_spec, read_tree_files, ri_path)


def test_inline_run_chunks_end_to_end(tmp_path, run_dir):
    gul_instances = []

    def gul_factory(**kwargs):
        gul_instances.append(FakeGul(**kwargs))
        return gul_instances[-1]

    events = np.arange(1, 31, dtype=np.int32)
    chunks = make_chunks(events, 4) + [np.array([], dtype=np.int32)]
    out_dir = tmp_path / 'out'
    cwd = os.getcwd()
    stats = inline.run_chunks(make_spec(str(run_dir)), chunks, out_dir, TAPS, n_workers=3, factories={'gul': gul_factory, 'fm': FakeFm})

    assert os.getcwd() == cwd
    assert len(gul_instances) == 1
    gul = gul_instances[0]
    assert gul.run_dir == str(run_dir)
    assert set(gul.cwd) == {str(run_dir)}
    assert gul.closed
    assert gul.events == [int(e) for chunk in chunks for e in chunk]
    check_fake_outputs(out_dir, chunks)
    assert (out_dir / 'gul_P5.bin').read_bytes() == fake_headers()['gul']

    assert stats['executor'] == 'inline'
    assert stats['n_workers'] == 1
    assert stats['events'] == 30
    assert [c['chunk'] for c in stats['chunks']] == [1, 2, 3, 4, 5]
    assert [c['events'] for c in stats['chunks']] == [8, 8, 7, 7, 0]
    assert stats['wall_seconds'] >= stats['setup_seconds'] >= 0
    assert all(c['seconds'] >= 0 for c in stats['chunks'])
    json.dumps(stats)


def test_inline_relative_paths_and_cwd_restored_on_error(tmp_path, run_dir, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class FailingGul(FakeGul):
        def process_event(self, event_id, out):
            raise RuntimeError('boom')

    with pytest.raises(RuntimeError, match='boom'):
        inline.run_chunks(make_spec('run'), [np.array([1], dtype=np.int32)], 'out', ['gul'], factories={'gul': FailingGul, 'fm': FakeFm})
    assert os.getcwd() == str(tmp_path)

    inline.run_chunks(make_spec('run'), [np.array([1, 2], dtype=np.int32)], 'out', ['il'], factories=FACTORIES)
    assert (tmp_path / 'out' / 'il_P1.bin').read_bytes() == fake_headers()['il'] + expected_streams([1, 2])['il']


def test_inline_resets_chain_before_each_chunk(tmp_path, run_dir):
    log = []

    class LoggingGul(FakeGul):
        def process_event(self, event_id, out):
            log.append(int(event_id))
            super().process_event(event_id, out)

    class ResettingFm(FakeFm):
        def reset(self):
            log.append(('reset', self.static_path))

    chunks = [np.array([3, 1], dtype=np.int32), np.array([], dtype=np.int32), np.array([2], dtype=np.int32)]
    inline.run_chunks(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, factories={'gul': LoggingGul, 'fm': ResettingFm})
    reset = [('reset', 'input'), ('reset', ri_path(1))]
    assert log == [*reset, 3, 1, *reset, *reset, 2]
    check_fake_outputs(tmp_path / 'out', chunks)


def test_inline_chunk_order_changes_processing_order_not_file_names(tmp_path, run_dir):
    log = []

    class LoggingGul(FakeGul):
        def process_event(self, event_id, out):
            log.append(int(event_id))
            super().process_event(event_id, out)

    chunks = make_chunks(np.arange(1, 31, dtype=np.int32), 3)
    stats = inline.run_chunks(make_spec(str(run_dir)), chunks, tmp_path / 'out', TAPS, factories={'gul': LoggingGul, 'fm': FakeFm},
                              chunk_order=[3, 1, 2])
    assert log == [int(e) for k in (3, 1, 2) for e in chunks[k - 1]]
    assert [c['chunk'] for c in stats['chunks']] == [3, 1, 2]
    check_fake_outputs(tmp_path / 'out', chunks)

    for bad in ([1, 2], [1, 2, 2], [0, 1, 2]):
        with pytest.raises(ValueError, match='permutation'):
            inline.run_chunks(make_spec(str(run_dir)), chunks, tmp_path / 'bad', TAPS, factories=FACTORIES, chunk_order=bad)


def test_inline_one_chain_in_scrambled_chunk_order_matches_fresh_chains_and_bash(kernel_run, request, tmp_path, monkeypatch):
    """One chain running the chunks out of order writes the same bytes as a fresh chain per chunk, and as bash where it can run."""
    n_chunks = 5
    args = cli.build_parser().parse_args([
        '--run-dir', str(kernel_run.run_dir), '--out-dir', 'unused', '-S', str(kernel_run.samples), *kernel_run.gul_args,
        '--il-alloc-rule', str(kernel_run.il_alloc_rule), '--ri-layers', '1', '--ri-alloc-rule', str(kernel_run.ri_alloc_rule)])
    spec = cli.spec_from_args(args)
    chunks = make_chunks(kernel_run.event_ids, n_chunks)

    one_chain = tmp_path / 'one_chain'
    inline.run_chunks(spec, chunks, one_chain, TAPS, chunk_order=[4, 2, 5, 1, 3])

    fresh = tmp_path / 'fresh'
    monkeypatch.chdir(kernel_run.run_dir)
    for k, chunk in enumerate(chunks, 1):
        with Chain(spec) as chain, ChunkWriter(fresh, k, chain.headers, TAPS) as writer:
            for event_id in chunk:
                chain.run_event(event_id, writer.sinks)

    expected_dirs = [fresh]
    if bash_available():
        expected_dirs.append(request.getfixturevalue('kernel_reference')(n_chunks))
    for expected in expected_dirs:
        results = compare_dirs_bytes(expected, one_chain, taps=TAPS)
        assert len(results) == n_chunks * len(TAPS)
        assert all(r.ok for r in results), [r for r in results if not r.ok]


def test_inline_tree_writes_chunk_files_and_taps(tmp_path, run_dir):
    events = np.arange(1, 31, dtype=np.int32)
    chunks = make_chunks(events, 3) + [np.array([], dtype=np.int32)]
    out_dir = tmp_path / 'out'
    inline.run_chunks(make_tree_spec(str(run_dir), n_ri=1), chunks, out_dir, TAPS, factories=TREE_FACTORIES, chunk_order=[4, 2, 1, 3])
    check_fake_outputs(out_dir, chunks)
    for k, chunk in enumerate(chunks, 1):
        assert read_tree_files(run_dir, k) == expected_tree_files([int(e) for e in chunk], n_ri=1, k=k), k
