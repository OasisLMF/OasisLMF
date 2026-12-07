import io
import subprocess
import sys

import numpy as np
import pytest

from oasislmf.execution.orchestrator.chain import Chain, ChainSpec, build_chain_spec

from .fakes import (FACTORIES, FAKES, TREE_FACTORIES, FakeElt, FakeFm, FakeGul, FakePlt, expected_streams, expected_tree_files, fake_losses,
                    make_spec, make_tree_spec, read_tree_files, ri_path, summary_node)


def run(chain, event_ids, taps):
    sinks = {tap: io.BytesIO() for tap in taps}
    for e in event_ids:
        chain.run_event(e, sinks)
    return {tap: sink.getvalue() for tap, sink in sinks.items()}


def test_build_chain_spec_wiring():
    spec = make_spec('/run', n_ri=2)
    assert spec.run_dir == '/run'
    assert [(s['name'], s['feeds_next'], s['static_path']) for s in spec.fm] == [
        ('il', 'gross', 'input'), ('ri', 'net', ri_path(1)), ('ri', None, ri_path(2))]
    assert build_chain_spec('/run', {}, il={'allocation_rule': 2}).fm == [{'allocation_rule': 2, 'name': 'il', 'feeds_next': None}]


def test_chain_spec_json_round_trip():
    spec = make_spec('/some/run', n_ri=2)
    spec.gul['ignore_file_type'] = ['bin']
    spec.gul['peril_filter'] = []
    restored = ChainSpec.from_json(spec.to_json())
    assert restored == spec
    assert ChainSpec.from_dict(spec.to_dict()) == spec


def test_chain_builds_stages_with_upstream_headers():
    chain = Chain(make_spec('/run', n_ri=2), factories=FACTORIES)
    assert chain.gul.run_dir == '/run'
    assert chain.gul.kwargs == {'loss_threshold': 0.0}
    il, ri1, ri2 = chain.fm_steps
    assert il.input_header == chain.gul.header
    assert ri1.input_header == il.header
    assert ri2.input_header == ri1.header
    assert [s.static_path for s in chain.fm_steps] == ['input', ri_path(1), ri_path(2)]
    assert all('name' not in s.kwargs and 'feeds_next' not in s.kwargs for s in chain.fm_steps)
    assert [(s.gross, s.net) for s in chain.fm_steps] == [(True, False), (False, True), (False, True)]
    assert chain.headers == {'gul': chain.gul.header, 'il': il.header, 'ri': ri2.header}


def test_chain_explicit_gross_net_and_run_dir_override():
    spec = make_spec('/run')
    spec.gul['run_dir'] = '/elsewhere'
    spec.fm[0]['net'] = True
    chain = Chain(spec, factories=FACTORIES)
    assert chain.gul.run_dir == '/elsewhere'
    assert (chain.fm_steps[0].gross, chain.fm_steps[0].net) == (True, True)


@pytest.mark.parametrize('taps', [('gul',), ('il',), ('ri',), ('gul', 'il'), ('gul', 'ri'), ('il', 'ri'), ('gul', 'il', 'ri')])
@pytest.mark.parametrize('n_ri', [1, 2])
def test_chain_tap_bytes(taps, n_ri):
    event_ids = [1, 2, 5, 3, 7, 107, 10, 4]
    chain = Chain(make_spec(n_ri=n_ri), factories=FACTORIES)
    got = run(chain, event_ids, taps)
    expected = expected_streams(event_ids, ri_rules=(3,) * n_ri)
    assert got == {tap: expected[tap] for tap in taps}


def test_chain_requests_only_needed_outputs():
    chain = Chain(make_spec(n_ri=2), factories=FACTORIES)
    il, ri1, ri2 = chain.fm_steps

    run(chain, [1], ['gul'])
    assert il.calls == [] and ri1.calls == [] and ri2.calls == []

    run(chain, [1], ['il'])
    assert il.calls == [(np.array([1, 10], dtype=np.int32).tobytes(), True, False)]
    assert ri1.calls == [] and ri2.calls == []

    run(chain, [2], ['ri'])
    gul_bytes = np.array([2, 20], dtype=np.int32).tobytes()
    il_bytes = (np.array([2, 20], dtype=np.int32) * 2 + 2).tobytes()
    ri1_bytes = (np.array([6, 42], dtype=np.int32) * 3 + 3).tobytes()
    assert il.calls[-1] == (gul_bytes, True, False)
    assert ri1.calls == [(il_bytes, False, True)]
    assert ri2.calls == [(ri1_bytes, False, True)]


def test_chain_net_feed_requests_net_only():
    spec = build_chain_spec('.', {}, il={'allocation_rule': 2}, ri=[{'allocation_rule': 3}])
    spec.fm[0]['feeds_next'] = 'net'
    spec.fm[0]['net'] = True
    chain = Chain(spec, factories=FACTORIES)
    run(chain, [1], ['ri'])
    assert chain.fm_steps[0].calls == [(np.array([1, 10], dtype=np.int32).tobytes(), False, True)]
    run(chain, [1], ['il', 'ri'])
    assert chain.fm_steps[0].calls[-1][1:] == (True, True)


def test_chain_skips_fm_for_empty_gul_event():
    chain = Chain(make_spec(), factories=FACTORIES)
    got = run(chain, [5, 10], ['gul', 'il', 'ri'])
    assert chain.gul.events == [5, 10]
    assert chain.fm_steps[0].calls == []
    assert chain.fm_steps[1].calls == []
    assert got == {'gul': b'', 'il': b'', 'ri': b''}


def test_chain_skips_next_step_on_empty_fm_output_without_stale_bytes():
    chain = Chain(make_spec(), factories=FACTORIES)
    got = run(chain, [1, 7], ['gul', 'il', 'ri'])
    assert len(chain.fm_steps[0].calls) == 2
    assert len(chain.fm_steps[1].calls) == 1
    assert got == expected_streams([1, 7])


def test_chain_without_il_or_ri_rejects_taps():
    chain = Chain(build_chain_spec('.', {}, il={'allocation_rule': 2}), factories=FACTORIES)
    assert set(chain.headers) == {'gul', 'il'}
    with pytest.raises(ValueError, match="'ri'"):
        chain.run_event(1, {'ri': io.BytesIO()})
    with pytest.raises(ValueError, match='unknown tap'):
        chain.run_event(1, {'xx': io.BytesIO()})
    chain = Chain(build_chain_spec('.', {}), factories=FACTORIES)
    with pytest.raises(ValueError, match="'il'"):
        chain.run_event(1, {'il': io.BytesIO()})


def test_chain_rejects_missing_feeds_next():
    spec = make_spec()
    spec.fm[0]['feeds_next'] = None
    with pytest.raises(ValueError, match='feeds_next'):
        Chain(spec, factories=FACTORIES)


def test_chain_close_and_context_manager():
    with Chain(make_spec(), factories=FACTORIES) as chain:
        pass
    assert chain.gul.closed
    assert all(s.closed for s in chain.fm_steps)


def test_chain_factories_as_import_strings():
    factories = {'gul': f'{FAKES}:FakeGul', 'fm': f'{FAKES}:FakeFm'}
    chain = Chain(make_spec(), factories=factories)
    assert isinstance(chain.gul, FakeGul)
    assert all(isinstance(s, FakeFm) for s in chain.fm_steps)


def test_chain_module_does_not_import_real_stages():
    code = ("import sys, oasislmf.execution.orchestrator.chain; "
            "assert not {'oasislmf.execution.orchestrator.stages', 'oasislmf.pytools.gulmc.stage', 'oasislmf.pytools.fm.stage'} "
            "& set(sys.modules)")
    subprocess.run([sys.executable, '-c', code], check=True)


def test_chain_reset_calls_stages_that_have_reset():
    log = []

    class ResettingGul(FakeGul):
        def reset(self):
            log.append('gul')

    class ResettingFm(FakeFm):
        def reset(self):
            log.append(self.static_path)

    chain = Chain(make_spec(n_ri=2), factories={'gul': ResettingGul, 'fm': ResettingFm})
    chain.reset()
    assert log == ['gul', 'input', ri_path(1), ri_path(2)]

    chain = Chain(make_spec(), factories={'gul': FakeGul, 'fm': ResettingFm})
    log.clear()
    chain.reset()
    assert log == ['input', ri_path(1)]

    Chain(make_spec(), factories=FACTORIES).reset()


def test_chain_tree_writes_every_summary_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    event_ids = [1, 2, 5, 3, 7, 107, 8, 10, 4, 108]
    with Chain(make_tree_spec(), factories=TREE_FACTORIES) as chain:
        chain.start_chunk(1)
        taps = run(chain, event_ids, ['gul', 'il', 'ri'])
        chain.finish_chunk()
    assert read_tree_files(tmp_path) == expected_tree_files(event_ids)
    assert taps == expected_streams(event_ids, ri_rules=(3, 3))


def test_chain_tree_builds_stages_with_headers_and_outputs(tmp_path):
    chain = Chain(make_tree_spec(str(tmp_path)), factories=TREE_FACTORIES)
    il, ri1, ri2 = chain.fm_steps
    assert [(s.gross, s.net) for s in chain.fm_steps] == [(True, False), (True, True), (False, True)]
    gul_node, il_node, ri_node, rl_node = chain.summary_nodes
    assert gul_node.stage.input_header == chain.gul.header
    assert il_node.stage.input_header == il.header and il_node.stage.summary_set_ids == [1, 2]
    assert ri_node.stage.input_header == ri2.header and rl_node.stage.input_header == ri1.header
    table, paths = il_node.tables[2][0]
    assert isinstance(table, FakeElt) and table.run_dir == str(tmp_path) and table.input_header == b'SUM\x02'
    assert paths == {'qelt': 'work/kat/il_S2_elt_quantile_P{k}', 'melt': 'work/kat/il_S2_elt_moment_P{k}'}
    assert il_node.files[2] == ['work/il_S2_summary_palt/P{k}.bin', 'work/il_S2_summary_leccalc/P{k}.bin']
    assert chain.plan([])[0] == [('gross',), ('gross', 'net'), ('net',)]
    assert [name for name, _ in chain.stages()] == [
        'gul', 'il (fm step 1)', 'ri (fm step 2)', 'ri (fm step 3)', 'summary gul', 'summary gul S1 FakePlt', 'summary gul S1 FakeElt',
        'summary il', 'summary il S1 FakeElt', 'summary il S2 FakeElt', 'summary ri', 'summary ri S1 FakePlt', 'summary rl',
        'summary rl S1 FakeElt']
    assert sorted(chain.chunk_paths(3))[:2] == ['work/gul_S1_summary_palt/P3.bin', 'work/il_S1_summary_leccalc/P3.bin']


def test_chain_tree_summary_only_runs_needed_steps(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = make_spec(n_ri=2)
    spec.summaries = [summary_node('il', 0, 'gross')]
    chain = Chain(spec, factories=TREE_FACTORIES)
    chain.start_chunk(1)
    run(chain, [1, 2], [])
    chain.finish_chunk()
    assert len(chain.fm_steps[0].calls) == 2 and chain.fm_steps[1].calls == [] and chain.fm_steps[2].calls == []
    assert read_tree_files(tmp_path)['work/il_S1_summary_palt/P1.bin'] == b'SUM\x01' + b''.join(
        (s['il'] + 1).tobytes() for s in fake_losses([1, 2]))


def test_chain_start_finish_chunk_order_reset_and_empty_chunk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = []

    class ResettingFm(FakeFm):
        def reset(self):
            log.append(('reset', self.static_path))

    chain = Chain(make_tree_spec(), factories={**TREE_FACTORIES, 'fm': ResettingFm})
    gul_table = chain.summary_nodes[0].tables[1][1][0]
    chain.start_chunk(4)
    assert log == [('reset', 'input'), ('reset', ri_path(1)), ('reset', ri_path(2))]
    assert gul_table.log == ['reset', ('start', {'qelt': 'work/kat/gul_S1_elt_quantile_P4', 'melt': 'work/kat/gul_S1_elt_moment_P4'})]
    with pytest.raises(ValueError, match='still open'):
        chain.start_chunk(5)
    chain.finish_chunk()
    assert gul_table.log[-1] == 'finish'
    with pytest.raises(ValueError, match='no chunk is open'):
        chain.finish_chunk()
    files = read_tree_files(tmp_path, 4)
    assert files == expected_tree_files([], k=4) and files['work/il_S2_summary_leccalc/P4.bin'] == b'SUM\x02'
    chain.start_chunk(5)
    chain.close()
    assert chain.chunk is None
    assert all(table.closed for node in chain.summary_nodes for n in node.set_ids for table, _ in node.tables[n])
    assert all(node.stage.closed for node in chain.summary_nodes)


def test_chain_tree_one_chain_many_chunks_any_order(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    chunks = {1: [1, 4, 7, 10], 2: [2, 5, 8, 108], 3: [3, 6, 9]}
    with Chain(make_tree_spec(), factories=TREE_FACTORIES) as chain:
        for k in (3, 1, 2):
            chain.start_chunk(k)
            run(chain, chunks[k], [])
            chain.finish_chunk()
    for k, events in chunks.items():
        assert read_tree_files(tmp_path, k) == expected_tree_files(events, k=k)


def test_chain_tree_rejects_bad_source_and_kind():
    spec = make_spec(n_ri=1)
    spec.summaries = [summary_node('ri', 5, 'net')]
    with pytest.raises(ValueError, match='not an output'):
        Chain(spec, factories=TREE_FACTORIES)
    spec.summaries = [summary_node('il', 0, 'gross')]
    spec.summaries[0]['sets'][0]['outputs'].append({'kind': 'xx'})
    with pytest.raises(ValueError, match='unknown output kind'):
        Chain(spec, factories=TREE_FACTORIES)


def test_chain_tree_spec_json_round_trip():
    spec = make_tree_spec('/run')
    assert ChainSpec.from_json(spec.to_json()) == spec
    assert ChainSpec.from_dict(spec.to_dict()) == spec


def test_chain_tree_low_memory_idx_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = make_spec(n_ri=1)
    node = summary_node('il', 0, 'gross', set_ids=(1, 2), elt=False)
    node['stage']['low_memory'] = True
    node['sets'][0]['idx_paths'] = ['work/il_S1_summary_palt/P{k}.idx', 'work/il_S1_summaryleccalc/P{k}.idx']
    spec.summaries = [node]
    with Chain(spec, factories=TREE_FACTORIES) as chain:
        assert sorted(chain.chunk_paths(2)) == ['work/il_S1_summary_palt/P2.bin', 'work/il_S1_summary_palt/P2.idx',
                                                'work/il_S1_summaryleccalc/P2.idx', 'work/il_S2_summary_palt/P2.bin']
        chain.start_chunk(2)
        run(chain, [1, 5, 2, 8, 3], [])
        chain.finish_chunk()
    idx = b''.join(np.int64(s['il'][0] * 1000 + 1).tobytes() for s in fake_losses([1, 5, 2, 8, 3]) if 'il' in s and s['il'][0] % 100 != 8)
    assert (tmp_path / 'work/il_S1_summary_palt/P2.idx').read_bytes() == idx
    assert (tmp_path / 'work/il_S1_summaryleccalc/P2.idx').read_bytes() == idx
    assert (tmp_path / 'work/il_S2_summary_palt/P2.bin').read_bytes()[:4] == b'SUM\x02'


def test_chain_start_chunk_failure_closes_what_it_opened(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fail = {'on': True}

    class FailingPlt(FakePlt):
        def start_chunk(self, paths):
            if fail['on'] and any('/ri_' in path for path in paths.values()):
                raise OSError('no space left')
            super().start_chunk(paths)

    chain = Chain(make_tree_spec(), factories={**TREE_FACTORIES, 'plt': FailingPlt})
    with pytest.raises(OSError, match='no space left'):
        chain.start_chunk(1)
    assert chain.chunk is None
    gul_elt = chain.summary_nodes[0].tables[1][1][0]
    assert gul_elt.log[-1] == 'finish' and gul_elt.files is None
    assert all(node.open_files[n] == [] and node.open_idx_files[n] == [] for node in chain.summary_nodes for n in node.set_ids)
    fail['on'] = False
    chain.start_chunk(1)
    run(chain, [1, 2, 3], [])
    chain.finish_chunk()
    chain.close()
    assert read_tree_files(tmp_path, 1) == expected_tree_files([1, 2, 3])
