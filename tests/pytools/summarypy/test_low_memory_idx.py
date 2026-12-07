"""summarypy -m: every .idx entry must point at its own summary record, also when a record straddles a
flush of the PIPE_CAPACITY write buffer (mv_write_event returns mid-record and is called again)."""
import io

import numpy as np
import pytest

from oasislmf.pytools.common.data import oasis_float, oasis_int, summary_stream_index_dtype
from oasislmf.pytools.common.event_stream import MAX_LOSS_IDX, MEAN_IDX, PIPE_CAPACITY, TIV_IDX
from oasislmf.pytools.summary.manager import SPECIAL_SIDX_COUNT, mv_write_event

HEADER_DTYPE = np.dtype([('event_id', '<i4'), ('summary_id', '<i4'), ('expval', '<f4')])
PAIR_DTYPE = np.dtype([('sidx', '<i4'), ('loss', '<f4')])


def _write_events(events, n_summary, len_sample):
    """Write ``events`` through mv_write_event exactly as summary.manager.run does for one summary set.

    Returns the stream bytes and the index records."""
    loss_ptr = np.array([0, n_summary], dtype=oasis_int)
    present_end = np.array([n_summary], dtype=oasis_int)
    present_summary_id = np.arange(1, n_summary + 1, dtype=oasis_int)
    loss_summary = np.zeros((n_summary, len_sample + SPECIAL_SIDX_COUNT), dtype=oasis_float)
    rng = np.random.default_rng(0)
    loss_summary[:, 1:len_sample + 1] = rng.random((n_summary, len_sample)) + 1
    loss_summary[:, TIV_IDX] = 1000
    loss_summary[:, MEAN_IDX] = loss_summary[:, 1:len_sample + 1].mean(axis=1)
    loss_summary[:, MAX_LOSS_IDX] = 1000

    out = io.BytesIO()
    byte_mv = np.frombuffer(buffer=memoryview(bytearray(PIPE_CAPACITY)), dtype='b')
    summary_sets_cursor = np.zeros(1, dtype=np.int64)
    summary_stream_index = np.empty(n_summary, dtype=summary_stream_index_dtype)
    index = []
    n_flush = 0
    for event_id in events:
        summary_index_cursor = 0
        last_loss_summary_index = 0
        last_sidx = 0
        while True:
            cursor, last_loss_summary_index, last_sidx, summary_index_cursor = mv_write_event(
                byte_mv, event_id, len_sample, last_loss_summary_index, last_sidx, False, None,
                0, loss_ptr, present_end, present_summary_id, loss_summary,
                summary_index_cursor, summary_sets_cursor, summary_stream_index)
            out.write(byte_mv[:cursor].tobytes())
            if last_loss_summary_index == -1:
                break
            n_flush += 1
        index.append(summary_stream_index[:summary_index_cursor].copy())
    return out.getvalue(), np.concatenate(index), n_flush


def _record_starts(stream):
    """Walk the stream record by record: (event_id, summary_id, start offset) of every summary record."""
    records = []
    cursor = 0
    while cursor < len(stream):
        header = np.frombuffer(stream, dtype=HEADER_DTYPE, count=1, offset=cursor)[0]
        records.append((int(header['event_id']), int(header['summary_id']), cursor))
        cursor += HEADER_DTYPE.itemsize
        while True:
            pair = np.frombuffer(stream, dtype=PAIR_DTYPE, count=1, offset=cursor)[0]
            cursor += PAIR_DTYPE.itemsize
            if pair['sidx'] == 0:
                break
    return records


@pytest.mark.parametrize('n_summary, len_sample', [
    pytest.param(300, 100, id='records split mid-sample across many flushes'),
    pytest.param(2000, 10, id='many small records per buffer'),
    pytest.param(5, 20000, id='one record spanning several buffers'),
])
def test_idx_offsets_point_at_their_records(n_summary, len_sample):
    stream, index, n_flush = _write_events([1, 2, 3], n_summary, len_sample)
    assert n_flush > 0, 'test must make mv_write_event flush mid-event'

    records = _record_starts(stream)
    assert len(index) == len(records) == 3 * n_summary
    np.testing.assert_array_equal(index['summary_id'], [summary_id for _, summary_id, _ in records])
    np.testing.assert_array_equal(index['offset'], [start for _, _, start in records])
