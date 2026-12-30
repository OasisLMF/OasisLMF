import os
import struct
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import numpy as np
import pandas as pd

from oasislmf.pytools.converters.bintocsv.manager import bintocsv
from oasislmf.pytools.converters.bintoparquet.manager import bintoparquet
from oasislmf.pytools.converters.csvtobin.manager import csvtobin
from oasislmf.pytools.converters.data import TOOL_INFO
from oasislmf.pytools.converters.parquettobin.manager import parquettobin
from oasislmf.utils.exceptions import OasisException
from tests.pytools.converters.helpers import TESTS_ASSETS_DIR, case_runner


def test_aal():
    # Test bin/csv
    case_runner("bintocsv", "aal", "output")
    case_runner("csvtobin", "aal", "output")
    case_runner("bintocsv", "aalmeanonly", "output")
    case_runner("csvtobin", "aalmeanonly", "output")
    case_runner("bintocsv", "alct", "output")
    case_runner("csvtobin", "alct", "output")

    # Test bin/parquet
    case_runner("bintoparquet", "aal", "output")
    case_runner("parquettobin", "aal", "output")
    case_runner("bintoparquet", "aalmeanonly", "output")
    case_runner("parquettobin", "aalmeanonly", "output")
    case_runner("bintoparquet", "alct", "output")
    case_runner("parquettobin", "alct", "output")


def test_elt():
    # Test bin/csv
    case_runner("bintocsv", "selt", "output")
    case_runner("csvtobin", "selt", "output")
    case_runner("bintocsv", "melt", "output")
    case_runner("csvtobin", "melt", "output")
    case_runner("bintocsv", "qelt", "output")
    case_runner("csvtobin", "qelt", "output")

    # Test bin/parquet
    case_runner("bintoparquet", "selt", "output")
    case_runner("parquettobin", "selt", "output")
    case_runner("bintoparquet", "melt", "output")
    case_runner("parquettobin", "melt", "output")
    case_runner("bintoparquet", "qelt", "output")
    case_runner("parquettobin", "qelt", "output")


def test_lec():
    # Test bin/csv
    case_runner("bintocsv", "ept", "output")
    case_runner("csvtobin", "ept", "output")
    case_runner("bintocsv", "psept", "output")
    case_runner("csvtobin", "psept", "output")

    # Test bin/parquet
    case_runner("bintoparquet", "ept", "output")
    case_runner("parquettobin", "ept", "output")
    case_runner("bintoparquet", "psept", "output")
    case_runner("parquettobin", "psept", "output")


def test_plt():
    # Test bin/csv
    case_runner("bintocsv", "splt", "output")
    case_runner("csvtobin", "splt", "output")
    case_runner("bintocsv", "mplt", "output")
    case_runner("csvtobin", "mplt", "output")
    case_runner("bintocsv", "qplt", "output")
    case_runner("csvtobin", "qplt", "output")

    # Test bin/parquet
    case_runner("bintoparquet", "splt", "output")
    case_runner("parquettobin", "splt", "output")
    case_runner("bintoparquet", "mplt", "output")
    case_runner("parquettobin", "mplt", "output")
    case_runner("bintoparquet", "qplt", "output")
    case_runner("parquettobin", "qplt", "output")


def test_fm():
    case_runner("bintocsv", "fm", "misc", "raw_ils")
    case_runner("csvtobin", "fm", "misc", "raw_ils", abnormal_dtype=True, stream_type=2, max_sample_index=1)


def test_gul():
    case_runner("bintocsv", "gul", "misc", "raw_guls")
    case_runner("csvtobin", "gul", "misc", "raw_guls", abnormal_dtype=True, stream_type=2, max_sample_index=1, packed=False)


@pytest.mark.parametrize("file_type,id_col", [("fm", "output_id"), ("gul", "item_id")])
def test_loss_stream_buffer_full(file_type, id_col):
    """The output buffer filling up must not change the csv, wherever it fills: in the middle of an item (the rest
    of the item's rows used to be written under event 0 and item 0), at the end of an item or at the end of an
    event. The text is compared, not the parsed table, so that an empty line shows."""
    ids = [(event, item, sidx) for event in (1, 2) for item in (1, 2, 3) for sidx in (1, 2, 3)]
    expected = pd.DataFrame(ids, columns=["event_id", id_col, "sidx"])
    expected["loss"] = np.arange(1., len(expected) + 1)
    with TemporaryDirectory() as tmp:
        expected.to_csv(Path(tmp, "in.csv"), index=False)
        csvtobin(Path(tmp, "in.csv"), Path(tmp, "in.bin"), file_type, stream_type=2, max_sample_index=3)
        bintocsv(Path(tmp, "in.bin"), Path(tmp, "whole.csv"), file_type)
        whole = Path(tmp, "whole.csv").read_text()
        pd.testing.assert_frame_equal(pd.read_csv(Path(tmp, "whole.csv")), expected, check_dtype=False)
        for buffer_size in range(1, len(expected) + 2):
            with patch(f"oasislmf.pytools.converters.bintocsv.utils.{file_type}.DEFAULT_BUFFER_SIZE", buffer_size):
                bintocsv(Path(tmp, "in.bin"), Path(tmp, "out.csv"), file_type)
            assert Path(tmp, "out.csv").read_text() == whole, f"{file_type} csv with a buffer of {buffer_size} rows"


def test_gul_tobin_rejects_invalid_stream_type():
    # ktools only ever wrote stream_type 1 or 2; any other value overflows the int32
    # stream_info bit-shift (stream_type << 24) deep inside gul_tobin with a cryptic
    # OverflowError instead of a clear, actionable message.
    with TemporaryDirectory() as tmp:
        Path(tmp, "in.csv").write_text("event_id,item_id,sidx,loss\n1,1,1,1.0\n")
        with pytest.raises(OasisException, match="stream_type must be 1 or 2, got 300"):
            csvtobin(Path(tmp, "in.csv"), Path(tmp, "out.bin"), "gul", stream_type=300, max_sample_index=10)


def test_fm_tobin_rejects_invalid_stream_type():
    with TemporaryDirectory() as tmp:
        Path(tmp, "in.csv").write_text("event_id,output_id,sidx,loss\n1,1,1,1.0\n")
        with pytest.raises(OasisException, match="stream_type must be 1 or 2, got 300"):
            csvtobin(Path(tmp, "in.csv"), Path(tmp, "out.bin"), "fm", stream_type=300, max_sample_index=10)


def test_summarycalc():
    case_runner("csvtobin", "summarycalc", "misc", "summary", abnormal_dtype=True, summary_set_id=1, max_sample_index=100)


def test_summarycalc_does_not_fragment_groups_on_repeated_nan_exposure():
    # NaN != NaN is always True under IEEE semantics, so comparing ImpactedExposure directly
    # (rather than its old int32 bit pattern) started a new summary group on every row with a
    # repeated blank/NaN exposure -- fragmenting one group's samples into many single-sample
    # groups, corrupting any downstream statistic computed per group (e.g. MELT's
    # chance_of_loss/meanloss/sdloss).
    csv = (
        "EventId,SummaryId,SampleId,Loss,ImpactedExposure\n"
        "1,1,1,10.0,\n1,1,2,20.0,\n1,1,3,30.0,\n"
    )
    with TemporaryDirectory() as tmp:
        Path(tmp, "in.csv").write_text(csv)
        csvtobin(Path(tmp, "in.csv"), Path(tmp, "summary.bin"), "summarycalc", summary_set_id=1, max_sample_index=10)
        raw = Path(tmp, "summary.bin").read_bytes()

    # stream header (12 bytes) + one group header (12) + 3 sidx/loss pairs (24) + terminator (8)
    assert len(raw) == 56


def test_cdf():
    case_runner("bintocsv", "cdf", "cdftocsv", "getmodel", run_dir=Path(TESTS_ASSETS_DIR, "cdftocsv"))


def test_parquettobin_rejects_null_in_int_column():
    # a null in a non-float column casts through NaN into the target dtype's bit pattern
    # (e.g. INT_MIN for an int column) instead of raising
    with TemporaryDirectory() as tmp:
        table = pa.table({"event_id": pa.array([1, None, 3], type=pa.int32())})
        pq.write_table(table, Path(tmp, "in.parquet"))
        with pytest.raises(OasisException, match="null value"):
            parquettobin(Path(tmp, "in.parquet"), Path(tmp, "out.bin"), "eve")


def test_bintoparquet_removes_output_on_truncated_input():
    # parquet is self-validating per row group, so a conversion that fails partway through
    # closes into a structurally valid, readable file with silently fewer rows -- unlike a
    # truncated flat binary file, which is visibly wrong on the next read.
    with TemporaryDirectory() as tmp:
        dtype = TOOL_INFO["eve"]["dtype"]
        with open(Path(tmp, "in.bin"), "wb") as f:
            f.write(np.array([1, 2, 3], dtype=dtype).tobytes())
            f.write(b"\x01\x02")  # trailing partial record
        with pytest.raises(ValueError, match="multiple of element size"):
            bintoparquet(Path(tmp, "in.bin"), Path(tmp, "out.parquet"), "eve")

        assert not Path(tmp, "out.parquet").exists()


@pytest.mark.skipif(hasattr(os, "getuid") and os.getuid() == 0, reason="root bypasses file permissions")
def test_bintoparquet_does_not_delete_a_preexisting_file_it_never_opened():
    # If resolve_file itself fails to open file_out (e.g. a read-only pre-existing file), this
    # conversion never actually touched that file -- it must not be deleted just because a
    # failure occurred and a file happens to exist at that path.
    with TemporaryDirectory() as tmp:
        out_path = Path(tmp, "out.parquet")
        out_path.write_bytes(b"pre-existing content")
        out_path.chmod(0o444)
        try:
            with pytest.raises(PermissionError):
                bintoparquet(Path(tmp, "in.bin"), out_path, "eve")
        finally:
            out_path.chmod(0o644)

        assert out_path.read_bytes() == b"pre-existing content"


def test_bintoparquet_does_not_delete_a_fifo():
    # os.remove() on a FIFO succeeds (unlike a directory), so the opened_out guard alone isn't
    # enough -- a failed conversion to a FIFO used to delete the FIFO itself, a special file this
    # conversion doesn't own, rather than just reporting the real error.
    with TemporaryDirectory() as tmp:
        dtype = TOOL_INFO["eve"]["dtype"]
        with open(Path(tmp, "in.bin"), "wb") as f:
            f.write(np.array([1, 2, 3], dtype=dtype).tobytes())
            f.write(b"\x01\x02")  # trailing partial record

        fifo = os.path.join(tmp, "out.fifo")
        os.mkfifo(fifo)
        reader = threading.Thread(target=lambda: open(fifo, "rb").read(), daemon=True)
        reader.start()
        try:
            with pytest.raises(ValueError, match="multiple of element size"):
                bintoparquet(Path(tmp, "in.bin"), fifo, "eve")
        finally:
            reader.join(timeout=5)

        assert os.path.exists(fifo)


def test_parquettobin_gives_clear_error_on_piped_stdin():
    # the parquet footer is read by seeking to the end of the file, which a pipe cannot support;
    # this used to surface as a bare "OSError: [Errno 29] Illegal seek"
    with TemporaryDirectory() as tmp:
        dtype = TOOL_INFO["selt"]["dtype"]
        table = pa.table({name: pa.array([1], type=pa.from_numpy_dtype(dtype[name])) for name in dtype.names})
        pq.write_table(table, Path(tmp, "in.parquet"))
        parquet_bytes = Path(tmp, "in.parquet").read_bytes()
        out_path = Path(tmp, "out.bin")

        read_fd, write_fd = os.pipe()
        writer = threading.Thread(target=lambda: (os.write(write_fd, parquet_bytes), os.close(write_fd)))
        writer.start()
        try:
            with pytest.raises(OasisException, match="must be a seekable file"):
                parquettobin(f"/dev/fd/{read_fd}", out_path, "selt")
        finally:
            writer.join()
            os.close(read_fd)


def test_parquettobin_allows_null_in_float_column():
    # a null in a float column legitimately becomes NaN; must not be rejected
    with TemporaryDirectory() as tmp:
        table = pa.table({
            "event_id": pa.array([1, 1, 1], type=pa.int32()),
            "amplification_id": pa.array([1, 2, 3], type=pa.int32()),
            "factor": pa.array([1.5, None, 3.5], type=pa.float32()),
        })
        pq.write_table(table, Path(tmp, "in.parquet"))
        parquettobin(Path(tmp, "in.parquet"), Path(tmp, "out.bin"), "lossfactors")


def _packed_guls_csv(path):
    """One item of 3 buildings x 2 samples, as bintocsv writes a packed stream: each building's
    five specials in its own block below -5, then its samples in its own block above S."""
    rows = [(1, 1, sidx, 100. - sidx) for sidx in range(-15, 0)]
    rows += [(1, 1, sidx, 10. * sidx) for sidx in range(1, 7)]
    pd.DataFrame(rows, columns=['event_id', 'item_id', 'sidx', 'loss']).to_csv(path, index=False)


def test_a_packed_gul_csv_round_trips_without_loss(tmp_path):
    """Buildings 2..N live above S, so a packed stream keeps every row and S only goes in the
    header. It used to be dropped above S, silently losing building 2+ samples."""
    _packed_guls_csv(tmp_path / 'in.csv')
    csvtobin(tmp_path / 'in.csv', tmp_path / 'first.bin', 'gul', stream_type=2, max_sample_index=2)
    bintocsv(tmp_path / 'first.bin', tmp_path / 'out.csv', 'gul')
    csvtobin(tmp_path / 'out.csv', tmp_path / 'second.bin', 'gul', stream_type=2, max_sample_index=2)

    out = pd.read_csv(tmp_path / 'out.csv')
    assert sorted(out['sidx']) == [s for s in range(-15, 7) if s != 0]
    assert (tmp_path / 'first.bin').read_bytes() == (tmp_path / 'second.bin').read_bytes()


def test_the_command_line_writes_packed_by_default(tmp_path, monkeypatch):
    """The header's aggregation type follows --no_packing, and an item stream still drops what
    lies above -S."""
    from oasislmf.pytools.common.event_stream import ITEM_PACKED_STREAM, ITEM_STREAM
    from oasislmf.pytools.converters.csvtobin.cli import main

    _packed_guls_csv(tmp_path / 'in.csv')
    for flags, out, agg_type, max_sidx in (([], 'packed.bin', ITEM_PACKED_STREAM, 6),
                                           (['--no_packing'], 'item.bin', ITEM_STREAM, 2)):
        monkeypatch.setattr('sys.argv', ['csvtobin', 'gul', '-S', '2', '-i', str(tmp_path / 'in.csv'),
                                         '-o', str(tmp_path / out)] + flags)
        main()
        stream_info = struct.unpack('i', (tmp_path / out).read_bytes()[:4])[0]
        assert stream_info & 0xFFFFFF == agg_type
        bintocsv(tmp_path / out, tmp_path / 'check.csv', 'gul')
        assert pd.read_csv(tmp_path / 'check.csv')['sidx'].max() == max_sidx
