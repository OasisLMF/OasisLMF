"""Helpers shared by the EltStage and PltStage tests: summary streams cut into events and blocks, and stage runs."""
from pathlib import Path

import numpy as np

from oasislmf.pytools.common.event_stream import SUMMARY_STREAM_HEADER_SIZE

OUTPUT_FORMATS = [("bin", False), ("csv", False), ("csv", True), ("parquet", False)]


def output_cases(all_types):
    """(out_types, ext, noheader) cases: every output format with all of ``all_types``, and each type alone as bin."""
    return [(tuple(all_types), ext, noheader) for ext, noheader in OUTPUT_FORMATS] + [((t,), "bin", False) for t in all_types]


def split_summary_stream(data):
    """Split a summary stream into its 12-byte header and its records.

    Args:
        data (bytes): the whole stream, header included.

    Returns:
        tuple: ``(header, records)``; records is a list of ``(event_id, bytes)``, one per summary
        record (summary header, its (sidx, loss) pairs and the closing (0, 0) pair).
    """
    header, body = data[:SUMMARY_STREAM_HEADER_SIZE], data[SUMMARY_STREAM_HEADER_SIZE:]
    ints = np.frombuffer(body, dtype="<i4")
    records = []
    i = 0
    while i < ints.shape[0]:
        start = i
        event_id = int(ints[i])
        i += 3
        while ints[i] != 0:
            i += 2
        i += 2
        records.append((event_id, body[4 * start:4 * i]))
    return header, records


def group_events(records):
    """Group the records of a summary stream by event.

    Returns:
        list: ``(event_id, bytes)`` per event, in stream order.
    """
    events = []
    for event_id, record in records:
        if events and events[-1][0] == event_id:
            events[-1] = (event_id, events[-1][1] + record)
        else:
            events.append((event_id, record))
    return events


def to_block(data, writable=True):
    """Return ``data`` as a 1-D int8 block, read-only unless ``writable``."""
    block = np.frombuffer(data, dtype=np.int8)
    return block.copy() if writable else block


def read_outputs(paths):
    """Read each output file of a {out_type: path} dict."""
    return {out_type: Path(path).read_bytes() for out_type, path in paths.items()}


def out_paths(directory, tag, out_types, ext):
    """Output path of each out_type, inside ``directory``."""
    return {out_type: Path(directory, f"{tag}_{out_type}.{ext}") for out_type in out_types}


def run_stage(stage, chunks, directory, tag, ext):
    """Feed each chunk (a list of blocks) through one stage and return the outputs of each chunk."""
    outputs = []
    for k, blocks in enumerate(chunks):
        paths = out_paths(directory, f"{tag}_P{k}", stage.active_types, ext)
        stage.start_chunk(paths)
        for block in blocks:
            stage.process_block(block)
        stage.finish_chunk()
        outputs.append(read_outputs(paths))
    return outputs
