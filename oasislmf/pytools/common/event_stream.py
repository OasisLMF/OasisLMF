"""Contain all common function and attribute to help read the event stream containing the losses"""

from oasislmf.utils.exceptions import OasisStreamException
import selectors
import os
import stat
import sys

import numpy as np

from oasislmf.utils.exceptions import OasisException
import numba as nb
from numba.core import cgutils, config as nb_config, types
from numba.core.errors import TypingError
from numba.extending import intrinsic, overload

from .data import def_to_type_and_size, sidx as sidx_definition

# streams
PIPE_CAPACITY = 65536  # bytes
FIFO_EOF_NUDGE_INTERVAL = 1.0  # seconds a macOS FIFO read may idle before EOF is re-armed
STREAM_HEADER_SIZE = 8  # bytes: stream type and sample count
summaryset_id_dtype, summaryset_id_dtype_size = def_to_type_and_size('summaryset_id')
SUMMARY_STREAM_HEADER_SIZE = STREAM_HEADER_SIZE + summaryset_id_dtype_size  # bytes: stream header and summary set id

# stream source type
CDF_STREAM_ID = 0
GUL_STREAM_ID = 1  # deprecated use LOSS_STREAM_ID
FM_STREAM_ID = 2  # deprecated use LOSS_STREAM_ID
LOSS_STREAM_ID = 2
SUMMARY_STREAM_ID = 3

# stream aggregation type (represent the time of aggregation used
ITEM_STREAM = 1
COVERAGE_STREAM = 2
# A loss stream whose items multiplex several buildings into the sample dimension -- see
# encode_sidx. The record layout is identical to ITEM_STREAM; what differs is the RANGE of sidx:
# a positive one runs to buildings * sample_size rather than sample_size, and the negative
# specials repeat in blocks of NUM_SPECIAL_SIDX per building. ITEM_STREAM is the one-building
# case of it, so a reader written for packed streams reads both and fmpy and summarypy need no
# second path. An outside reader does: one that trusts sample_size from the header would index
# past its sample array on the second building and fail to recognise its specials, silently,
# which is why the distinction is declared here rather than left to be inferred.
#
# Set only when the stream can actually carry a packed sidx -- items that are summed at source
# emit a single ordinary block however many buildings they cover, and those streams stay
# byte-for-byte legacy, header included.
ITEM_PACKED_STREAM = 3
# the aggregation types a loss stream may declare
LOSS_STREAM_AGG_TYPES = (ITEM_STREAM, ITEM_PACKED_STREAM)


# special sample id
NUM_SPECIAL_SIDX = 5
MEAN_IDX = -1
STD_DEV_IDX = -2
TIV_IDX = -3
CHANCE_OF_LOSS_IDX = NUMBER_OF_AFFECTED_RISK_IDX = -4
MAX_LOSS_IDX = -5


# Load type info
event_id_type, event_id_size = def_to_type_and_size("event_id")
item_id_type, item_id_size = def_to_type_and_size("item_id")
summary_id_dtype, summary_id_size = def_to_type_and_size("summary_id")
sidx_type, sidx_size = def_to_type_and_size("sidx")
loss_type, loss_size = def_to_type_and_size("loss")


@nb.njit(cache=True, inline='always')
def encode_sidx(building, local_sidx, sample_size):
    """Pack a (building, local sidx) pair into a single stream sidx.

    Buildings of one location are multiplexed into the sample dimension of a single
    stream item. Positive (random) samples occupy contiguous blocks of ``sample_size``;
    the negative special indices (``MEAN_IDX`` .. ``MAX_LOSS_IDX``) occupy contiguous
    blocks of ``NUM_SPECIAL_SIDX``. Building 1 maps to the identity encoding so that
    single-building streams are byte-for-byte unchanged.

    Args:
        building (int): 1-based building index within the item.
        local_sidx (int): per-building sample index. Positive in ``[1, sample_size]``
            for random samples, or a negative special index in
            ``[-NUM_SPECIAL_SIDX, -1]``. ``0`` (the item delimiter) is not encoded.
        sample_size (int): logical number of random samples per building (``S``).

    Returns:
        int: the packed stream sidx.
    """
    if local_sidx > 0:
        return (building - 1) * sample_size + local_sidx
    else:
        # local_sidx in [-NUM_SPECIAL_SIDX, -1]; shift by whole special blocks per building
        return local_sidx - (building - 1) * NUM_SPECIAL_SIDX


def max_emitted_blocks(packed_buildings):
    """How many building blocks the largest single item will actually write to the stream.

    Only a kept-separate item (a negative count) emits one block per building. A positive count is
    summed at source and written as one ordinary item however many buildings it carries, so sizing
    the output buffer on the raw magnitude inflates it by the building count for items that emit a
    single block. A portfolio holding one aggregated location -- hundreds of thousands of buildings
    against a median of one -- then reserves gigabytes to write kilobytes, and at large sample
    sizes the product overflows the int32 the estimate is kept in.

    Args:
        packed_buildings (numpy.array): the signed per-item building counts.

    Returns:
        int: the most blocks one item can emit, and 1 when nothing is kept separate.
    """
    if packed_buildings.shape[0] == 0:
        return 1
    smallest = int(packed_buildings.min())        # the most negative == the largest magnitude
    return -smallest if smallest < 0 else 1


# The stream's sidx width is fixed by the record layout in data.py and is NOT oasis_int:
# mv_write_sidx_loss writes through def_to_type_and_size("sidx"), which reads this same
# definition, so a run with OASIS_INT=i8 still writes a 4-byte sidx. The packing ceiling has to
# come from here or it measures a type nothing writes.
SIDX_DTYPE = np.dtype(sidx_definition[1])
SIDX_MAX = int(np.iinfo(SIDX_DTYPE).max)


def max_packed_buildings(sample_size):
    """The most buildings one item may keep separate before the sidx runs out of int32.

    A sidx is ``(b - 1) * S + s``, so the highest one an item writes is ``N * S``, and it goes
    on the wire in the width the ``sidx`` record definition fixes. That is a property of the
    stream format, not of any buffer: the bytes those records occupy are ordinary memory and do
    not enter into it.

    Only an item that keeps its buildings separate encodes a packed sidx at all -- a summed item
    writes one block at sidx 1..S however many buildings it carries.

    Args:
        sample_size (int): the run's sample size (``S``).

    Returns:
        int: the largest kept-separate building count that fits, never below 1.
    """
    return max(1, SIDX_MAX // max(1, int(sample_size)))


def check_packed_item_fits(max_separate_buildings, sample_size):
    """Fail if an item keeps more buildings separate than the sidx can index.

    ``encode_sidx`` computes in int64 but a sidx goes on the wire in the width the record
    definition fixes. Inside njit that store wraps silently rather than raising, and the wrapped
    value is frequently NEGATIVE -- which every reader classifies as a packed special rather than
    a sample. So an overflow here is not a loud failure but corrupt output, and it is checked
    once, where the numbers first meet.

    The ceiling is deliberately NOT taken from ``oasis_int``. That is configurable through the
    OASIS_INT environment variable, while the sidx on the wire is not: a run with OASIS_INT=i8
    still writes a 4-byte sidx, so keying the check to it would raise the ceiling on a width
    nothing writes and let every sidx above 2**31 wrap silently.

    Args:
        max_separate_buildings (int): the largest building count among the items that keep their
            buildings separate. A summed item never encodes a packed sidx, so it does not belong
            in this number -- see :func:`max_emitted_blocks`.
        sample_size (int): the run's sample size (``S``).

    Raises:
        OasisException: if the largest encodable sidx would not fit.
    """
    if max_separate_buildings <= 1:
        return
    allowed = max_packed_buildings(sample_size)
    if max_separate_buildings > allowed:
        highest = int(max_separate_buildings) * int(max(1, sample_size))
        raise OasisException(
            f"building packing would overflow the stream's sample index: an item keeps "
            f"{max_separate_buildings:,} buildings separate at {sample_size} samples, needing "
            f"sidx up to {highest:,}, but a sidx on the wire is {SIDX_DTYPE.name} with a "
            f"maximum of {SIDX_MAX:,} -- at most {allowed:,} buildings "
            f"at that sample size. Only locations with IsAggregate=1 keep their buildings "
            f"separate; reduce the sample size, set IsAggregate=0 so the buildings are summed at "
            f"source, or run with disaggregation='items' for this portfolio."
        )


def check_packing_supported(random_generator, packed_buildings):
    """Building packing is accepted on random_generator 2 alone.

    A packed item needs an independent draw per building. Philox (generator 2) is counter-based,
    so the building is a counter coordinate and a block is produced where it is consumed. The two
    Mersenne Twister generators can only reach a building by walking their seed's stream, which
    means materialising all ``N * S`` draws before the event runs -- 18.7 GB on a 5.7M-building
    portfolio against none for Philox. Rather than keep a second sampling path alive for two
    generators that cannot do it cheaply, packing is refused for them outright. Neither generator
    is affected when nothing is packed.

    Args:
        random_generator (int): random generator function id.
        packed_buildings (numpy.array[int]): per item, the SIGNED building count; only the
            magnitude matters here.

    Raises:
        OasisException: if any item packs more than one building on a generator other than 2.
    """
    if random_generator == 2 or packed_buildings.shape[0] == 0:
        return
    max_buildings = int(np.abs(packed_buildings).max())
    if max_buildings > 1:
        raise OasisException(
            f"building packing requires --random-generator=2 (Latin Hypercube on Philox), but "
            f"this run uses --random-generator={random_generator} and packs up to "
            f"{max_buildings:,} buildings into an item. Re-run with --random-generator=2, or "
            f"generate the inputs with disaggregation='items' so each building is its own item."
        )


@nb.njit(cache=True, inline='always')
def decode_building(sidx, sample_size):
    """Recover the 1-based building index from a packed stream sidx.

    No production path decodes the building. fmpy, summarypy and pla carry the packed sidx
    through unchanged so the site levels can apply their terms per building, and the buildings
    are collapsed at ``site_collapse_level`` rather than resolved on the way in. This is the
    inverse half of :func:`encode_sidx`, kept so the encoding can be shown to round-trip.

    Args:
        sidx (int): packed stream sidx (positive sample, negative special, or ``0``).
        sample_size (int): logical number of random samples per building (``S``).

    Returns:
        int: 1-based building index, or ``0`` for the delimiter (``sidx == 0``).
    """
    if sidx > 0:
        return (sidx - 1) // sample_size + 1
    elif sidx < 0:
        return (-sidx - 1) // NUM_SPECIAL_SIDX + 1
    else:
        return 0


@nb.njit(cache=True, inline='always')
def decode_local_sidx(sidx, sample_size):
    """Recover the per-building local sidx from a packed stream sidx.

    Inverse of the building dimension applied by :func:`encode_sidx`: positive results
    lie in ``[1, sample_size]`` (random samples) and negative results in
    ``[-NUM_SPECIAL_SIDX, -1]`` (special indices, e.g. ``MEAN_IDX``).

    Args:
        sidx (int): packed stream sidx (positive sample, negative special, or ``0``).
        sample_size (int): logical number of random samples per building (``S``).

    Returns:
        int: per-building local sidx, or ``0`` for the delimiter (``sidx == 0``).
    """
    if sidx > 0:
        return (sidx - 1) % sample_size + 1
    elif sidx < 0:
        return -(((-sidx - 1) % NUM_SPECIAL_SIDX) + 1)
    else:
        return 0


def _is_regular_file(stream):
    """True if stream is backed by a regular file.

    On Linux, epoll rejects regular files with EPERM, so read_streams falls
    back to select() by accident. On macOS, kqueue accepts regular files (so
    the PermissionError fallback never fires and reads block forever), so
    read_streams needs to know explicitly.
    """
    try:
        return stat.S_ISREG(os.fstat(stream.fileno()).st_mode)
    except (OSError, ValueError, AttributeError):
        return False


def _nudge_fifo_eof(stream):
    """Re-deliver a lost EOF on a macOS FIFO.

    Under load, XNU can lose the EOF of a FIFO whose writer opens, writes
    everything and closes before the blocked reader's open() has returned: the
    reader then sees neither data nor EOF, and select() and read() block
    forever. Opening and closing a write end re-runs the kernel's
    last-writer-closed path. If a real writer is still attached the writer
    count never reaches zero and nothing changes, so this can only deliver an
    EOF that Linux would already have delivered.
    """
    import fcntl  # POSIX-only; this path runs on darwin only

    try:
        fd = stream.fileno()
        if not stat.S_ISFIFO(os.fstat(fd).st_mode):
            return
        path = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).rstrip(b'\0')
        os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
    except (OSError, ValueError, AttributeError):
        pass


def _select(selector):
    """selector.select() that survives lost FIFO EOFs on macOS."""
    if sys.platform != 'darwin':
        return selector.select()
    while True:
        ready = selector.select(timeout=FIFO_EOF_NUDGE_INTERVAL)
        if ready:
            return ready
        streams = [key.fileobj for key in (selector.get_map() or {}).values()]
        if not streams:
            return ready
        for stream in streams:
            _nudge_fifo_eof(stream)


def stream_info_to_bytes(stream_source_type, stream_agg_type):
    """From Stream source type and aggregation type produce the stream header

    Args:
        stream_source_type (np.int32): id of the tool that produced the stream
        stream_agg_type (np.int32): id of the aggregation level of the stream

    Returns:
        return bytes
    """
    return np.array([stream_agg_type], '<i4').tobytes()[:3] + np.int8(stream_source_type).tobytes()


def stream_header(stream_source_type, stream_agg_type, len_sample):
    """The ``STREAM_HEADER_SIZE``-byte header of a stream: stream type and aggregation type, then the sample count.

    Args:
        stream_source_type (int): id of the tool that produced the stream.
        stream_agg_type (int): id of the aggregation level of the stream.
        len_sample (int): sample count (max sidx).

    Returns:
        bytes: the stream header.
    """
    return stream_info_to_bytes(stream_source_type, stream_agg_type) + np.array([len_sample], '<i4').tobytes()


def summary_set_stream_header(stream_header, summary_set_id):
    """The header summarypy writes before the stream of one summary set: the stream header, then the set id.

    Args:
        stream_header (bytes): the ``STREAM_HEADER_SIZE``-byte stream header (stream type and sample count).
        summary_set_id (int): the summary set id.

    Returns:
        bytes: the ``SUMMARY_STREAM_HEADER_SIZE``-byte summary stream header.
    """
    return bytes(stream_header) + summaryset_id_dtype.type(summary_set_id).tobytes()


def bytes_to_stream_types(stream_header):
    """Read the stream header and return the information on stream type

    Args:
        stream_header: bytes

    Returns:
        (stream source type (np.int32), stream aggregation type (np.int32))
    """
    return np.frombuffer(stream_header[3:], 'i1')[0], np.frombuffer(stream_header[:3] + b'\x00', '<i4')[0]


def parse_loss_stream_header(input_header, stream_type_error):
    """Validate the header of a loss stream (gul, il or ri, plain or with packed buildings) and return its sample count.

    Used by the fmpy and summarypy stages, which accept the same streams but word the stream type error
    differently. An aggregation type that is not defined is refused rather than read as if it were items, which
    would give a wrong loss and not a failure.

    Args:
        input_header (bytes): the 8-byte header of the stream.
        stream_type_error (str): message of the exception raised for a stream type that is not a loss stream,
            formatted with ``stream_type`` and ``agg_type``.

    Returns:
        np.int32: the sample count (max sidx) of the stream.

    Raises:
        ValueError: the header is not ``STREAM_HEADER_SIZE`` bytes long.
        Exception: the stream type or the aggregation type is not one of a loss stream.
    """
    input_header = bytes(input_header)
    if len(input_header) != STREAM_HEADER_SIZE:
        raise ValueError(f'stream header must be {STREAM_HEADER_SIZE} bytes, got {len(input_header)}')
    stream_source_type, stream_agg_type = bytes_to_stream_types(input_header[:4])
    len_sample = np.frombuffer(input_header[4:], dtype=np.int32)[0]
    if stream_source_type not in (GUL_STREAM_ID, FM_STREAM_ID, LOSS_STREAM_ID):
        raise Exception(stream_type_error.format(stream_type=stream_source_type, agg_type=stream_agg_type))
    if stream_agg_type not in LOSS_STREAM_AGG_TYPES:
        raise Exception(f"unsupported stream aggregation type {stream_agg_type}, expected one of "
                        f"{LOSS_STREAM_AGG_TYPES} (item, or item with packed buildings)")
    return len_sample


def read_stream_info(stream_obj):
    """From open stream object return the information that characterize the stream (stream_source_type, stream_agg_type, len_sample)

    Args:
        stream_obj: open stream

    Returns:
        (stream_source_type, stream_agg_type, len_sample) as np.int32 triplet
    """
    stream_source_type, stream_agg_type = bytes_to_stream_types(stream_obj.read(4))
    len_sample = np.frombuffer(stream_obj.read(4), dtype=np.int32)[0]
    return stream_source_type, stream_agg_type, len_sample


def get_streams_in(files_in, stack):
    if files_in is None:
        streams_in = [sys.stdin.buffer]
    elif isinstance(files_in, list):
        streams_in = [stack.enter_context(open(file_in, 'rb')) for file_in in files_in]
    else:
        streams_in = [stack.enter_context(open(files_in, 'rb'))]
    return streams_in


def get_and_check_header_in(streams_in):
    streams_info = [read_stream_info(stream_in) for stream_in in streams_in]
    if len(set(streams_info)) > 1:
        raise IOError(f"multiple stream type detected in streams {dict(enumerate(streams_info))}")
    return streams_info[0]


def init_streams_in(files_in, stack):
    """If files_in use stdin as stream in
    otherwise open each path in files_in, read the header, check that they are the same, and return the streams and their info

    Args:
        files_in: none or a list of path
        stack: contextlib stack to add the open stream to

    Returns:
        list of open streams and their info
    """
    streams_in = get_streams_in(files_in, stack)
    return streams_in, get_and_check_header_in(streams_in)


# mv_read / mv_write run once per value in every stream reader and writer. Jitted callers compile
# the @overload versions below, which load/store the value directly at byte offset `cursor` through
# an @intrinsic. That avoids the array views of `byte_mv[cursor:cursor + itemsize].view(_dtype)[0]`,
# whose NRT refcounting and size check are costly in a hot loop. Overrun is checked only under
# NUMBA_BOUNDSCHECK, like numba's own array indexing.


def _scalar_type(dtype):  # pragma: no cover
    """Numba scalar type named by a dtype argument (an `np.dtype(...)` or a class like `np.int32`)."""
    if isinstance(dtype, types.DType):
        scalar_type = dtype.dtype
    elif isinstance(dtype, types.NumberClass):
        scalar_type = dtype.instance_type
    else:
        raise TypingError(f"mv_read/mv_write: _dtype must be a numpy dtype or scalar class, got {dtype}")
    if not _is_scalar(scalar_type):
        raise TypingError(f"mv_read/mv_write: _dtype must be a scalar type, got {scalar_type}")
    return scalar_type


def _check_byte_buffer(byte_mv, write):  # pragma: no cover
    if not (isinstance(byte_mv, types.Array) and byte_mv.ndim == 1 and byte_mv.layout == 'C'
            and getattr(byte_mv.dtype, 'bitwidth', None) == 8 and not isinstance(byte_mv.dtype, types.Boolean)):
        raise TypingError(f"mv_read/mv_write: byte_mv must be a C-contiguous 1d byte array, got {byte_mv}")
    if write and not byte_mv.mutable:
        raise TypingError("mv_write: byte_mv is read-only")


def _is_scalar(value):  # pragma: no cover
    return isinstance(value, (types.Number, types.Boolean))


def _check_in_buffer(byte_mv, cursor, itemsize):  # pragma: no cover
    pass  # pure-Python path: the view-based code raises on overrun by itself


@overload(_check_in_buffer)
def _check_in_buffer_jit(byte_mv, cursor, itemsize):  # pragma: no cover
    if not nb_config.BOUNDSCHECK:
        return lambda byte_mv, cursor, itemsize: None

    def impl(byte_mv, cursor, itemsize):
        if cursor < 0 or cursor + itemsize > byte_mv.shape[0]:
            raise IndexError("event stream cursor out of the byte buffer")
    return impl


def _pointer_at(context, builder, sig, args, scalar_type):  # pragma: no cover
    """LLVM pointer to `scalar_type` at byte offset `cursor` (args[1]) of the byte array args[0]."""
    ary = context.make_array(sig.args[0])(context, builder, args[0])
    offset = context.cast(builder, args[1], sig.args[1], types.intp)
    addr = cgutils.pointer_add(builder, ary.data, offset)
    return builder.bitcast(addr, context.get_value_type(scalar_type).as_pointer())


# Only called from the mv_read / mv_write overloads, which have already validated the argument types.
@intrinsic
def _unaligned_load(typingctx, byte_mv, cursor, dtype):  # pragma: no cover
    scalar_type = _scalar_type(dtype)

    def codegen(context, builder, sig, args):
        return builder.load(_pointer_at(context, builder, sig, args, scalar_type), align=1)
    return scalar_type(byte_mv, cursor, dtype), codegen


@intrinsic
def _unaligned_store(typingctx, byte_mv, cursor, dtype, value):  # pragma: no cover
    scalar_type = _scalar_type(dtype)

    def codegen(context, builder, sig, args):
        # same implicit conversion as `view[0] = value`, e.g. a float64 loss into an f4 field
        val = context.cast(builder, args[3], sig.args[3], scalar_type)
        builder.store(val, _pointer_at(context, builder, sig, args, scalar_type), align=1)
        return context.get_dummy_value()
    return types.none(byte_mv, cursor, dtype, value), codegen


def mv_read(byte_mv, cursor, _dtype, itemsize):
    """Read a certain dtype from numpy byte view starting at cursor, return the value and the index of the end of the object

    Args:
        byte_mv: numpy byte view
        cursor: index of where the object start
        _dtype: data type of the object
        itemsize: size of the data type

    Returns:
        (object value, end of object index)
    """
    return byte_mv[cursor:cursor + itemsize].view(_dtype)[0], cursor + itemsize


@overload(mv_read)
def _mv_read_jit(byte_mv, cursor, _dtype, itemsize):  # pragma: no cover
    _scalar_type(_dtype)
    _check_byte_buffer(byte_mv, write=False)

    def impl(byte_mv, cursor, _dtype, itemsize):
        _check_in_buffer(byte_mv, cursor, itemsize)
        return _unaligned_load(byte_mv, cursor, _dtype), cursor + itemsize
    return impl


@nb.njit(cache=True)
def reservation_overflows(idx, reservation, capacity, name):
    """Check whether reserving `reservation` more rows in a fixed-size output buffer
    (used before reading a summary's raw data, so its worst-case output is guaranteed
    to fit - see elt/manager.py and plt/manager.py's read_buffer) would overflow it.

    Args:
        idx: current write position in the output buffer
        reservation: worst-case number of rows this summary could add
        capacity: output buffer's total size
        name: output type name, used only in the raised error message (e.g. "SELT")

    Returns:
        bool: True if the buffer needs to be flushed before this summary can be read.
            False if there's room.

    Raises:
        ValueError: if idx == 0 (buffer already empty) and it still doesn't fit -
            flushing an empty buffer can never make more room, so returning True here
            would have the caller loop forever instead of making progress.
    """
    if idx + reservation > capacity:
        if idx == 0:
            raise ValueError(
                name, "reservation of", reservation, "rows for a single summary exceeds the output buffer capacity of",
                capacity, "; increase OASIS_DEFAULT_BUFFER_SIZE."
            )
        return True
    return False


def mv_write(byte_mv, cursor, _dtype, itemsize, value) -> int:
    """Load an object into the numpy byte view at index cursor, return the index of the end of the object

    Args:
        byte_mv: numpy byte view
        cursor: index of where the object start
        _dtype: data type of the object
        itemsize: size of the data type
        value: value to write

    Returns:
        end of object index
    """
    byte_mv[cursor:cursor + itemsize].view(_dtype)[0] = value
    return cursor + itemsize


@overload(mv_write)
def _mv_write_jit(byte_mv, cursor, _dtype, itemsize, value):  # pragma: no cover
    _scalar_type(_dtype)
    _check_byte_buffer(byte_mv, write=True)
    # a 0-d array such as np.array(2.5) is accepted too: the cast in _unaligned_store takes its element
    if not (_is_scalar(value) or (isinstance(value, types.Array) and value.ndim == 0 and _is_scalar(value.dtype))):
        raise TypingError(f"mv_write: value must be a scalar or a 0-d array, got {value}")

    def impl(byte_mv, cursor, _dtype, itemsize, value):
        _check_in_buffer(byte_mv, cursor, itemsize)
        _unaligned_store(byte_mv, cursor, _dtype, value)
        return cursor + itemsize
    return impl


@nb.jit(nopython=True)
def mv_write_summary_header(byte_mv, cursor, event_id, summary_id, exposure_value) -> int:
    """Wrapper for cached write a summary header to the numpy byte view at index cursor, return the index of the end of the object

    Args:
        byte_mv: numpy byte view
        cursor: index of where the object start
        event_id: event id
        summary_id: summary id
        exposure_value: exposure value

    Returns:
        end of object index
    """
    # print(event_id, summary_id, exposure_value)
    return mv_write_summary_header_cached(byte_mv, cursor, event_id, summary_id, exposure_value,
                                          event_id_type, event_id_size, summary_id_dtype, summary_id_size,
                                          loss_type, loss_size)


@nb.jit(nopython=True, cache=True)
def mv_write_summary_header_cached(byte_mv, cursor, event_id, summary_id, exposure_value,
                                   event_id_type, event_id_size,
                                   summary_id_dtype, summary_id_size,
                                   exposure_value_dtype, exposure_value_size) -> int:
    """Cached write a summary header to the numpy byte view at index cursor, return the index of the end of the object
    Args:
        byte_mv: numpy byte view
        cursor: index of where the object start
        event_id: event id
        summary_id: summary id
        exposure_value: exposure value
        event_id_type: type info for event id
        event_id_size: size of event id in bytes
        summary_id_dtype: type info for summary id
        summary_id_size: size of summary id
        exposure_value_dtype: type info for exposure value
        exposure_value_size: size of exposure value

    Returns:
        end of object index
    """
    cursor = mv_write(byte_mv, cursor, event_id_type, event_id_size, event_id)
    cursor = mv_write(byte_mv, cursor, summary_id_dtype, summary_id_size, summary_id)
    cursor = mv_write(byte_mv, cursor, exposure_value_dtype, exposure_value_size, exposure_value)
    return cursor


@nb.jit(nopython=True)
def mv_write_item_header(byte_mv, cursor, event_id, item_id) -> int:
    """Wrapper function for cached mv_write_item_header. writes an item header to the numpy byte view,
    return index of the end of the object

    Args:
        byte_mv: numpy byte view
        cursor: index of where the object start
        event_id: event id
        item_id: item id

    Returns:
        end of object index
    """
    # print(event_id, item_id)
    cursor = mv_write(byte_mv, cursor, event_id_type, event_id_size, event_id)
    cursor = mv_write(byte_mv, cursor, item_id_type, item_id_size, item_id)
    return cursor


@nb.jit(nopython=True)
def mv_write_sidx_loss(byte_mv, cursor, sidx, loss) -> int:
    """Write sidx and loss to the numpy byte view at index cursor, return the index of the end of the object

    Args:
        byte_mv: numpy byte view
        cursor: index of where the object start
        sidx: sample id
        loss: loss

    Returns:
        end of object index
    """
    return mv_write_sidx_loss_cached(byte_mv, cursor, sidx, loss,
                                     sidx_type=sidx_type, sidx_size=sidx_size,
                                     loss_type=loss_type, loss_size=loss_size)


# inlined to avoid refcounting byte_mv on a call per sidx/loss pair
@nb.jit(nopython=True, cache=True, inline='always')
def mv_write_sidx_loss_cached(byte_mv, cursor, sidx, loss, sidx_type,
                              loss_type, sidx_size, loss_size) -> int:
    """Cached write sidx and loss to the numpy byte view at index cursor, return the index of the end of the object
    Args:
        byte_mv: numpy byte view
        cursor: index of where the object start
        sidx: sample id
        loss: loss
        sidx_type: sample id type info
        loss_type: loss type info
        sidx_size: sample id size in bytes
        loss_size: loss size in bytes

    Returns:
        end of object index
    """
    # print('    ', sidx, loss)
    cursor = mv_write(byte_mv, cursor, sidx_type, sidx_size, sidx)
    cursor = mv_write(byte_mv, cursor, loss_type, loss_size, loss)
    return cursor


class EventReader:
    """Abstract class to read event stream

    This class provides a generic interface to read multiple event streams using:

    - **selector**: handle back pressure — the program is paused and doesn't use resources if
      nothing is in the stream buffer
    - **memoryview**: read a chunk (PIPE_CAPACITY) of data at a time then work on it using a
      numpy byte view of this buffer

    These methods need to be implemented:

    - ``__init__(self, ...)``: the constructor with all data structures needed to read and store
      the event stream
    - ``read_buffer(self, byte_mv, cursor, valid_buff, event_id, item_id)``: point to a local
      numba.jit function named read_buffer (a template is provided below); it should implement
      the specific logic of where and how to store the event information

    These methods may be overwritten:

    - ``item_exit(self)``: specific logic to do when an item is finished (only executed once the
      stream is finished but no 0,0 closure was present)
    - ``event_read_log(self)``: what kpi to log when a full event is read

    Usage snippet::

        with ExitStack() as stack:
            streams_in, (stream_type, stream_agg_type, len_sample) = init_streams_in(files_in, stack)
            reader = CustomReader(<read relevant attributes>)
            for event_id in reader.read_streams(streams_in):
                <event logic>
    """

    @staticmethod
    def register_streams_in(selector_class, streams_in):
        """Data from input process is generally sent by event block, meaning once a stream receive data, the complete event is
        going to be sent in a short amount of time.
        Therefore, we can focus on each stream one by one using their specific selector 'stream_selector'.
        """
        main_selector = selector_class()
        stream_data = []
        for file_idx, stream_in in enumerate(streams_in):
            mv = memoryview(bytearray(PIPE_CAPACITY))
            byte_mv = np.frombuffer(buffer=mv, dtype='b')

            stream_selector = selector_class()
            stream_selector.register(stream_in, selectors.EVENT_READ)
            data = {'mv': mv,
                    'byte_mv': byte_mv,
                    'cursor': 0,
                    'valid_buff': 0,
                    'stream_selector': stream_selector,
                    'file_idx': file_idx,
                    }
            stream_data.append(data)
            main_selector.register(stream_in, selectors.EVENT_READ, data)
        return main_selector, stream_data

    def read_streams(self, streams_in):
        """Read multiple stream input, yield each event id and load relevant value according to the specific read_buffer implemented in subclass

        Args:
            streams_in: streams to read

        Yields:
            int: each event id read from the streams
        """
        if sys.platform == 'darwin' or any(_is_regular_file(stream_in) for stream_in in streams_in):
            # kqueue (macOS DefaultSelector) accepts regular files instead of
            # raising PermissionError like epoll and never reports them ready,
            # and it also misses EOF on a FIFO once the writer closes, so the
            # reader blocks forever. select() handles both correctly.
            main_selector, stream_data = self.register_streams_in(selectors.SelectSelector, streams_in)
            self.logger.debug("Streams read with SelectSelector")
        else:
            try:
                main_selector, stream_data = self.register_streams_in(selectors.DefaultSelector, streams_in)
                self.logger.debug("Streams read with DefaultSelector")
            except PermissionError:  # Fall back option if stream_in contain regular files
                main_selector, stream_data = self.register_streams_in(selectors.SelectSelector, streams_in)
                self.logger.debug("Streams read with SelectSelector")
        try:
            while main_selector.get_map():
                for sKey, _ in _select(main_selector):
                    event = self.read_event(sKey.fileobj, main_selector, **sKey.data)

                    if event:
                        event_id, cursor, valid_buff = event
                        sKey.data['cursor'] = cursor
                        sKey.data['valid_buff'] = valid_buff
                        self.event_read_log(event_id)
                        self.finalize_event()
                        yield event_id

            # Stream is read, we need to check if there is remaining event to be parsed
            for data in stream_data:
                if data['cursor'] < data['valid_buff']:
                    byte_mv = data['byte_mv']
                    cursor = data['cursor']
                    valid_buff = data['valid_buff']
                    file_idx = data['file_idx']
                    yield_event = True
                    while yield_event:
                        cursor, event_id, item_id, yield_event = self.read_buffer(byte_mv, cursor, valid_buff, 0, 0, file_idx=file_idx)

                        if event_id:
                            self.item_exit()
                            self.event_read_log(event_id)
                            self.finalize_event()
                            yield event_id

        finally:
            main_selector.close()

    def read_block(self, byte_mv, n=None):
        """Read an in-memory block of whole events, yield each event id and load its values as read_streams does.

        The block is parsed by the subclass's ``read_buffer`` exactly as ``read_streams`` parses what is
        left in its buffer once a stream is exhausted: an event ends when a new event id is read or the
        data ends, and ``item_exit``, ``event_read_log`` and ``finalize_event`` are called before each
        event id is yielded.

        Args:
            byte_mv (np.ndarray): 1-D int8 array holding one or more whole events of the stream, without
                the stream header. It is only read, so it may be read-only.
            n (int, optional): number of valid bytes at the start of ``byte_mv``. Defaults to its length.

        Yields:
            int: each event id read from the block, in order

        Raises:
            OasisStreamException: ``read_buffer`` or ``item_exit`` failed, as ``read_event`` raises it, so that a
                stage reports a malformed event as a read error rather than against the event before it.
        """
        valid_buff = byte_mv.shape[0] if n is None else n
        cursor = 0
        yield_event = True
        while yield_event:
            try:
                cursor, event_id, _item_id, yield_event = self.read_buffer(byte_mv, cursor, valid_buff, 0, 0, file_idx=0)
                if event_id:
                    self.item_exit()
            except Exception as e:
                self.logger.error(str(e))
                raise OasisStreamException("Error reading stream", e)

            if event_id:
                self.event_read_log(event_id)
                self.finalize_event()
                yield event_id

    def read_event(self, stream_in, main_selector, stream_selector, mv, byte_mv, cursor, valid_buff, file_idx):
        """Read one event from stream_in
        close and remove the stream from main_selector when all is read

        Args:
            stream_in: stream to read
            main_selector: selector that contain all the streams
            stream_selector:  this stream selector
            mv: buffer memoryview
            byte_mv: numpy byte view of the buffer
            cursor: current cursor of the memory view
            valid_buff: valid data in memory view
            file_idx: file index

        Returns:
            event_id, cursor, valid_buff
        """
        event_id = 0
        item_id = 0
        try:
            while True:
                if valid_buff < PIPE_CAPACITY:
                    _select(stream_selector)
                    len_read = stream_in.readinto1(mv[valid_buff:])
                    valid_buff += len_read

                    if len_read == 0:
                        stream_selector.close()
                        main_selector.unregister(stream_in)
                        if event_id:
                            self.item_exit()
                            return event_id, cursor, valid_buff

                        break
                cursor, event_id, item_id, yield_event = self.read_buffer(byte_mv, cursor, valid_buff, event_id, item_id, file_idx=file_idx)

                if yield_event:
                    if 2 * cursor > valid_buff:
                        mv[:valid_buff - cursor] = mv[cursor: valid_buff]
                        valid_buff -= cursor
                        cursor = 0
                    return event_id, cursor, valid_buff
                else:
                    mv[:valid_buff - cursor] = mv[cursor: valid_buff]
                    valid_buff -= cursor
                    cursor = 0

        except Exception as e:
            self.logger.error(str(e))
            raise OasisStreamException("Error reading stream", e)

    def read_buffer(self, byte_mv, cursor, valid_buff, event_id, item_id, **kwargs):
        raise NotImplementedError

    def item_exit(self):
        pass

    def finalize_event(self):
        """Hook called by read_streams just before yielding each event_id.
        Subclasses use this to perform any per-event finishing work that read_buffer
        cannot do on its own — e.g. sorting accumulated state. Default is a no-op.
        """
        pass

    def event_read_log(self, event_id):
        pass


# read_buffer template,
# add you input argument and implement what is needed in the three steps ('do new item setup', 'do loss read', 'do item exit')
#
# @nb.jit(nopython=True, cache=True)
# def read_buffer(byte_mv, cursor, valid_buff, event_id, item_id, [array necessary to load and store the event data]):
#
#     last_event_id = event_id
#     while True:
#         if item_id:
#             if valid_buff -  cursor < (oasis_int_size + oasis_float_size):
#                 break
#             sidx, cursor = mv_read(byte_mv, cursor, oasis_int, oasis_int_size)
#             if sidx:
#                 loss, cursor = mv_read(byte_mv, cursor, oasis_float, oasis_float_size)
#                 loss = 0 if np.isnan(loss) else loss
#
#                 ###### do loss read ######
#                 ##########
#
#             else:
#                 ##### do item exit ####
#                 ##########
#                 cursor += oasis_float_size
#                 item_id = 0
#         else:
#             if valid_buff -  cursor < 2 * oasis_int_size:
#                 break
#             event_id, cursor = mv_read(byte_mv, cursor, oasis_int, oasis_int_size)
#             if event_id != last_event_id:
#                 if last_event_id: # we have a new event we return the one we just finished
#                     return cursor - oasis_int_size, last_event_id, 0, 1
#                 else: # first pass we store the event we are reading
#                     last_event_id = event_id
#             item_id, cursor = mv_read(byte_mv, cursor, oasis_int, oasis_int_size)
#
#             ##### do new item setup #####
#             ##########
#     return cursor, event_id, item_id, 0


def write_mv_to_stream(stream, byte_mv, cursor):
    """Write the first ``cursor`` bytes of ``byte_mv`` to ``stream``.

    A blocking write already waits for the reader, so there is no ``select``: it would add nothing
    on a pipe, and it fails on a regular file on macOS (reported exceptional) and on Windows (sockets only).
    The loop covers a raw stream that writes only part of the buffer.
    """
    written = 0
    while written < cursor:
        written += stream.write(byte_mv[written:cursor])
