"""This file houses the classes that load the footprint data from compressed, binary, and CSV files."""
import json
import logging
import pickle
import mmap
import os
from contextlib import ExitStack
from typing import Dict, List, Union
from zlib import decompress

import numpy as np
import pandas as pd
import numba as nb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from oasis_data_manager.df_reader.config import clean_config, InputReaderConfig, get_df_reader
from oasis_data_manager.df_reader.reader import OasisReader
from oasis_data_manager.filestore.backends.base import BaseStorage
from .common import (
    FootprintHeader, EventIndexBin, EventIndexBinZ, Event,
    EventDynamic, footprint_filename, footprint_index_filename,
    zfootprint_filename, zfootprint_index_filename,
    csvfootprint_filename, parquetfootprint_filename,
    parquetfootprint_meta_filename, event_defintion_filename,
    hazard_case_filename, fp_format_priorities,
    parquetfootprint_chunked_dir,
    parquetfootprint_chunked_lookup, footprint_bin_lookup,
    SECTION_MERGE_OPTIONS, SECTION_MERGE_DEFAULT,
)
from oasislmf.pytools.common.data import (
    footprint_event_dtype, areaperil_int, memmap_or_empty, is_first_entry_zlib_compressed, isin_sorted, unique_sorted
)
from oasislmf.pytools.getmodel.dynamic_footprint import (
    LEVEL_SCALE, MERGE_MAX, MERGE_MAX_INDEPENDENT, MERGE_SUM, bracket_rows, collapse, empty_distributions, interpolate_brackets,
    is_sorted, merge_sections, section_areaperils, sorted_within_sections)

logger = logging.getLogger(__name__)

# the section_id key of a file partitioned by section (section_id=N/), given as an integer so that
# a reader does not infer its type from every partition name
SECTION_PARTITIONING = ds.partitioning(pa.schema([("section_id", pa.int64())]), flavor="hive")
# the events the run computes, read from the run directory as input/sections.csv is
EVENTS_FILE = os.path.join('input', 'events.bin')

# files of a dynamic footprint's hazard saved for sharing between processes, see FootprintParquetDynamic.save_shared
SHARED_MANIFEST = 'manifest.json'
# what a save holds and in which order: the hazard case by (section, return period) runs (see
# hazard_case_runs) and the event definition by event_id. A save in another layout is not used
SHARED_LAYOUT = 'section_return_period_runs+event_definition_by_event'
# the version of what a prepared hazard case guarantees: each section validated by validate_hazard_case
# and its rows in sort_hazard_case's order. A model's preparation step writes it to the footprint meta
# file as hazard_case_layout; a run trusts the data only for this version, and sorts and validates any
# other. Bump it when that order or those checks change, so data prepared for the old ones is redone.
HAZARD_CASE_LAYOUT = 1
# (required, optional) columns the footprint build uses, the only ones saved; other columns are not needed
SHARED_HAZARD_CASE_COLUMNS = (['section_id', 'areaperil_id', 'return_period', 'intensity'], ['probability'])
SHARED_EVENT_DEFINITION_COLUMNS = (['event_id', 'section_id', 'rp_from', 'rp_to', 'interpolation'], [])

uncompressedMask = 1 << 1
intensityMask = 1


CURRENT_DIRECTORY = str(os.getcwd())


def select_row_groups(metadata, sorted_areaperil_ids):
    """Indices of the row groups in a parquet file that may hold one of sorted_areaperil_ids.

    A row group is skipped only if its areaperil_id min/max statistics show it holds none of them.
    Row groups without statistics are always kept.

    Args:
        metadata (pyarrow.parquet.FileMetaData): the parquet file's metadata
        sorted_areaperil_ids (np.array): sorted, unique areaperil_ids being looked for

    Returns: (list[int]) row group indices, in file order
    """
    if 'areaperil_id' not in metadata.schema.names:
        return list(range(metadata.num_row_groups))
    column = metadata.schema.names.index('areaperil_id')
    keep = []
    for i in range(metadata.num_row_groups):
        stats = metadata.row_group(i).column(column).statistics
        if stats is None or not stats.has_min_max:
            keep.append(i)
            continue
        j = np.searchsorted(sorted_areaperil_ids, stats.min)
        if j < len(sorted_areaperil_ids) and sorted_areaperil_ids[j] <= stats.max:
            keep.append(i)
    return keep


@nb.njit(cache=True)
def has_number_in_range(sorted_areaperil_ids, min_areaperil_id, max_areaperil_id):
    """Whether any of sorted_areaperil_ids lies in [min_areaperil_id, max_areaperil_id].

    sorted_areaperil_ids must be sorted ascending; unsorted ids give a wrong answer, not an error.
    """
    j = np.searchsorted(sorted_areaperil_ids, min_areaperil_id)
    return j < sorted_areaperil_ids.shape[0] and sorted_areaperil_ids[j] <= max_areaperil_id


def df_to_numpy(dataframe, dtype, columns={}) -> np.array:
    """Convert a pandas DataFrame to a numpy structured array.

    Args:
        dataframe: DataFrame to convert to numpy
        dtype: numpy dtype of the output ndarray
        columns: optional dict-like object (with get method) mapping np_column => dataframe_column if they are different

    Returns:
        numpy nd array

    >>> dataframe = pd.DataFrame({'a':[1,2], 'b':[0.0, 1.0]})
    >>> dtype = np.dtype([('a', np.int64), ('c', np.float32),])
    >>> columns = {'c': 'b'}
    >>> df_to_numpy(dataframe, dtype, columns)
    array([(1, 0.), (2, 1.)], dtype=[('a', '<i8'), ('c', '<f4')])
    """
    numpy_data = np.empty(len(dataframe), dtype=dtype)
    for np_column in dtype.fields.keys():
        numpy_data[:][np_column] = dataframe[columns.get(np_column, np_column)].to_numpy()
    return numpy_data


@nb.njit(cache=True)
def get_event_map(event_ids):
    event_map = {}
    cur_event_id = event_ids[0]
    last_idx = 0
    for cur_idx in range(1, len(event_ids)):
        if event_ids[cur_idx] != cur_event_id:
            event_map[cur_event_id] = (last_idx, cur_idx)
            cur_event_id = event_ids[cur_idx]
            last_idx = cur_idx
    event_map[cur_event_id] = (last_idx, len(event_ids))
    return event_map


class OasisFootPrintError(Exception):
    """Raises exceptions when loading footprints."""

    def __init__(self, message: str) -> None:
        """The constructor of the OasisFootPrintError class.

        Args:
            message: (str) the message to be raised
        """
        super().__init__(message)


class Footprint:
    """This class is the base class for the footprint loaders.

    Attributes:
        storage (BaseStorage): the storage object used to lookup files
        stack (ExitStack): the context manager that combines other context managers and cleanup functions
    """

    def __init__(
            self, storage: BaseStorage,
            df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader",
            areaperil_ids=None
    ) -> None:
        """The constructor for the Footprint class.

        Args:
            storage (BaseStorage): the storage object used to lookup files
            df_engine (str): the engine to use when loading dataframes
            areaperil_ids (list): areaperil_ids that will be useful. Stored sorted and unique, which
              areaperil_in_range relies on.
        """
        self.storage = storage
        self.stack = ExitStack()
        self.df_engine = df_engine
        if areaperil_ids is not None:
            self.areaperil_ids = unique_sorted(np.array(areaperil_ids, dtype=areaperil_int))
        else:
            self.areaperil_ids = None

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.stack.__exit__(exc_type, exc_value, exc_traceback)

    @staticmethod
    def get_footprint_fmt_priorities():
        """Get list of footprint file format classes in order of priority.

        Returns: (list) footprint file format classes
        """
        format_to_class = {
            'parquet_chunk': FootprintParquetChunk,
            'parquet': FootprintParquet, 'csv': FootprintCsv,
            'binZ': FootprintBinZ, 'bin': FootprintBin,
            'parquet_dynamic': FootprintParquetDynamic,
        }
        priorities = [format_to_class[fmt] for fmt in fp_format_priorities if fmt in format_to_class]

        return priorities

    @classmethod
    def load(
        cls,
        storage: BaseStorage,
        ignore_file_type=set(),
        df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader",
        areaperil_ids=None,
        section_merge=None,
        shared_dir=None,
        **kwargs
    ):
        """Loads the loading classes defined in this file checking to see if the files are in the static path
        whilst doing so. The loading goes through the hierarchy with the following order:

        -> parquet
        -> compressed binary file
        -> binary file
        -> CSV file
        -> parquet (with dynamic generation)

        If the compressed binary file is present, this will be loaded. If it
        is not, then the binary file will be loaded
        and so on.

        Args:
            storage (BaseStorage): the storage object used to lookup files
            ignore_file_type (Set[str]): type of file to be skipped in the hierarchy. This can be a choice of:

            parquet
            json
            z
            bin
            idx

            df_engine (str): the engine to use when loading dataframes
            areaperil_ids (list): areaperil_ids to filter the loaded footprint to
            section_merge (str or None): how a dynamic footprint merges an areaperil's intensities
                across the sections of one event, one of SECTION_MERGE_OPTIONS. None takes the
                default. Ignored by the other footprint formats, which have no sections.
            shared_dir (str or None): directory where a dynamic footprint's hazard was saved by
                FootprintParquetDynamic.save_shared, memory-mapped instead of read from the model data
                when present. Ignored by the other footprint formats.
            **kwargs: additional keyword arguments, accepted and ignored so that callers can
                forward a wider parameter dict

        Returns: (Union[FootprintBinZ, FootprintBin, FootprintCsv]) the loaded class
        """
        footprint_class = cls.get_footprint_class(storage, ignore_file_type)
        if footprint_class is FootprintParquetDynamic:
            return footprint_class(storage, df_engine=df_engine, areaperil_ids=areaperil_ids,
                                   section_merge=section_merge, shared_dir=shared_dir)
        return footprint_class(storage, df_engine=df_engine, areaperil_ids=areaperil_ids)

    @classmethod
    def get_footprint_class(cls, storage: BaseStorage, ignore_file_type=set()):
        """The footprint class ``load`` opens the model's footprint with, the first format in priority order it has.

        Args:
            storage (BaseStorage): the storage object used to lookup files
            ignore_file_type (Set[str]): file types to skip, as in ``load``

        Returns: (type) a Footprint subclass

        Raises:
            OasisFootPrintError: if the model data holds no footprint in a format it can read
        """
        for footprint_class in cls.get_footprint_fmt_priorities():
            if all(storage.exists(filename) and filename.rsplit('.', 1)[-1] not in ignore_file_type
                   for filename in footprint_class.footprint_filenames):
                for filename in footprint_class.footprint_filenames:
                    logger.debug(f"loading {filename}")
                return footprint_class
        if storage.isfile("footprint.parquet"):
            raise OasisFootPrintError(
                message="footprint.parquet needs to be partitioned in order to work, please see: "
                "oasislmf.pytools.data_layer.conversions.footprint => convert_bin_to_parquet"
            )
        raise OasisFootPrintError(message="no valid footprint found")

    @classmethod
    def get_num_intensity_bins(cls, storage: BaseStorage, ignore_file_type=set(),
                               df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader"):
        """The number of intensity bins of the model's footprint, without loading its events.

        Args:
            storage (BaseStorage): the storage object used to lookup files
            ignore_file_type (Set[str]): file types to skip, as in ``load``
            df_engine (str): the engine to use when loading dataframes

        Returns: (int) the number of intensity bins
        """
        return cls.get_footprint_class(storage, ignore_file_type).read_num_intensity_bins(storage, df_engine)

    @classmethod
    def read_num_intensity_bins(cls, storage: BaseStorage, df_engine):
        """This format's number of intensity bins, by opening it; a format that has it in a header overrides this."""
        with cls(storage, df_engine=df_engine) as footprint:
            return int(footprint.num_intensity_bins)

    def get_event(self, event_id):
        raise NotImplementedError()

    def get_df_reader(self, filepath, **kwargs) -> OasisReader:
        # load the base df engine config and add the connection parameters
        df_reader_config = clean_config(InputReaderConfig(filepath=filepath, engine=self.df_engine))
        df_reader_config["engine"]["options"]["storage"] = self.storage

        return get_df_reader(df_reader_config, **kwargs)

    @staticmethod
    def prepare_df_data(data_frame: pd.DataFrame) -> np.array:
        """Reads footprint data from a parquet file.

        Returns: (np.array) footprint data loaded from the parquet file
        """
        return df_to_numpy(data_frame, Event)

    def areaperil_in_range(self, event_id, events_dict):
        if self.areaperil_ids is None:
            return True  # If its none we are searching all the places
        if event_id not in events_dict:
            return False
        min_areaperil_id, max_areaperil_id = events_dict[event_id]
        return has_number_in_range(
            self.areaperil_ids, min_areaperil_id, max_areaperil_id
        )


class FootprintCsv(Footprint):
    """This class is responsible for loading footprint data from CSV.

    Attributes (when in context):
        footprint (np.array[footprint_event_dtype]): event data loaded from the CSV file
        num_intensity_bins (int): number of intensity bins in the data
        has_intensity_uncertainty (bool): if the data has uncertainty
        footprint_index (dict): map of footprint IDs with the index in the data
    """
    footprint_filenames = [csvfootprint_filename]

    def __enter__(self):
        self.reader = self.get_df_reader("footprint.csv", dtype=footprint_event_dtype)

        self.num_intensity_bins = self.reader.query(lambda df: df['intensity_bin_id'].max())

        self.has_intensity_uncertainty = self.reader.query(
            lambda df: df.groupby(
                ['event_id', 'areaperil_id']
            ).size().max() > 1
        )

        def _fn(df):
            footprint_index_df = df.groupby('event_id', as_index=False).size()
            footprint_index_df['offset'] = (footprint_index_df['size'].cumsum() - footprint_index_df['size'])

            footprint_index_df.set_index('event_id', inplace=True)
            return footprint_index_df
        self.footprint_index = self.reader.query(_fn).to_dict('index')

        return self

    def get_event(self, event_id):
        """Gets the event from self.footprint based off the event ID passed in.

        Args:
            event_id: (int) the ID belonging to the Event being extracted

        Returns: (np.array[footprint_event_dtype]) the event that was extracted
        """
        event_info = self.footprint_index.get(event_id)
        if event_info is None:
            return
        else:
            return self.prepare_df_data(self.reader.filter(lambda df: df[df["event_id"] == event_id]).as_pandas())


class FootprintBin(Footprint):
    """This class is responsible loading the event data from the footprint binary files.

    Attributes (when in context):
        footprint (mmap.mmap): loaded data from the binary file which has header and then Event data
        num_intensity_bins (int): number of intensity bins in the data
        has_intensity_uncertainty (bool): if the data has uncertainty
        footprint_index (dict): map of footprint IDs with the index in the data
        compressed (bool): if the events are zlib compressed despite the uncompressed file names
    """
    footprint_filenames = [footprint_filename, footprint_index_filename]

    def __enter__(self):
        footprint_file = self.stack.enter_context(self.storage.with_fileno(footprint_filename))

        self.footprint = mmap.mmap(footprint_file.fileno(), length=0, access=mmap.ACCESS_READ)
        # closing the file doesn't release the mapping, and Windows can't delete a mapped file (#2238).
        # Safe as reads copy out of the mapping (slices) rather than holding views into it.
        self.stack.callback(self.footprint.close)

        footprint_header = np.frombuffer(bytearray(self.footprint[:FootprintHeader.itemsize]), dtype=FootprintHeader)

        self.num_intensity_bins = int(footprint_header['num_intensity_bins'].item())
        self.has_intensity_uncertainty = int(footprint_header['has_intensity_uncertainty'].item() & intensityMask)
        # the idx entries carry the decompressed size when the header says so, even uncompressed
        uncompressed_size = int((footprint_header['has_intensity_uncertainty'].item() & uncompressedMask) >> 1)

        f = self.stack.enter_context(self.storage.with_fileno(footprint_index_filename))
        idx_dtype = EventIndexBinZ if uncompressed_size else EventIndexBin
        self.footprint_index = np.array(memmap_or_empty(f, idx_dtype))
        self.compressed = self._is_compressed()
        if self.compressed:
            logger.warning(f"{footprint_filename} holds zlib compressed events, reading it as a compressed footprint. "
                           f"Compressed footprints should be named {zfootprint_filename} and {zfootprint_index_filename}")
        try:
            lookup_file = self.storage.with_fileno(footprint_bin_lookup)
            with lookup_file as f:
                lookup = mmap.mmap(f.fileno(), length=0, access=mmap.ACCESS_READ)
            df = pickle.loads(lookup)

            self.events_dict = {
                row.event_id: (row.min_areaperil_id, row.max_areaperil_id)
                for row in df.itertuples(index=False)
            }
        except FileNotFoundError:
            self.events_dict = None

        return self

    def _is_compressed(self):
        """Whether the events are zlib compressed, as csvtobin writes them when zipping under the
        uncompressed file names.

        Returns: (bool) True if the events are compressed
        """
        return is_first_entry_zlib_compressed(self.footprint, self.footprint_index)

    def get_event(self, event_id):
        """Gets the event from self.footprint based off the event ID passed in.

        Args:
            event_id: (int) the ID belonging to the Event being extracted

        Returns: (np.array(Event)) the event that was extracted
        """
        if self.events_dict:
            if not self.areaperil_in_range(event_id, self.events_dict):
                return None

        idx = np.searchsorted(self.footprint_index['event_id'], event_id)
        if idx >= len(self.footprint_index) or self.footprint_index['event_id'][idx] != event_id:
            return None
        event_info = self.footprint_index[idx]
        data = self.footprint[int(event_info['offset']): int(event_info['offset']) + int(event_info['size'])]
        if self.compressed:
            data = decompress(data)
        return np.frombuffer(data, Event)


class FootprintBinZ(Footprint):
    """This class is responsible for loading event data from compressed event data.

    Attributes (when in context):
        zfootprint (mmap.mmap): loaded data from the compressed binary file which has header and then Event data
        num_intensity_bins (int): number of intensity bins in the data
        has_intensity_uncertainty (bool): if the data has uncertainty
        uncompressed_size (int): the size in which the data is when it is decompressed
        index_dtype (Union[EventIndexBinZ, EventIndexBin]) the data type
        footprint_index (dict): map of footprint IDs with the index in the data
    """
    footprint_filenames = [zfootprint_filename, zfootprint_index_filename]

    def __enter__(self):
        zfootprint_file = self.stack.enter_context(self.storage.with_fileno(zfootprint_filename))
        self.zfootprint = mmap.mmap(zfootprint_file.fileno(), length=0, access=mmap.ACCESS_READ)
        self.stack.callback(self.zfootprint.close)  # as in FootprintBin

        footprint_header = np.frombuffer(bytearray(self.zfootprint[:FootprintHeader.itemsize]), dtype=FootprintHeader)

        self.num_intensity_bins = int(footprint_header['num_intensity_bins'].item())
        self.has_intensity_uncertainty = int(footprint_header['has_intensity_uncertainty'].item() & intensityMask)
        self.uncompressed_size = int((footprint_header['has_intensity_uncertainty'].item() & uncompressedMask) >> 1)

        if self.uncompressed_size:
            self.index_dtype = EventIndexBinZ
        else:
            self.index_dtype = EventIndexBin

        f = self.stack.enter_context(self.storage.with_fileno(zfootprint_index_filename))
        self.footprint_index = np.array(memmap_or_empty(f, self.index_dtype))

        try:
            lookup_file = self.storage.with_fileno(footprint_bin_lookup)
            with lookup_file as f:
                lookup = mmap.mmap(f.fileno(), length=0, access=mmap.ACCESS_READ)
            df = pickle.loads(lookup)

            self.events_dict = {
                row.event_id: (row.min_areaperil_id, row.max_areaperil_id)
                for row in df.itertuples(index=False)
            }
        except FileNotFoundError:
            self.events_dict = None

        return self

    def get_event(self, event_id):
        """Gets the event from self.zfootprint based off the event ID passed in.

        Args:
            event_id: (int) the ID belonging to the Event being extracted

        Returns: (np.array[Event]) the event that was extracted
        """
        idx = np.searchsorted(self.footprint_index['event_id'], event_id)
        if idx >= len(self.footprint_index) or self.footprint_index['event_id'][idx] != event_id:
            return None
        event_info = self.footprint_index[idx]
        if self.events_dict:
            if not self.areaperil_in_range(event_id, self.events_dict):
                return None
        zdata = self.zfootprint[int(event_info['offset']): int(event_info['offset']) + int(event_info['size'])]
        data = decompress(zdata)
        return np.frombuffer(data, Event)


class FootprintParquet(Footprint):
    """This class is responsible for loading event data from parquet event data.

    Attributes (when in context):
        num_intensity_bins (int): number of intensity bins in the data
        has_intensity_uncertainty (bool): if the data has uncertainty
        footprint_index (dict): map of footprint IDs with the index in the data
    """
    footprint_filenames: List[str] = [parquetfootprint_filename, parquetfootprint_meta_filename]

    def __enter__(self):
        with self.storage.open(parquetfootprint_meta_filename, 'r') as outfile:
            meta_data: Dict[str, Union[int, bool]] = json.load(outfile)

        self.num_intensity_bins = int(meta_data['num_intensity_bins'])
        self.has_intensity_uncertainty = int(meta_data['has_intensity_uncertainty'] & intensityMask)

        if self.areaperil_ids is not None:
            self.areaperil_ids_filter = [("areaperil_id", "in", self.areaperil_ids)]
            self.sorted_areaperil_ids = unique_sorted(self.areaperil_ids)
        else:
            self.areaperil_ids_filter = None

        return self

    def get_event(self, event_id: int):
        """Gets the event data from the partitioned parquet data file.

        Args:
            event_id: (int) the ID belonging to the Event being extracted

        Returns: (np.array[Event]) the event that was extracted
        """
        dir_path = f"footprint.parquet/event_id={event_id}/"
        if not self.storage.exists(dir_path):
            return np.empty(0, dtype=Event)
        if self.areaperil_ids is None:
            reader = self.get_df_reader(dir_path)
            return self.prepare_df_data(data_frame=reader.as_pandas())
        return self.get_event_row_groups(dir_path)

    def get_event_row_groups(self, dir_path):
        """Reads only the row groups that may hold one of self.areaperil_ids, then keeps only the
        rows with one of those areaperil_ids.

        pyarrow doesn't use row group statistics to skip data for an "in" filter, so filtering
        with one still decompresses every row of the event. Selecting row groups from their
        areaperil_id min/max statistics first skips most of the event when its rows are sorted by
        areaperil_id; if they aren't, every row group overlaps and the whole event is read, as
        before. The rows returned are the same either way.

        Args:
            dir_path (str): the event's directory in footprint.parquet

        Returns: (np.array[Event]) the event's rows with one of self.areaperil_ids
        """
        parts = []
        for file_path in sorted(self.storage.listdir(dir_path)):
            if os.path.basename(file_path).startswith(('.', '_')):  # not data files, as for pyarrow datasets
                continue
            with self.storage.open(file_path, 'rb') as f:
                parquet_file = pq.ParquetFile(f)
                row_groups = select_row_groups(parquet_file.metadata, self.sorted_areaperil_ids)
                if row_groups:
                    # filter in arrow before converting, so only the kept rows are ever copied to numpy
                    table = parquet_file.read_row_groups(row_groups, columns=list(Event.fields))
                    value_set = pa.array(self.sorted_areaperil_ids, type=table.schema.field('areaperil_id').type)
                    table = table.filter(pc.is_in(table['areaperil_id'], value_set=value_set))
                    part = np.empty(table.num_rows, dtype=Event)
                    for column in Event.fields:
                        part[column] = table[column].to_numpy()
                    parts.append(part)
        if not parts:
            return np.empty(0, dtype=Event)
        return np.concatenate(parts) if len(parts) > 1 else parts[0]


class FootprintParquetChunk(Footprint):
    footprint_filenames = [parquetfootprint_chunked_dir, parquetfootprint_meta_filename, parquetfootprint_chunked_lookup]
    current_reader = None
    current_partition = None

    def __enter__(self):
        with self.storage.open(parquetfootprint_meta_filename, 'r') as outfile:
            meta_data: Dict[str, Union[int, bool]] = json.load(outfile)

        self.num_intensity_bins = int(meta_data['num_intensity_bins'])
        self.has_intensity_uncertainty = int(meta_data['has_intensity_uncertainty'] & intensityMask)

        self.footprint_lookup_map = (self.get_df_reader("footprint_lookup.parquet").as_pandas()
                                     .set_index('event_id')
                                     .to_dict('index'))
        if self.areaperil_ids is not None:
            self.areaperil_ids_filter = [("areaperil_id", "in", list(self.areaperil_ids))]
        else:
            self.areaperil_ids_filter = None
        return self

    def get_event(self, event_id: int):
        """Gets the event data from the partitioned footprint_<partition>.parquet files
        under parquetfootprint_chunked_dir.

        Args:
            event_id (int): the ID belonging to the Event being extracted

        Returns:
            np.array[Event]: the event that was extracted, or None if the event is absent from the
                lookup map or from its partition
        """
        event_info = self.footprint_lookup_map.get(event_id)
        if event_info is None:
            return None

        partition = event_info["partition"]
        if partition != self.current_partition:
            self.current_partition = partition
            self.current_df = self.get_df_reader(os.path.join(parquetfootprint_chunked_dir, f"footprint_{partition}.parquet"),
                                                 filters=self.areaperil_ids_filter).as_pandas()
            if len(self.current_df):
                self.event_map = get_event_map(self.current_df["event_id"].to_numpy())
            else:
                self.event_map = {}

        if event_id in self.event_map:
            start_idx, end_idx = self.event_map[event_id]
            return self.prepare_df_data(data_frame=self.current_df[start_idx: end_idx])
        else:
            return None

    def get_events(self, partition):
        reader = self.get_df_reader(os.path.join(parquetfootprint_chunked_dir, f"footprint_{partition}.parquet"))

        df = reader.as_pandas()
        events = [self.prepare_df_data(data_frame=group) for _, group in df.groupby("event_id")]
        return events


def validate_section_merge(section_merge):
    """Resolve the section_merge option, failing at load on an unknown value.

    Raises here rather than at the first event with a multi-section areaperil: a portfolio may
    hold no such areaperil, and a mistyped option must not go unnoticed until one does.
    """
    if section_merge is None:
        return SECTION_MERGE_DEFAULT
    if section_merge not in SECTION_MERGE_OPTIONS:
        raise OasisFootPrintError(
            f"unknown section_merge {section_merge!r}, valid options are {', '.join(SECTION_MERGE_OPTIONS)}")
    return section_merge


class FootprintParquetDynamic(Footprint):
    """This class is responsible for loading event data from parquet dynamic event sets and maps
    It will build the footprint from the underlying event defintion and hazard case files

    Either file may be partitioned by section_id (i.e. be a directory of section_id=N/
    subdirectories) or be a single unpartitioned parquet file, independently of the other.
    A partitioned file is read by opening the portfolio's section_id=N/ directories one by one
    when it needs only a small share of them, otherwise in one go with a section_id filter, as
    an unpartitioned file is.

    __enter__ bulk-loads the hazard case for this portfolio's sections and areaperils, which is
    all get_event ever needs of it, so model data the footprint cannot use is refused when it is
    opened. Every process loading the hazard case holds its own copy, so it can be saved once with
    the save_shared classmethod and memory-mapped by each process instead (shared_dir), in which
    case __enter__ maps it straight away. A caller needing only num_intensity_bins reads it with
    Footprint.get_num_intensity_bins, which opens nothing. The event definition is bulk-loaded too, for the portfolio's
    sections and the run's events, and sorted by event_id: get_event looks an event up in it by
    binary search, whether it is in memory or memory-mapped.

    Both files may also be sparse: a section that is absent from the event definition has no
    events affecting it, and a section absent from the hazard case is unaffected by the
    modelled perils. Either absence makes the locations of that section not at risk, which is
    reported to the caller as get_event returning None rather than as an error.

    Attributes (when in context):
        num_intensity_bins (int): number of intensity bins in the data
        has_intensity_uncertainty (bool): if the data has uncertainty. Only "no" is supported
        return periods (list): the list of return periods in the model. Not currently used
    """
    footprint_filenames: List[str] = [event_defintion_filename, hazard_case_filename, parquetfootprint_meta_filename]

    # partitions are opened one by one when the portfolio needs at most this share of them
    partition_read_max_share = 1 / 1000
    # rows of the hazard case read at once, which bounds the memory its sort and validation take,
    # and the sections of the first read, before the rows a section has are known
    hazard_case_part_rows = 10_000_000
    hazard_case_first_part_sections = 16

    def __init__(self, storage: BaseStorage, df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader",
                 areaperil_ids=None, section_merge=None, shared_dir=None, event_ids=None) -> None:
        """The constructor for the FootprintParquetDynamic class.

        Args:
            storage (BaseStorage): the storage object used to lookup files
            df_engine (str): the engine to use when loading dataframes
            areaperil_ids (list): areaperil_ids that will be useful
            section_merge (str or None): how an areaperil's intensities are merged across the
                sections of one event, one of SECTION_MERGE_OPTIONS. None takes SECTION_MERGE_DEFAULT.
            shared_dir (str or None): directory written by save_shared. When it holds a complete save,
                the hazard case and partitioned event definition are memory-mapped from it rather than
                read from the model data.
            event_ids (list or None): the events the run computes, the only ones whose definition is
                loaded. None takes input/events.bin, or every event when the run directory has none.

        Raises:
            OasisFootPrintError: if section_merge is not a known option
        """
        super().__init__(storage, df_engine=df_engine, areaperil_ids=areaperil_ids)
        self.section_merge = validate_section_merge(section_merge)
        self.shared_dir = shared_dir
        self.event_ids = event_ids

    def _section_partitions(self, filename):
        """List the section_ids a parquet file is partitioned into.

        This is a property of the model data alone: it must not depend on which sections the
        portfolio happens to use, as a partitioned file is allowed to hold none of them.

        Args:
            filename (str): the parquet file or dataset directory to inspect

        Returns: (set[int] | None) the section_ids of its section_id=N/ partitions, or None if
            the file is not partitioned by section_id
        """
        if not self.storage.exists(filename) or self.storage.isfile(filename):
            return None

        partitions = set()
        for entry in self.storage.listdir(filename):
            name = os.path.basename(str(entry).rstrip('/'))
            if name.startswith('section_id='):
                partitions.add(int(name[len('section_id='):]))
        return partitions or None

    @staticmethod
    def _read_meta(storage):
        with storage.open(parquetfootprint_meta_filename, 'r') as outfile:
            return json.load(outfile)

    @classmethod
    def read_num_intensity_bins(cls, storage, df_engine):
        """From the footprint meta file alone."""
        return int(cls._read_meta(storage)['num_intensity_bins'])

    def __enter__(self):
        self._setup()
        if self.shared_dir is not None and self._load_shared():
            return self
        # at open rather than on first use, so that model data the footprint refuses stops the run
        # when it is opened
        self._load()
        return self

    def _setup(self):
        """Read the meta file and the run's sections, areaperils and events: what a load or a save reads by."""
        meta_data: Dict[str, Union[int, bool]] = self._read_meta(self.storage)

        self.num_intensity_bins = int(meta_data['num_intensity_bins'])
        self.has_intensity_uncertainty = int(meta_data['has_intensity_uncertainty'] & intensityMask)
        layout = meta_data.get('hazard_case_layout')
        self.hazard_case_prepared = layout == HAZARD_CASE_LAYOUT
        if layout is not None and not self.hazard_case_prepared:
            logger.info(f"hazard case prepared for layout {layout}, this version reads layout {HAZARD_CASE_LAYOUT}: "
                        f"it is sorted and validated at load")

        self.df_location_sections = pd.read_csv('input/sections.csv')
        self.location_sections = set(list(self.df_location_sections['section_id']))
        if self.areaperil_ids is None:
            self.areaperil_ids = pd.read_csv('input/keys.csv', usecols=['AreaPerilID']).AreaPerilID.unique()

        self.areaperil_ids_filter = [("areaperil_id", "in", self.areaperil_ids)]
        # the definitions of the events the run computes, not of every event of the model's catalogue
        if self.event_ids is None and os.path.isfile(EVENTS_FILE):
            self.event_ids = np.fromfile(EVENTS_FILE, dtype=np.int32)
        self.event_ids_filter = None if self.event_ids is None else [
            ("event_id", "in", unique_sorted(np.asarray(self.event_ids, dtype=np.int64)))]
        self.absent_sections_reported = {}

        # the event definition get_event looks events up in, loaded or memory-mapped: its columns,
        # sorted by event_id; None when no event affects the portfolio
        self.event_definition = None
        self.confluence_areaperils = np.empty(0, np.uint64)
        # the hazard case get_event builds from, loaded or memory-mapped: its columns, and its
        # (section, return period) runs, see hazard_case_runs; None when no section has hazard
        self.hazard = None
        self.hazard_runs = None

    def _load(self):
        """Load the portfolio's sections from the model data.

        The hazard case is not read when no event in the model data affects the portfolio.
        """
        if self._load_event_definitions():
            self._load_hazard_case()

    def _report_absent_sections(self, filename, absent):
        reported = self.absent_sections_reported.setdefault(filename, set())
        newly_absent = sorted(set(absent) - reported)
        if not newly_absent:
            return

        reported.update(newly_absent)
        logger.info(f"sections {newly_absent} have no data in {filename} for this portfolio, "
                    f"so their locations are treated as not at risk")

    def _columns(self, filename, columns, partitions):
        """The columns of a parquet file the footprint build reads: every required one, and the optional ones it has.

        Reading only these keeps the other columns of the model data, such as a string peril_id,
        out of memory: a bulk load holds every row of the portfolio's sections.

        Args:
            filename (str): the parquet file or dataset directory
            columns (tuple[list, list]): the required and the optional columns, as SHARED_HAZARD_CASE_COLUMNS
            partitions (set[int] | None): the section_ids the file is partitioned into, or None

        Returns: (list) the columns to read, section_id among them
        """
        required, optional = columns
        if not optional:
            return list(required)
        # the schema of one partition stands for the dataset's: discovering the whole dataset lists
        # every section_id=N/ directory, the cost _read_partitions exists to avoid. A flat file's
        # partitioning is inferred, as it has its own section_id type.
        source = filename if partitions is None else f'{filename}/section_id={min(partitions)}'
        names = set(ds.dataset(source, filesystem=self.storage.fs, format='parquet', partitioning='hive').schema.names)
        return list(required) + [column for column in optional if column in names]

    def _read_df(self, path, columns=None, **reader_kwargs):
        """Read ``path`` with the df reader, keeping only ``columns`` (all of them for None).

        The columns are cut again after the read for a reader engine that ignores them, as
        OasisPyarrowReader does.
        """
        if columns is not None:
            reader_kwargs['columns'] = columns
        df = self.get_df_reader(path, **reader_kwargs).as_pandas()
        return df if columns is None else df[columns]

    def _read_sections(self, filename, sections, partitions, filters=None, columns=None, dataset=None):
        """Read the requested sections of a parquet file, treating absent sections as empty.

        Args:
            filename (str): the parquet file or dataset directory to read
            sections (iterable): the section_ids to read
            partitions (set[int] | None): the section_ids the file is partitioned into, or None
                if it is not partitioned
            filters (list): optional pyarrow filters pushed down to the reader
            columns (list or None): the columns to read, section_id among them; None reads them all
            dataset (pyarrow.dataset.Dataset or None): the partitioned file, already discovered, for
                a caller reading most of its sections a few at a time (see _hazard_case_dataset): it is
                filtered rather than discovered again for each read

        Returns: (pd.DataFrame) the concatenated sections with a section_id column, or an
            empty DataFrame if none of the sections holds any data.
        """
        sections = sorted(int(section) for section in sections)
        if not sections:
            return pd.DataFrame()

        section_filters = (filters or []) + [("section_id", "in", sections)]
        if dataset is not None:
            df_sections = dataset.to_table(filter=pq.filters_to_expression(section_filters), columns=columns).to_pandas()
        elif partitions is not None and len(sections) <= len(partitions) * self.partition_read_max_share:
            df_sections = self._read_partitions(filename, sorted(partitions.intersection(sections)), filters, columns)
        else:
            df_sections = self._read_df(filename, columns, filters=section_filters, partitioning=SECTION_PARTITIONING)
        # one integer type whichever layout the file has, so the fillna and merge in
        # _build_footprint behave the same for partitioned and flat files
        df_sections['section_id'] = df_sections['section_id'].astype('int64')
        present = set() if df_sections.empty else set(df_sections['section_id'])
        self._report_absent_sections(filename, set(sections) - present)
        return df_sections

    def _read_partitions(self, filename, sections, filters=None, columns=None):
        """Read the section_id=N/ directories of a partitioned file.

        Args:
            filename (str): the partitioned dataset directory
            sections (list[int]): the section_ids to read, all of which have a partition
            filters (list): optional pyarrow filters pushed down to the reader
            columns (list or None): the columns to read; section_id, which the directory names
                rather than the files hold, is added to each partition. None reads them all

        Returns: (pd.DataFrame) the concatenated sections with a section_id column
        """
        reader_kwargs = {'filters': filters} if filters else {}
        if columns is not None:
            columns = [column for column in columns if column != 'section_id']
        df_partitions = []
        for section in sections:
            df_partition = self._read_df(f'{filename}/section_id={section}', columns, **reader_kwargs)
            df_partitions.append(df_partition.assign(section_id=section))

        if not df_partitions:
            return pd.DataFrame({'section_id': pd.Series(dtype='int64')})
        return pd.concat(df_partitions, ignore_index=True)

    def _load_event_definitions(self):
        """Bulk-load the event definitions of this portfolio's sections, for the run's events.

        Returns: (bool) False if no event in the model data affects the portfolio at all
        """
        partitions = self._section_partitions(event_defintion_filename)
        df_event_definition = self._read_sections(
            event_defintion_filename, self.location_sections, partitions, filters=self.event_ids_filter,
            columns=self._columns(event_defintion_filename, SHARED_EVENT_DEFINITION_COLUMNS, partitions))
        if df_event_definition.empty:
            logger.warning(f"no section of this portfolio is in {event_defintion_filename} for the run's events, "
                           f"so no event affects it and every loss will be zero")
            return False

        validate_event_definition(df_event_definition)
        # sorted by event_id, which get_event searches; the order of an event's rows does not
        # matter, _build_from_runs puts them in section order
        order = np.argsort(df_event_definition['event_id'].to_numpy(), kind='stable')
        self.event_definition = {column: df_event_definition[column].to_numpy()[order] for column in df_event_definition.columns}
        return True

    def _load_hazard_case(self):
        """Load the hazard of this portfolio's sections and areaperils into memory.

        The hazard case does not depend on the event, so it is read once here rather than per
        get_event, in the arrays a save is memory-mapped as.
        """
        arrays = HazardCaseArrays()
        if self._read_hazard_case(arrays):
            arrays.close()
            self.hazard = arrays.hazard
            self.hazard_runs = (arrays.run_sections, arrays.run_return_periods, arrays.run_offsets)
            self.confluence_areaperils = arrays.confluence_areaperils

    @classmethod
    def save_shared(cls, storage: BaseStorage, shared_dir, df_engine="oasis_data_manager.df_reader.reader.OasisPandasReader",
                    areaperil_ids=None, event_ids=None):
        """Save the portfolio's hazard case and event definition for other processes to memory-map (see shared_dir).

        Each column the footprint build uses (SHARED_HAZARD_CASE_COLUMNS, SHARED_EVENT_DEFINITION_COLUMNS)
        is saved as its own .npy file in the order the footprint build reads it (sort_hazard_case), with
        the index of its (section, return period) runs and the areaperils lying in several sections. The
        manifest is written last, so a save that did not finish is not used; it records the layout, so a
        save in another one is not used either.

        The hazard case is never held whole: it is read a few sections at a time
        (``hazard_case_part_rows``) and each part appended to the files, as the build walks it
        section by section. Like opening the footprint, it reads input/ from the working directory.

        Args:
            storage (BaseStorage): the storage object used to lookup files
            shared_dir (str): the directory to save into
            df_engine (str): the engine to use when loading dataframes
            areaperil_ids (list or None): the portfolio's areaperil_ids; None reads input/keys.csv
            event_ids (list or None): the run's events; None reads input/events.bin

        Returns: (bool) True if saved; False if there is nothing to share (no event or hazard affects
            the portfolio) or a column it uses is missing or not numeric, in which case each process reads
            the model data
        """
        footprint = cls(storage, df_engine=df_engine, areaperil_ids=areaperil_ids, event_ids=event_ids)
        with footprint.stack:
            footprint._setup()
            return footprint._save(shared_dir)

    def _save(self, shared_dir):
        if not self._load_event_definitions():
            return False

        manifest_path = os.path.join(shared_dir, SHARED_MANIFEST)
        if os.path.exists(manifest_path):
            os.remove(manifest_path)
        os.makedirs(shared_dir, exist_ok=True)

        manifest = {'layout': SHARED_LAYOUT, 'columns': {}}
        columns = shared_columns('event_definition', pd.DataFrame(self.event_definition), SHARED_EVENT_DEFINITION_COLUMNS)
        if columns is None:
            return False
        for column in columns:
            np.save(os.path.join(shared_dir, f'event_definition.{column}.npy'), self.event_definition[column])
        manifest['columns']['event_definition'] = columns

        writer = SharedHazardCaseWriter(shared_dir)
        if not self._read_hazard_case(writer):
            return False
        writer.close()
        manifest['columns']['hazard_case'] = writer.columns
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f)
        return True

    def _prepare_hazard_case(self, df_hazard_case):
        """Validate and sort hazard case rows read by _read_sections, unless the model data is prepared.

        Prepared data (``hazard_case_layout`` in the footprint meta file is HAZARD_CASE_LAYOUT) has each section's rows
        validated and in sort_hazard_case's order, but the sections may still come out of the reader
        in another order: a dataset read with a section filter lists partitions by directory name
        (section_id=113 before section_id=49). They are put back in section order, which the stable
        sort does for whole sections.
        """
        if not self.hazard_case_prepared:
            df_hazard_case = sort_hazard_case(df_hazard_case)
            validate_hazard_case(df_hazard_case)
            return df_hazard_case
        return in_section_order(df_hazard_case)

    def _hazard_case_dataset(self, partitions):
        """The partitioned hazard case discovered once, for a read of most of its sections; else None.

        Read a few sections at a time, the portfolio's hazard case would otherwise list every
        section_id=N/ directory again for each part. A portfolio needing few sections opens their
        directories one by one and needs no discovery.
        """
        if partitions is None or len(self.location_sections) <= len(partitions) * self.partition_read_max_share:
            return None
        return ds.dataset(hazard_case_filename, filesystem=self.storage.fs, format='parquet',
                          partitioning=SECTION_PARTITIONING)

    def _read_hazard_case(self, sink):
        """Read the portfolio's hazard case a few sections at a time, in section order, into ``sink``.

        A part holds whole sections, so validating and sorting it is validating and sorting its rows
        of the whole. Its number of sections aims at ``hazard_case_part_rows`` rows, from the rows per
        section read so far, and at most doubles from one part to the next. An unpartitioned file is
        read in one part: each part would scan it whole.

        Read through a discovered dataset (_hazard_case_dataset), a part is filtered to the portfolio's
        areaperils after it is read, by binary search: pushed down to pyarrow, the filter builds a hash
        set of every areaperil id on each read, seconds per part for millions of ids. A part's size
        counts its rows before that filter, so the rows it drops are bounded too.

        Returns: (bool) False if the sink refused the columns or no section has hazard
        """
        partitions = self._section_partitions(hazard_case_filename)
        columns = self._columns(hazard_case_filename, SHARED_HAZARD_CASE_COLUMNS, partitions)
        dataset = self._hazard_case_dataset(partitions)
        if dataset is None:
            filters, areaperil_ids = self.areaperil_ids_filter, None
        else:
            filters, areaperil_ids = None, unique_sorted(np.asarray(self.areaperil_ids))
        sections = sorted(int(section) for section in self.location_sections)
        n_sections = len(sections) if partitions is None else self.hazard_case_first_part_sections
        n_read_sections = n_read_rows = 0
        i = 0
        while i < len(sections):
            part = sections[i:i + n_sections]
            i += len(part)
            df_hazard_case = self._read_sections(hazard_case_filename, part, partitions, filters=filters,
                                                 columns=columns, dataset=dataset)
            n_read_sections += len(part)
            n_read_rows += len(df_hazard_case)
            n_sections = max(1, min(2 * n_sections, self.hazard_case_part_rows * n_read_sections // max(n_read_rows, 1)))
            if areaperil_ids is not None and not df_hazard_case.empty:
                df_hazard_case = df_hazard_case[isin_sorted(df_hazard_case['areaperil_id'].to_numpy(), areaperil_ids, sorted_unique=True)]
                # a section left with none of the portfolio's areaperils is not at risk, as when the filter is pushed down
                present = set(np.unique(df_hazard_case['section_id'].to_numpy())) if len(df_hazard_case) else set()
                self._report_absent_sections(hazard_case_filename, set(part) - present)
            if df_hazard_case.empty:
                continue
            if not sink.write(self._prepare_hazard_case(df_hazard_case)):
                return False
            del df_hazard_case
        if sink.n_rows == 0:
            # the modelled perils leave every section of this portfolio unaffected
            logger.warning(f"no section of this portfolio has hazard in {hazard_case_filename}, "
                           f"so every loss will be zero")
            return False
        return True

    def _load_shared(self):
        """Memory-map the hazard case and the event definition saved by save_shared.

        Returns: (bool) False if shared_dir holds no complete save for this model data's layout
        """
        manifest_path = os.path.join(self.shared_dir, SHARED_MANIFEST)
        if not os.path.isfile(manifest_path):
            return False
        with open(manifest_path) as f:
            manifest = json.load(f)
        if manifest.get('layout') != SHARED_LAYOUT:
            return False

        def load(name):
            return np.load(os.path.join(self.shared_dir, f'{name}.npy'), mmap_mode='r')

        self.hazard = {column: load(f'hazard_case.{column}') for column in manifest['columns']['hazard_case']}
        # one entry per (section, return period): small, so read whole rather than mapped
        self.hazard_runs = tuple(np.asarray(load(f'hazard_case_run_{name}')) for name in ('sections', 'return_periods', 'offsets'))
        self.confluence_areaperils = np.asarray(load('confluence_areaperils'))
        self.event_definition = {column: load(f'event_definition.{column}') for column in manifest['columns']['event_definition']}
        logger.info(f"dynamic footprint memory-mapped from {self.shared_dir}")
        return True

    def get_event(self, event_id):
        """Build the footprint of an event, or None if it affects none of the portfolio's sections."""
        if self.event_definition is None:
            return None
        event_ids = self.event_definition['event_id']
        start, end = np.searchsorted(event_ids, event_id, 'left'), np.searchsorted(event_ids, event_id, 'right')
        if start == end:
            return None

        return self._build_event(pd.DataFrame(
            {column: np.asarray(values[start:end]) for column, values in self.event_definition.items()}))

    def _build_event(self, df_event_definition):
        """Build one event's footprint from the sections it affects that carry hazard.

        Args:
            df_event_definition (pd.DataFrame): the event definition rows of a single event

        Returns: (np.array[EventDynamic]) the footprint, or None if no section of the event
            is at risk. The hazard case holds only this portfolio's sections, so keeping the
            event's sections that have runs in it drops both the sections outside the portfolio
            and those the modelled perils leave unaffected.
        """
        if self.hazard is None:
            return None
        # run_sections is sorted (with repeats, one per return period): a binary search per row of
        # the event, rather than np.isin hashing every run each event
        run_sections = self.hazard_runs[0]
        if len(run_sections) == 0:
            return None
        event_section = df_event_definition['section_id'].to_numpy(np.int64)
        at = np.minimum(np.searchsorted(run_sections, event_section), len(run_sections) - 1)
        df_event_definition = df_event_definition[run_sections[at] == event_section]
        if df_event_definition.empty:
            return None
        return self._build_from_runs(self.hazard, *self.hazard_runs, df_event_definition, self.confluence_areaperils)

    def _build_footprint(self, df_hazard_case, df_event_definition, confluences=None):
        """Build the interpolated footprint from hazard case and event definition DataFrames.

        Args:
            df_hazard_case: (pd.DataFrame) hazard case data with section_id, areaperil_id, return_period, intensity,
                and optionally probability (float) for stochastic hazard. When probability is absent, all rows are
                treated as deterministic (probability=1). Several rows per (section_id, areaperil_id, return_period)
                form a discrete distribution of intensity; the rp_from and rp_to brackets may hold different
                numbers of them, with different probabilities (see dynamic_footprint.interpolate_brackets).
                Rows sorted by section_id, return_period, areaperil_id, intensity, as the hazard case is at
                load, are used as they are; any other order is sorted first.
            df_event_definition: (pd.DataFrame) event definition with section_id, rp_from, rp_to, interpolation
            confluences: (np.ndarray or None) sorted areaperil_ids lying in more than one section of the
                hazard case, as recorded at load; worked out from df_hazard_case when None.

        Returns: (np.array[EventDynamic]) the interpolated footprint, or None if empty; see _build_from_runs.
        """
        hazard = {column: df_hazard_case[column].to_numpy() for column in df_hazard_case.columns}
        if not is_sorted(hazard['section_id'].astype(np.int64), hazard['return_period'].astype(np.int64),
                         hazard['areaperil_id'].astype(np.uint64), hazard['intensity'].astype(np.float64)):
            hazard = {column: values[np.lexsort((hazard['intensity'], hazard['areaperil_id'], hazard['return_period'],
                                                 hazard['section_id']))]
                      for column, values in hazard.items()}
        run_sections, run_return_periods, run_offsets = hazard_case_runs(hazard['section_id'], hazard['return_period'])
        if confluences is None:
            confluences = confluence_areaperils(hazard['areaperil_id'], run_sections, run_offsets)
        return self._build_from_runs(hazard, run_sections, run_return_periods, run_offsets, df_event_definition, confluences)

    def _build_from_runs(self, hazard, run_sections, run_return_periods, run_offsets, df_event_definition, confluences):
        """Build the interpolated footprint of an event from the hazard case's (section, return period) runs.

        Only the rows of each section's rp_from and rp_to are read (dynamic_footprint.bracket_rows),
        which is what makes a memory-mapped hazard case cheap per event: a section holds every
        return period of the model, an event reads two of them.

        A return period bracket that the hazard case does not cover for an areaperil is read as
        intensity 0, so the intensity interpolates from or toward zero rather than being dropped.

        An areaperil lying in several sections of the event is then merged into one distribution
        by the section_merge option (see dynamic_footprint.merge_sections).

        Args:
            hazard (dict): the hazard case columns, sorted by section_id, return_period, areaperil_id,
                intensity; probability is optional, its absence meaning a probability of 1.
            run_sections (np.ndarray[int64]): see hazard_case_runs.
            run_return_periods (np.ndarray[int64]): see hazard_case_runs.
            run_offsets (np.ndarray[int64]): see hazard_case_runs.
            df_event_definition (pd.DataFrame): the event definition rows of a single event.
            confluences (np.ndarray): sorted areaperil_ids lying in more than one section of the hazard case.

        Returns: (np.array[EventDynamic]) the interpolated footprint, or None if empty. Each
            areaperil's rows are together, largest intensity first.
        """
        # one row per section for the event being built, in section order; a section given twice with
        # different brackets has no single meaning
        df_event_sections = df_event_definition.drop_duplicates(
            ['section_id', 'rp_from', 'rp_to', 'interpolation']).sort_values('section_id')
        event_id = df_event_sections['event_id'].iloc[0] if 'event_id' in df_event_sections else ''
        repeated = df_event_sections['section_id'].duplicated()
        if repeated.any():
            raise OasisFootPrintError(
                f"event {event_id} defines "
                f"section(s) {sorted(df_event_sections.loc[repeated, 'section_id'].unique().tolist())} more than once, "
                f"with different rp_from, rp_to or interpolation")
        event_section = df_event_sections['section_id'].to_numpy(np.int64)
        if len(event_section) == 0 or len(run_sections) == 0:
            return None
        rp_to = df_event_sections['rp_to'].to_numpy(np.int64)
        interpolation = df_event_sections['interpolation'].to_numpy(np.float64)

        # the rows at each section's rp_from and at its rp_to are the two brackets, each in the
        # hazard case's order within a run: areaperil, intensity
        from_rows, from_event_i, to_rows, to_event_i = bracket_rows(
            run_sections, run_return_periods, run_offsets, event_section, df_event_sections['rp_from'].to_numpy(np.int64),
            rp_to)
        if len(from_rows) == 0 and len(to_rows) == 0:
            return None

        def bracket(rows, event_i):
            probability = (np.asarray(hazard['probability'][rows], np.float64) if 'probability' in hazard
                           else np.ones(len(rows)))
            return (event_section[event_i], np.asarray(hazard['areaperil_id'][rows], np.uint64),
                    np.asarray(hazard['intensity'][rows], np.float64), probability, interpolation[event_i])

        section_id, areaperil_id, intensity, width = interpolate_brackets(*bracket(from_rows, from_event_i),
                                                                          *bracket(to_rows, to_event_i))
        probability = width / LEVEL_SCALE
        return_period = rp_to[np.searchsorted(event_section, section_id)]

        # areaperils lying in several sections are merged; intensities stay unfloored until then, as a
        # sum of floors would lose up to a unit per section
        if len(confluences):
            at = np.minimum(np.searchsorted(confluences, areaperil_id), len(confluences) - 1)
            merged = confluences[at] == areaperil_id
            if merged.any():
                order = np.flatnonzero(merged)
                order = order[np.lexsort((intensity[order], section_id[order], areaperil_id[order]))]
                # the merge re-derives each section's levels from the exact integer widths
                merged_rows = merge_sections(areaperil_id[order], section_id[order], intensity[order], width[order],
                                             return_period[order], SECTION_MERGE_MODES[self.section_merge])
                kept = ~merged
                areaperil_id, intensity, probability, return_period = (
                    np.concatenate((column[kept], merged_column))
                    for column, merged_column in zip((areaperil_id, intensity, probability, return_period), merged_rows))

        # the hazard case is in the int32 range, but an extrapolating weight or a sum of sections can
        # leave it, and the cast in collapse would wrap silently
        int32 = np.iinfo(np.int32)
        out_of_range = ~np.isfinite(intensity) | (intensity < int32.min) | (intensity >= int32.max + 1.0)
        if out_of_range.any():
            raise OasisFootPrintError(
                f"event {event_id}: {int(out_of_range.sum())} interpolated or merged intensity(ies) outside the int32 "
                f"range, e.g. {intensity[out_of_range][0]} at areaperil_id {areaperil_id[out_of_range][0]}; check the "
                f"event's interpolation weights and the section merge ({self.section_merge})")
        areaperil_id, intensity, probability, return_period = collapse(areaperil_id, intensity, probability, return_period)
        footprint = np.empty(len(areaperil_id), dtype=EventDynamic)
        footprint['areaperil_id'] = areaperil_id
        footprint['intensity_bin_id'] = 0
        footprint['intensity'] = intensity
        footprint['probability'] = probability
        footprint['return_period'] = return_period
        return footprint


SECTION_MERGE_MODES = {
    'max': MERGE_MAX,
    'max_independent': MERGE_MAX_INDEPENDENT,
    'sum': MERGE_SUM,
}


def refuse_rows(filename, df, reason, bad):
    """Raise an OasisFootPrintError counting the rows of `df` flagged by `bad`, with the first as an example."""
    example = df.loc[bad].iloc[0].to_dict()
    raise OasisFootPrintError(f"{filename}: {int(bad.sum())} row(s) with {reason}, e.g. {example}")


def not_whole_numbers(values):
    """Flag the values that are missing or not whole numbers; return periods are int32 from the footprint on."""
    values = values.to_numpy(np.float64)
    return ~np.isfinite(values) | (values != np.floor(values))


def validate_event_definition(df_event_definition):
    """Refuse event definition values the footprint build cannot use.

    rp_from and rp_to are matched against the hazard case's return periods, so they must be whole
    numbers; interpolation must be finite, as a NaN weight would make every intensity of the
    section NaN. A weight outside [0, 1] extrapolates and is allowed.
    """
    for rp_col in ('rp_from', 'rp_to'):
        bad = not_whole_numbers(df_event_definition[rp_col])
        if bad.any():
            refuse_rows(event_defintion_filename, df_event_definition, f"an {rp_col} that is missing or not a whole number", bad)
    bad = ~np.isfinite(df_event_definition['interpolation'].to_numpy(np.float64))
    if bad.any():
        refuse_rows(event_defintion_filename, df_event_definition, "an interpolation that is missing or not finite", bad)


def validate_hazard_case(df_hazard_case):
    """Refuse hazard case values the footprint build cannot represent, once, at load.

    Return periods must be whole numbers, as they are int32 from the footprint on. Intensities are
    written as int32 after flooring, so they must be finite and in range; each (section, areaperil,
    return period) distribution needs non-negative probabilities with a positive total, as they are
    normalised per distribution.

    The rows must be in sort_hazard_case's order, which puts each distribution's rows together.
    """
    def refuse(reason, bad):
        refuse_rows(hazard_case_filename, df_hazard_case, reason, bad)

    bad = not_whole_numbers(df_hazard_case['return_period'])
    if bad.any():
        refuse("a return_period that is missing or not a whole number", bad)
    intensity = df_hazard_case['intensity'].to_numpy(np.float64)
    int32 = np.iinfo(np.int32)
    bad = ~np.isfinite(intensity) | (intensity < int32.min) | (intensity > int32.max)
    if bad.any():
        refuse("an intensity that is not finite or outside the int32 range", bad)
    if 'probability' in df_hazard_case.columns:
        probability = df_hazard_case['probability'].to_numpy(np.float64)
        bad = ~np.isfinite(probability) | (probability < 0)
        if bad.any():
            refuse("a probability that is not finite or negative", bad)
        bad = empty_distributions(df_hazard_case['section_id'].to_numpy(np.int64),
                                  df_hazard_case['return_period'].to_numpy(np.int64),
                                  df_hazard_case['areaperil_id'].to_numpy(), probability)
        if bad.any():
            refuse("probabilities adding up to 0 for their (section_id, areaperil_id, return_period)", bad)


def sort_hazard_case(df_hazard_case):
    """The hazard case in the order the footprint build reads it, so that no event has to sort it again.

    By section_id then return_period: the rows of a (section, return period) are one run (see
    hazard_case_runs), and an event reads only the runs of its sections' two brackets. Within a run
    by areaperil_id, intensity, the order interpolate_brackets walks a bracket in.

    Data already in this order is returned as is: checking costs a fraction of sorting. So is data whose
    sections are each in order but not in section order, as a filtered dataset read gives a hazard case
    sorted on disk (partitions listed by directory name: section_id=10 before section_id=2): only
    whole sections are moved, at a small fraction of the cost of the full sort.
    """
    columns = ['section_id', 'return_period', 'areaperil_id', 'intensity']
    if all(df_hazard_case[column].dtype.kind in 'iuf' for column in columns):
        values = [df_hazard_case[column].to_numpy() for column in columns]
        if is_sorted(*values):
            return df_hazard_case
        if sorted_within_sections(*values):
            # a section split over several blocks of rows may still be out of order once joined up
            df_sections = in_section_order(df_hazard_case)
            if is_sorted(*(df_sections[column].to_numpy() for column in columns)):
                return df_sections
    return df_hazard_case.sort_values(columns, kind='stable')


def in_section_order(df_hazard_case):
    """``df_hazard_case`` with whole sections moved into section order, the rows of each kept in theirs."""
    section_id = df_hazard_case['section_id'].to_numpy()
    if len(section_id) > 1 and (section_id[1:] < section_id[:-1]).any():
        return df_hazard_case.iloc[np.argsort(section_id, kind='stable')]
    return df_hazard_case


def hazard_case_runs(section_id, return_period, start=0):
    """Index a hazard case sorted by sort_hazard_case by its runs of one (section, return period).

    Args:
        section_id (np.ndarray): each row's section.
        return_period (np.ndarray): each row's return period.
        start (int): the row these rows start at in the whole hazard case, for a part of it.

    Returns:
        tuple: the section and the return period of each run (int64), and the first row of each run
            followed by the end of the last one (int64), as dynamic_footprint.bracket_rows reads them.
    """
    section_id = np.asarray(section_id, np.int64)
    return_period = np.asarray(return_period, np.int64)
    if len(section_id) == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.array([start], np.int64)
    starts = np.concatenate(([0], np.flatnonzero((np.diff(section_id) != 0) | (np.diff(return_period) != 0)) + 1))
    return section_id[starts], return_period[starts], np.append(starts, len(section_id)).astype(np.int64) + start


def shared_columns(name, df, columns):
    """The columns of ``df`` save_shared saves, or None, with a warning, if a required one is missing or one is not numeric.

    Args:
        name (str): the table, for the warning
        df (pd.DataFrame): the table
        columns (tuple[list, list]): the required and the optional columns, as SHARED_HAZARD_CASE_COLUMNS
    """
    required, optional = columns
    missing = [column for column in required if column not in df.columns]
    present = required + [column for column in optional if column in df.columns]
    not_numeric = [column for column in present if column in df.columns and df[column].dtype.kind not in 'biuf']
    if missing or not_numeric:
        logger.warning(f"dynamic footprint not shared between processes, each process reads the model data: "
                       f"{name} column(s) missing {missing}, not numeric {not_numeric}")
        return None
    return present


class NpyAppender:
    """A one-dimensional .npy file written a part at a time, its length set in its header when closed.

    numpy pads a header to a multiple of 64 bytes, so a vector's header has the same size whatever
    its length: the one written for length 0 at open is rewritten in place at close.
    """

    def __init__(self, path, dtype):
        self.dtype = np.dtype(dtype)
        self.n = 0
        self.file = open(path, 'wb')
        self.header_size = self._write_header()

    def _write_header(self):
        """Write the header for the current length at the start of the file and return its size."""
        self.file.seek(0)
        np.lib.format.write_array_header_1_0(
            self.file, {'descr': np.lib.format.dtype_to_descr(self.dtype), 'fortran_order': False, 'shape': (self.n,)})
        return self.file.tell()

    def append(self, values):
        np.ascontiguousarray(values, dtype=self.dtype).tofile(self.file)
        self.n += len(values)

    def close(self):
        header_size = self._write_header()
        self.file.close()
        if header_size != self.header_size:
            raise OasisFootPrintError(message=f"{self.file.name}: the .npy header of {self.n} rows takes {header_size} "
                                      f"bytes, not the {self.header_size} reserved for it")


class HazardCaseSink:
    """Collect the hazard case from parts holding whole sections, each sorted, in section order.

    Gathers what the footprint build needs besides the columns: the (section, return period) runs
    (hazard_case_runs) and the areaperils lying in several sections. A subclass keeps the columns,
    in memory or in files. ``columns`` and each column's dtype are set by the first part; a later
    part is cast to that dtype, and refused where the cast would lose values.
    """

    def __init__(self):
        self.columns = None
        self.dtypes = {}
        self.n_rows = 0
        self._run_sections = []
        self._run_return_periods = []
        self._run_starts = []
        self._section_areaperils = []

    def _select_columns(self, df_hazard_case):
        """The columns to keep, or None to refuse them; the required ones and the optional ones present."""
        required, optional = SHARED_HAZARD_CASE_COLUMNS
        return required + [column for column in optional if column in df_hazard_case.columns]

    def _open(self):
        """Called once the columns and their dtypes are known."""

    def _append(self, column, values):
        raise NotImplementedError()

    def write(self, df_hazard_case):
        """Append a part; False if its columns are refused."""
        if self.columns is None:
            self.columns = self._select_columns(df_hazard_case)
            if self.columns is None:
                return False
            self.dtypes = {column: df_hazard_case[column].dtype for column in self.columns}
            self._open()
        for column in self.columns:
            values = df_hazard_case[column].to_numpy()
            if values.dtype != self.dtypes[column]:
                if not np.can_cast(values.dtype, self.dtypes[column], 'safe'):
                    raise OasisFootPrintError(
                        message=f"{hazard_case_filename}: column {column} is {self.dtypes[column]} in some sections and "
                        f"{values.dtype} in others; it must have one type")
                values = values.astype(self.dtypes[column])
            self._append(column, values)
        # a part holds whole sections, so no run spans two parts
        sections, return_periods, offsets = hazard_case_runs(df_hazard_case['section_id'].to_numpy(),
                                                             df_hazard_case['return_period'].to_numpy())
        self._run_sections.append(sections)
        self._run_return_periods.append(return_periods)
        self._run_starts.append(offsets[:-1] + self.n_rows)
        # each section's areaperils once: those listed more than once lie in several sections
        self._section_areaperils.append(
            section_areaperils(sections, offsets, df_hazard_case['areaperil_id'].to_numpy()).astype(np.uint64))
        self.n_rows += len(df_hazard_case)
        return True

    def close(self):
        """Set ``run_sections``, ``run_return_periods``, ``run_offsets`` and ``confluence_areaperils``."""
        self.run_sections = np.concatenate(self._run_sections) if self._run_sections else np.empty(0, np.int64)
        self.run_return_periods = (np.concatenate(self._run_return_periods) if self._run_return_periods
                                   else np.empty(0, np.int64))
        self.run_offsets = np.concatenate(self._run_starts + [[self.n_rows]]).astype(np.int64)
        areaperils, counts = np.unique(np.concatenate(self._section_areaperils + [np.empty(0, np.uint64)]),
                                       return_counts=True)
        self.confluence_areaperils = areaperils[counts > 1]


class HazardCaseArrays(HazardCaseSink):
    """The hazard case in memory, as ``hazard``: one numpy array per column."""

    def _open(self):
        self._parts = {column: [] for column in self.columns}

    def _append(self, column, values):
        self._parts[column].append(values)

    def close(self):
        super().close()
        # a column at a time, so that the parts and the whole are held together for one column only
        self.hazard = {}
        for column in self.columns:
            self.hazard[column] = np.concatenate(self._parts.pop(column))


class SharedHazardCaseWriter(HazardCaseSink):
    """The hazard case as the .npy files ``_load_shared`` memory-maps, written a part at a time."""

    def __init__(self, shared_dir):
        super().__init__()
        self.shared_dir = shared_dir
        self.appenders = {}

    def _select_columns(self, df_hazard_case):
        return shared_columns('hazard_case', df_hazard_case, SHARED_HAZARD_CASE_COLUMNS)

    def _open(self):
        self.appenders = {column: NpyAppender(os.path.join(self.shared_dir, f'hazard_case.{column}.npy'), self.dtypes[column])
                          for column in self.columns}

    def _append(self, column, values):
        self.appenders[column].append(values)

    def close(self):
        super().close()
        for appender in self.appenders.values():
            appender.close()
        np.save(os.path.join(self.shared_dir, 'hazard_case_run_sections.npy'), self.run_sections)
        np.save(os.path.join(self.shared_dir, 'hazard_case_run_return_periods.npy'), self.run_return_periods)
        np.save(os.path.join(self.shared_dir, 'hazard_case_run_offsets.npy'), self.run_offsets)
        np.save(os.path.join(self.shared_dir, 'confluence_areaperils.npy'), self.confluence_areaperils)


def confluence_areaperils(areaperil_id, run_sections, run_offsets):
    """The areaperil_ids lying in more than one section of the hazard case, sorted.

    Only those can need a section merge; with none, the merge is skipped. ``run_sections`` and
    ``run_offsets`` are the hazard case's hazard_case_runs, offsets starting at row 0.
    """
    areaperils, counts = np.unique(section_areaperils(run_sections, run_offsets, areaperil_id).astype(np.uint64),
                                   return_counts=True)
    return areaperils[counts > 1]


if __name__ == "__main__":
    import doctest
    doctest.testmod()
