#!/usr/bin/env python

import argparse
import logging
logging.captureWarnings(True)

from oasislmf import __version__ as oasis_version
from oasislmf.pytools.getmodel.common import SECTION_MERGE_DEFAULT, SECTION_MERGE_OPTIONS
from oasislmf.pytools.gulmc import logger, manager
from oasislmf.utils.inputs import str2bool

parser = argparse.ArgumentParser(
    usage='use "%(prog)s --help" for more information',
    formatter_class=argparse.RawTextHelpFormatter  # for multi-line help text
)

# arguments in alphabetical order (lower-case, then upper-case, then long arguments)
parser.add_argument('-a', help='back-allocation rule. Default: 0', default=0, type=int, dest='alloc_rule')
parser.add_argument('-d', help='output the ground up loss (0), the random numbers used for hazard sampling (1), '
                               'the random numbers used for damage sampling (2); 1 and 2 need -a 0. Default: 0',
                    action='store', type=int, dest='debug', default=0)
parser.add_argument('-i', '--file-in', help='filename of input stream (list of events from `eve`).',
                    action='store', type=str, dest='file_in')
parser.add_argument('-o', '--file-out', help='filename of output stream (ground up losses).',
                    action='store', type=str, dest='file_out')
parser.add_argument('-L', help='Loss treshold. Default: 1e-6', default=1e-6,
                    action='store', type=float, dest='loss_threshold')
parser.add_argument('-S', help='Sample size. Default: 0 (required with --create-structures for blended areaperils)',
                    action='store', type=int, dest='sample_size')
parser.add_argument('-V', '--version', action='version', version='{}'.format(oasis_version))
parser.add_argument('--effective-damageability',
                    help='if passed true, the effective damageability is used to draw loss samples instead of full MC. Default: False',
                    action='store_true', dest='effective_damageability', default=False)
parser.add_argument('--ignore-correlation',
                    help='if passed true, damage correlation (peril correlation groups, if defined) is ignored. Default: False',
                    action='store_true', dest='ignore_correlation', default=False)
parser.add_argument('--ignore-haz-correlation',
                    help='if passed true, hazard correlation groups (if defined) are ignored for the generation of correlated samples. Default: False',
                    action='store_true', dest='ignore_haz_correlation', default=False)
parser.add_argument('--ignore-file-type', nargs='*',
                    help='file extensions not to load, e.g. bin to read the csv inputs. Default: set()', default=set())
parser.add_argument('--data-server', help='=Use tcp/sockets for IPC data sharing.',
                    action='store_true', dest='data_server')
parser.add_argument('--logging-level',
                    help='logging level (debug:10, info:20, warning:30, error:40, critical:50). Default: 30',
                    default=30, type=int)
parser.add_argument('--vuln-cache-size', help='Size in MB of the in-memory cache of each event\'s effective damage cdfs. Default: 200',
                    default=200, action='store', type=int, dest='max_cached_vuln_cdf_size_MB')
parser.add_argument('--peril-filter', help='Id of the peril to keep, if empty take all perils',
                    nargs='+', dest='peril_filter')
parser.add_argument('--random-generator',
                    help='random number generator\n'
                         '0: numpy default (MT19937)\n'
                         '1: Latin Hypercube\n'
                         '2: Latin Hypercube on Philox4x32-7 (counter-based, faster)\n'
                         'Default: 2',
                    default=2, type=int, dest='random_generator')
parser.add_argument('--run-dir', help='path to the run directory. Default: "."', default='.')
parser.add_argument('--model-df-engine', help='The engine to use when loading model dataframes',
                    default='oasis_data_manager.df_reader.reader.OasisPandasReader')
parser.add_argument('--dynamic-footprint', type=str2bool, nargs='?', const=True, default=False,
                    help='Apply dynamic footprint logic with intensity adjustments (alone, or with true / false)')
parser.add_argument('--section-merge', default=SECTION_MERGE_DEFAULT, choices=SECTION_MERGE_OPTIONS,
                    help='How a dynamic footprint merges the intensities of an areaperil lying in several '
                         f'sections of one event. Default: {SECTION_MERGE_DEFAULT}')
parser.add_argument('--socket-server', help='Send progress updates to a local socket server with this url',
                    default='False')
parser.add_argument('--analysis-pk', help='Only used by platform to link run to an analysis',
                    default=None)
parser.add_argument('--create-structures',
                    help='Build shared gulmc structures and save as numpy files, then exit without processing events.',
                    action='store_true', default=False)


def main():
    # parse arguments to variables
    # note: the long flag name (e.g., '--opt-one') is used as variable name (i.e, the `dest`).
    # hyphens in the long flag name are parsed to underscores, e.g. '--opt-one' is stored in `opt_one``
    kwargs = vars(parser.parse_args())

    # add handler to gul logger
    ch = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    logging_level = kwargs.get('logging_level')
    logger.setLevel(logging_level)

    if kwargs.pop('create_structures'):
        from oasislmf.pytools.gulmc.structure import create_gulmc_structure
        create_gulmc_structure(
            run_dir=kwargs.get('run_dir', '.'),
            ignore_file_type=set(kwargs.get('ignore_file_type') or []),
            peril_filter=kwargs.get('peril_filter') or [],
            dynamic_footprint=kwargs.get('dynamic_footprint', False),
            model_df_engine=kwargs.get('model_df_engine',
                                       'oasis_data_manager.df_reader.reader.OasisPandasReader'),
            sample_size=kwargs.get('sample_size'),
        )
    else:
        manager.run(**(kwargs | {'sample_size': kwargs['sample_size'] or 0}))


if __name__ == '__main__':
    main()
