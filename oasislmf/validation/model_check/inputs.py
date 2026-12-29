__all__ = [
    'load_portfolio',
    'check_keys',
    'check_items',
    'check_items_against_model',
    'check_amplifications',
    'check_lookup_dicts',
]

import inspect
import json
import os

import numpy as np
import pandas as pd

try:
    import geopandas as gpd
except ImportError:
    gpd = None

from ...lookup.builtin import Lookup, load_sorted_lookup
from ...pytools.common.data import areaperil_int, null_index, vulnerability_dtype
from ...pytools.common.input_files import KEYS_DTYPE, read_amplifications, read_coverages
from ...pytools.getmodel.vulnerability import vulnerability_dataset
from ...pytools.gulmc.items import read_items
from ...utils.status import OASIS_KEYS_STATUS
from .report import INFO, WARNING
from .settings import peril_group_members, supported_perils

ID_COLUMN_CHECKS = ('vulnerability_id', 'area_peril_id', 'areaperil_id', 'amplification_id')
# the parameters build_merge takes itself, with their defaults; it passes any others on to the pandas reader
MERGE_STEP_PARAMS = {name: param.default for name, param in inspect.signature(Lookup.build_merge).parameters.items()
                     if name != 'self' and param.kind is param.POSITIONAL_OR_KEYWORD}
EXPECTED_KEYS_STATUSES = (OASIS_KEYS_STATUS['notmodelled']['id'], OASIS_KEYS_STATUS['notatrisk']['id'])


def _read_keys_bin(path):
    return pd.DataFrame(np.fromfile(path, dtype=KEYS_DTYPE))


def _read_keys_file(input_dir, name):
    """Read a keys file written as parquet, csv or, as gulmc reads it, ``KEYS_DTYPE`` binary rows; None if there is none."""
    for ext, reader in (('parquet', pd.read_parquet), ('csv', pd.read_csv), ('bin', _read_keys_bin)):
        path = os.path.join(input_dir, f'{name}.{ext}')
        if os.path.exists(path):
            return reader(path)
    return None


def load_portfolio(report, input_dir):
    """Load the generated keys, keys errors, items and coverages from ``input_dir``.

    Reports:
        ``inputs.exists``: items or coverages are missing or unreadable (error).

    Args:
        report (CheckReport): report the findings are added to.
        input_dir (str): the run's ``input/`` directory.

    Returns:
        dict: ``keys``, ``keys_errors``, ``items`` and ``coverages``; each is None if not available.
    """
    portfolio = {
        'keys': _read_keys_file(input_dir, 'keys'),
        'keys_errors': _read_keys_file(input_dir, 'keys-errors'),
        'items': None,
        'coverages': None,
    }
    try:
        items = np.array(read_items(input_dir))
        coverages = np.asarray(read_coverages(input_dir))
        portfolio['items'], portfolio['coverages'] = items, coverages
    except (FileNotFoundError, RuntimeError) as e:
        report.error('inputs.exists', str(e))
    return portfolio


def _report_keys_errors(report, check, level, keys_errors, message):
    """Report keys errors rows grouped by peril and status, with their most common messages."""
    if not len(keys_errors):
        report.ok(check)
        return
    examples = []
    if {'PerilID', 'Status'}.issubset(keys_errors.columns):
        status = keys_errors.groupby(['PerilID', 'Status'], dropna=False).size()
        examples += [f'{"no peril" if pd.isna(p) else p} {s}: {n}' for (p, s), n in status.items()]
    if 'Message' in keys_errors:
        examples += [f'"{m}": {n}' for m, n in keys_errors['Message'].value_counts().head(5).items()]
    report.add(level, check, f'{len(keys_errors)} {message}', examples, count=len(keys_errors), examples_total=len(examples))


def check_keys(report, keys, keys_errors, model_settings):
    """Check the generated keys and keys errors.

    Reports:
        ``keys.lookup_failures``: rows that failed the lookup and are excluded from the run, grouped by peril and status (warning).
        ``keys.not_modelled``: rows the lookup marked ``notmodelled`` or ``notatrisk``, such as perils in LocPerilsCovered the
        model does not cover; expected exclusions rather than failures (info).
        ``keys.areaperil_range``: ``AreaPerilID`` outside the ``OASIS_AREAPERIL_TYPE`` range (error).
        ``keys.vulnerability_range``: ``VulnerabilityID`` < 1 (error).
        ``keys.supported_perils``: perils not in ``lookup_settings.supported_perils``. With correlation settings, an error
        for any peril not listed by its own code, as the run drops its items; otherwise a warning for any peril not listed
        directly or through a peril group.

    Args:
        report (CheckReport): report the findings are added to.
        keys (pd.DataFrame | None): the generated keys.
        keys_errors (pd.DataFrame | None): the generated keys errors.
        model_settings (dict): the model settings file contents.
    """
    if keys_errors is None:
        keys_errors = pd.DataFrame(columns=['PerilID', 'Status', 'Message'])
    expected = keys_errors['Status'].isin(EXPECTED_KEYS_STATUSES) if 'Status' in keys_errors else np.zeros(len(keys_errors), dtype=bool)
    _report_keys_errors(report, 'keys.lookup_failures', WARNING, keys_errors[~expected],
                        'location/peril/coverage rows failed the lookup; they are excluded from the run')
    _report_keys_errors(report, 'keys.not_modelled', INFO, keys_errors[expected],
                        'rows the lookup marked not modelled or not at risk, e.g. perils in LocPerilsCovered the model does not cover; '
                        'these are expected exclusions, not failures')
    if keys is None or not len(keys) or not {'AreaPerilID', 'VulnerabilityID'}.issubset(keys.columns):
        return

    max_ap = np.iinfo(areaperil_int).max
    report.missing('keys.areaperil_range', f'AreaPerilID outside 1..{max_ap} (OASIS_AREAPERIL_TYPE={areaperil_int}); items.bin truncates it',
                   keys.loc[(keys['AreaPerilID'] < 1) | (keys['AreaPerilID'] > max_ap), 'AreaPerilID'].unique().tolist())
    report.missing('keys.vulnerability_range', 'VulnerabilityID must be positive',
                   keys.loc[keys['VulnerabilityID'] < 1, 'VulnerabilityID'].unique().tolist())

    listed = {p['id'] for p in model_settings.get('lookup_settings', {}).get('supported_perils', [])}
    if not listed:
        return
    key_perils = set(keys['PerilID'].unique())
    if model_settings.get('model_settings', {}).get('correlation_settings') or model_settings.get('correlation_settings'):
        # get_gul_input_items joins the items to supported_perils on the peril code as listed, without expanding peril groups
        report.missing('keys.supported_perils', 'keys contain perils not listed by their own code in lookup_settings.supported_perils; '
                       'with correlation_settings the run keeps only the items of a listed peril (a peril group does not cover its '
                       'perils), so these items are silently dropped', key_perils - listed)
    else:
        report.missing('keys.supported_perils', 'keys contain perils not in lookup_settings.supported_perils',
                       key_perils - supported_perils(model_settings), level=WARNING)


def check_items(report, items, coverages):
    """Check items against the coverages, and the coverages' TIV.

    Reports:
        ``items.coverage_range``: ``coverage_id`` outside the coverages file (error).
        ``items.areaperil_zero``: items with areaperil 0, which give zero loss (error).
        ``coverages.tiv``: coverages with TIV <= 0 (warning).

    Args:
        report (CheckReport): report the findings are added to.
        items (np.ndarray | None): the items.
        coverages (np.ndarray | None): TIV per coverage.
    """
    if items is None or not len(items):
        return
    report.missing('items.coverage_range', f'coverage_id outside 1..{len(coverages)} (out-of-bounds write in gulmc)',
                   np.unique(items['coverage_id'][(items['coverage_id'] < 1) | (items['coverage_id'] > len(coverages))]).tolist())
    report.missing('items.areaperil_zero', 'items with areaperil_id 0 are never mapped (silent zero loss)',
                   items['item_id'][items['areaperil_id'] == 0].tolist())
    report.missing('coverages.tiv', 'coverages with TIV <= 0 produce zero loss', (np.flatnonzero(coverages <= 0) + 1).tolist(), level=WARNING)


def check_items_against_model(report, items, coverages, vuln, agg_map, footprint, cond_ids=()):
    """Check items against the vulnerability and footprint data gulmc reads.

    Reports:
        ``items.vulnerability_exists``: item vulnerability ids in no vulnerability, aggregate or conditional file, so the run raises
        (error).
        ``items.vulnerability_placeholder``: items with vulnerability id -1, which generation gives the items of a model with a
        ground-up binary of its own. ``get_vulns`` also marks a function it did not find with -1, so unless the vulnerability file is
        parquet the run does not raise, and gives them an empty function (error).
        ``items.hit_by_events``: items whose areaperil no checked event hits; error if none are hit, warning otherwise.

    Args:
        report (CheckReport): report the findings are added to.
        items (np.ndarray | None): the items.
        coverages (np.ndarray | None): TIV per coverage.
        vuln (VulnerabilityData | None): the loaded vulnerability data.
        agg_map (dict): aggregate id -> sub-vulnerability ids.
        footprint (FootprintSummary | None): result of ``scan_footprint``.
        cond_ids (array-like): conditional vulnerability ids.
    """
    if items is None or not len(items):
        return

    if vuln is not None:
        item_vulns = np.unique(items['vulnerability_id'])
        known = np.union1d(np.union1d(vuln.available_ids, np.array(sorted(agg_map), dtype=vulnerability_dtype['vulnerability_id'])), cond_ids)
        missing = np.setdiff1d(item_vulns, known)
        placeholder = (missing == null_index) & (vuln.source != vulnerability_dataset)
        report.missing('items.vulnerability_exists', f'item vulnerability ids missing from {vuln.source} (the run raises)',
                       missing[~placeholder].tolist())
        if placeholder.any():
            report.error('items.vulnerability_placeholder', f'items have vulnerability_id {null_index}, the placeholder for a model with its '
                         'own ground-up binary, which gulmc and gulpy run with an empty vulnerability function',
                         count=int((items['vulnerability_id'] == null_index).sum()))

    if footprint is not None and footprint.hit_areaperils is not None and footprint.events_checked:
        not_hit = ~np.isin(items['areaperil_id'], footprint.hit_areaperils)
        if not_hit.all():
            if footprint.sampled:
                report.warning('items.hit_by_events', f'no item areaperil is hit by any of the {footprint.events_checked} sampled events '
                               '(--check-max-events 0 checks every event)')
            else:
                report.error('items.hit_by_events', 'no item areaperil is hit by any checked event: every loss will be zero')
        elif not_hit.any():
            valid_cov = (items['coverage_id'] >= 1) & (items['coverage_id'] <= len(coverages))
            tiv = coverages[items['coverage_id'][valid_cov] - 1]
            unhit_tiv = coverages[items['coverage_id'][valid_cov & not_hit] - 1].sum()
            unhit_areaperils = np.unique(items['areaperil_id'][not_hit]).tolist()
            report.warning('items.hit_by_events',
                           f'{int(not_hit.sum())} of {len(items)} items ({unhit_tiv / max(tiv.sum(), 1e-12):.1%} of item TIV) '
                           f'are not hit by any of the {footprint.events_checked} checked events; '
                           f'they are on these {len(unhit_areaperils)} areaperil ids',
                           unhit_areaperils, count=int(not_hit.sum()), examples_total=len(unhit_areaperils))
        else:
            report.ok('items.hit_by_events')


def check_amplifications(report, input_dir, lossfactor_amp_ids, analysis_settings):
    """Check the amplifications file against the model's loss factors when post loss amplification is on.

    Reports:
        ``amplifications.uniform_factor``: pla applies ``pla_uniform_factor`` to every loss instead, so neither file is used (info).
        ``amplifications.exists``: pla is enabled but no ``amplifications.bin`` was generated (error).
        ``amplifications.format``: ``amplifications.bin`` cannot be read (error).
        ``amplifications.lossfactors``: pla is enabled but the model has no ``lossfactors.bin`` (error), or amplification
        ids are missing from it, so a factor of 1.0 is applied (warning).

    Args:
        report (CheckReport): report the findings are added to.
        input_dir (str): the run's ``input/`` directory.
        lossfactor_amp_ids (np.ndarray | None): amplification ids in ``lossfactors.bin``.
        analysis_settings (dict): the merged analysis settings, holding ``pla`` and ``pla_uniform_factor``.
    """
    pla_enabled = bool(analysis_settings.get('pla'))
    uniform_factor = analysis_settings.get('pla_uniform_factor', 0)
    if pla_enabled and uniform_factor > 0:
        # plapy -F reads neither file (see pla.manager.run)
        report.info('amplifications.uniform_factor', f'pla applies pla_uniform_factor {uniform_factor} to every loss; '
                    'amplifications.bin and lossfactors.bin are not used')
        return
    amp_fp = os.path.join(input_dir, 'amplifications.bin')
    if not os.path.exists(amp_fp):
        if pla_enabled:
            report.error('amplifications.exists', 'pla is enabled in analysis settings but no amplifications.bin was generated '
                         '(keys have no AmplificationID?)')
        return
    try:
        amps = read_amplifications(input_dir)
    except ValueError as e:
        report.error('amplifications.format', str(e))
        return
    if not pla_enabled:
        return
    if lossfactor_amp_ids is None:
        report.error('amplifications.lossfactors', 'pla is enabled but the model has no lossfactors.bin')
        return
    used = np.unique(amps[amps > 0])
    report.missing('amplifications.lossfactors', 'amplification ids never appear in lossfactors.bin (factor 1.0 applied silently)',
                   np.setdiff1d(used, lossfactor_amp_ids).tolist(), level=WARNING)


def _resolve_lookup_path(lookup_config, config_dir, file_path):
    """Resolve a lookup step file path as the built-in lookup does: placeholders and relative paths use ``keys_data_path``."""
    keys_data_path = os.path.join(config_dir, lookup_config.get('keys_data_path', ''))
    path = file_path.replace('%%KEYS_DATA_PATH%%', keys_data_path)
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(keys_data_path, path))


def _lookup_dict_files(lookup_config, config_dir):
    for step_name, step in lookup_config.get('step_definition', {}).items():
        params = step.get('parameters', {})
        if 'file_path' not in params:
            continue
        id_columns = params.get('id_columns', [])
        id_columns = [c.lower() for c in ([id_columns] if isinstance(id_columns, str) else id_columns)]
        if not any(c in ID_COLUMN_CHECKS for c in id_columns):
            continue
        yield step_name, step.get('type'), params, _resolve_lookup_path(lookup_config, config_dir, params['file_path']), id_columns


def _read_lookup_id_columns(step_type, params, path, id_columns):
    """Read a lookup step's id columns with the reader and options the step itself uses.

    ``rtree`` reads with ``geopandas.read_<file_type>`` and ``file_read_params``. ``sorted_lookup`` loads its directory of
    arrays as the step does. Other steps (``merge``) read with ``pandas.read_<file_type>``, ``read_csv`` when the step
    gives no ``file_type`` or pandas has no such reader, passing on the parameters ``build_merge`` does not take itself.

    Returns:
        dict: lower-cased id column -> its non-null values, for each of ``id_columns`` the file has.
    """
    if step_type == 'sorted_lookup':
        _, values, _ = load_sorted_lookup(path, params.get('value_columns'))
        columns = {name.lower(): array for name, array in values.items()}
        return {col: pd.Series(pd.unique(columns[col])).dropna() for col in id_columns if col in columns}
    if step_type == 'rtree' and gpd is not None and hasattr(gpd, f'read_{params.get("file_type")}'):
        read_params = params.get('file_read_params') or params.get('area_peril_read_params') or {}
        df = getattr(gpd, f'read_{params["file_type"]}')(path, **read_params)
    else:
        file_type = params.get('file_type', MERGE_STEP_PARAMS['file_type'])
        read_params = {} if step_type == 'rtree' else {k: v for k, v in params.items() if k not in MERGE_STEP_PARAMS}
        reader = getattr(pd, f'read_{file_type}', None)
        df = (reader if callable(reader) else pd.read_csv)(path, **read_params)
    df.columns = df.columns.str.lower()
    return {col: df[col].dropna() for col in id_columns if col in df.columns}


def _check_interval_to_index(report, step_name, params, lookup_config, config_dir):
    sorted_array = params.get('sorted_array')
    if isinstance(sorted_array, str):
        path = _resolve_lookup_path(lookup_config, config_dir, sorted_array)
        if not os.path.exists(path):
            report.error(f'lookup.{step_name}.exists', f'sorted_array file not found: {path}')
            return
        try:
            with open(path) as f:
                values = np.array([float(v) for v in f if v.strip()])
        except ValueError as e:
            report.error(f'lookup.{step_name}.read', f'{os.path.basename(path)} is not one number per line: {e}')
            return
    elif isinstance(sorted_array, list):
        values = np.asarray(sorted_array, dtype=float)
    else:
        return
    descending = np.flatnonzero(np.diff(values) < 0)
    report.missing(f'lookup.{step_name}.sorted_array',
                   'sorted_array is not in ascending order; np.searchsorted then silently maps values to the wrong interval index',
                   [f'position {i + 1}: {values[i]} > {values[i + 1]}' for i in descending])


def _check_split_loc_perils_covered(report, step_name, params, model_settings):
    """Compare ``model_perils_covered`` with ``supported_perils``, which may list peril groups.

    The step expands each location's peril groups into their perils before keeping those in ``model_perils_covered``, so a
    supported group is dropped only when none of its perils is covered, and a covered peril is supported through any
    supported group that contains it.
    """
    covered = params.get('model_perils_covered')
    supported = {p['id'] for p in (model_settings or {}).get('lookup_settings', {}).get('supported_perils', [])}
    if not covered or not supported:
        return
    covered = {covered} if isinstance(covered, str) else set(covered)
    members = peril_group_members()
    report.missing(f'lookup.{step_name}.supported_perils', 'model_perils_covered keeps perils that are not in lookup_settings.supported_perils',
                   covered - supported_perils(model_settings, members), level=WARNING)
    report.missing(f'lookup.{step_name}.perils_covered',
                   'supported_perils that model_perils_covered drops; locations never get keys for them',
                   {code for code in supported if not members.get(code, {code}) & covered}, level=WARNING)


def check_lookup_dicts(report, lookup_config_json, vuln_available_ids, agg_ids, lossfactor_amp_ids, cond_ids=(), model_settings=None):
    """Check the built-in lookup steps against the model data.

    Id files are checked for steps with a ``file_path`` and an ``id_columns`` entry the model data can be checked
    against, which in practice means ``merge``, ``rtree`` and ``sorted_lookup``. ``h3`` has no ``id_columns`` and the grid steps compute
    their ids, so their output is covered only by ``check_keys``. Ids <= 0 are not checked: the lookup fails the locations
    that get them, which ``check_keys`` reports. ``interval_to_index`` and ``split_loc_perils_covered`` steps have their
    parameters checked.

    Reports:
        ``lookup.dicts``: no built-in lookup config, so nothing is checked (info).
        ``lookup.<step>.exists``: the step's file is missing (error).
        ``lookup.<step>.read``: the step's file cannot be read with the step's reader and options (error).
        ``lookup.<step>.<column>``: the file lacks a declared id column (error).
        ``lookup.<step>.<column>_integer``: id values that are not whole numbers, which the lookup cannot cast to ``Int64``, so
        it raises when a location maps to one (warning).
        ``lookup.<step>.vulnerability_id``: vulnerability ids missing from the model (warning).
        ``lookup.<step>.areaperil_range``: area peril ids above the ``OASIS_AREAPERIL_TYPE`` range (error).
        ``lookup.<step>.amplification_id``: amplification ids missing from ``lossfactors.bin`` (warning).
        ``lookup.<step>.sorted_array``: an ``interval_to_index`` ``sorted_array`` is not ascending (error).
        ``lookup.<step>.supported_perils``: ``split_loc_perils_covered`` keeps perils the model does not support (warning).
        ``lookup.<step>.perils_covered``: ``split_loc_perils_covered`` drops supported perils (warning).

    Args:
        report (CheckReport): report the findings are added to.
        lookup_config_json (str | None): path to the built-in lookup config.
        vuln_available_ids (np.ndarray | None): ids present in the vulnerability file.
        agg_ids (iterable): aggregate vulnerability ids.
        lossfactor_amp_ids (np.ndarray | None): amplification ids in ``lossfactors.bin``.
        cond_ids (array-like): conditional vulnerability ids.
        model_settings (dict, optional): settings holding ``lookup_settings.supported_perils``.
    """
    if not lookup_config_json or not os.path.exists(lookup_config_json):
        report.info('lookup.dicts', 'no built-in lookup config; lookup dictionaries not checked (generated keys are still checked)')
        return
    with open(lookup_config_json) as f:
        lookup_config = json.load(f)

    config_dir = os.path.dirname(os.path.abspath(lookup_config_json))
    for step_name, step_type, params, path, id_columns in _lookup_dict_files(lookup_config, config_dir):
        check = f'lookup.{step_name}'
        if not os.path.exists(path):
            report.error(f'{check}.exists', f'lookup file not found: {path}')
            continue
        try:
            columns = _read_lookup_id_columns(step_type, params, path, id_columns)
        except Exception as e:
            report.error(f'{check}.read', f'{os.path.basename(path)} could not be read as the {step_type} step reads it: {type(e).__name__}: {e}')
            continue
        for col in id_columns:
            if col not in columns:
                report.error(f'{check}.{col}', f'{os.path.basename(path)} has no {col} column')
                continue
            values = columns[col]
            numeric = pd.to_numeric(values, errors='coerce')
            whole = numeric.notna() & (numeric % 1 == 0)
            report.missing(f'{check}.{col}_integer',
                           f'{os.path.basename(path)} has {col} values that are not whole numbers; Lookup.set_id_columns casts the column to '
                           'Int64, which raises when a location maps to one', values[~whole].astype(str).unique().tolist(), level=WARNING)
            # the lookup turns ids <= 0 into OASIS_UNKNOWN_ID and fails those locations (Lookup.set_id_columns)
            ids = numeric[whole & (numeric > 0)]
            if ids.dtype.kind == 'f':
                ids = ids.astype(np.int64)
            if col == 'vulnerability_id' and vuln_available_ids is not None:
                agg_id_array = np.asarray(sorted(agg_ids), dtype=vulnerability_dtype['vulnerability_id'])
                known = np.union1d(np.union1d(vuln_available_ids, agg_id_array), cond_ids)
                report.missing(f'{check}.vulnerability_id',
                               f'{os.path.basename(path)} maps to vulnerability ids missing from the vulnerability file; '
                               'any location that hits them fails the loss run', np.setdiff1d(ids.unique(), known).tolist(), level=WARNING)
            elif col in ('area_peril_id', 'areaperil_id'):
                max_ap = np.iinfo(areaperil_int).max
                report.missing(f'{check}.areaperil_range', f'{os.path.basename(path)} has area peril ids above {max_ap}; items.bin truncates them',
                               ids[ids > max_ap].unique().tolist())
            elif col == 'amplification_id' and lossfactor_amp_ids is not None:
                report.missing(f'{check}.amplification_id',
                               f'{os.path.basename(path)} has amplification ids that never appear in lossfactors.bin (factor 1.0)',
                               np.setdiff1d(ids.unique(), lossfactor_amp_ids).tolist(), level=WARNING)

    for step_name, step in lookup_config.get('step_definition', {}).items():
        params = step.get('parameters', {})
        if step.get('type') == 'interval_to_index':
            _check_interval_to_index(report, step_name, params, lookup_config, config_dir)
        elif step.get('type') == 'split_loc_perils_covered':
            _check_split_loc_perils_covered(report, step_name, params, model_settings)
