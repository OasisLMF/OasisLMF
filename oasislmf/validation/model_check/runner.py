__all__ = [
    'run_model_check',
]

import os
from contextlib import nullcontext

import numpy as np
import pandas as pd

from ...pytools.getmodel.manager import get_conditional_vuln_ids
from ...pytools.gulmc.aggregate import read_aggregate_vulnerability
from .inputs import check_amplifications, check_items, check_items_against_model, check_keys, check_lookup_dicts, load_portfolio
from .model_files import (check_aggregate_vulnerability, check_damage_bins, check_event_files, check_vulnerability, load_vulnerability,
                          read_lossfactor_amplification_ids, scan_footprint)
from .report import ERROR, WARNING
from .settings import check_settings, resolve_run_files

# the model data errors that stop GenerateLossesDir building the gulmc, or modelpy and gulpy, structures. It builds them unless
# model_custom_gulcalc is set, whichever binary the run then uses
STRUCTURE_BUILD_CHECKS = frozenset([
    'damage_bin_dict.exists',
    'footprint.load',
    'footprint.dynamic_engine',
    'vulnerability.exists',
    'vulnerability.format',
    'vulnerability.idx_range',
    'vulnerability.damage_bin_min',
    'vulnerability.damage_bin_header',
    'vulnerability.intensity_bin_min',
    'aggregate_vulnerability.weights',
    'aggregate_vulnerability.sub_ids',
    'items.vulnerability_exists',
])


def _vulnerability_ids_to_load(items, model_storage):
    if items is None:
        return None
    ids = set(np.unique(items['vulnerability_id']).tolist())
    agg = read_aggregate_vulnerability(model_storage)
    if agg is not None:
        ids |= set(agg['vulnerability_id'][np.isin(agg['aggregate_vulnerability_id'], list(ids))].tolist())
    return sorted(ids)


def _intensity_bins_hit_by_function(items, footprint, model_storage, other_ids=()):
    """The intensity bins the checked footprint rows hit for each vulnerability function, on the areaperils of the items using it.

    An item on an aggregate vulnerability uses every function the aggregate blends. Without a record per areaperil (no
    portfolio, or a dynamic footprint) this is the footprint's bins hit by any checked row, or None, which
    ``check_vulnerability`` takes for every function.

    Args:
        items (np.ndarray | None): the items.
        footprint (FootprintSummary): result of ``scan_footprint``.
        model_storage (BaseStorage): storage for the model data.
        other_ids (array-like): vulnerability ids to check that no item uses (``--full-model-check``). Another portfolio
            could use them on any areaperil, so each gets the bins hit by any checked row, or every bin (None) if unknown.

    Returns:
        dict | np.ndarray | None: ``check_vulnerability``'s ``hit_intensity_bins``.
    """
    if items is None or footprint.areaperil_hit_bins is None:
        return footprint.hit_intensity_bins
    pairs = pd.DataFrame({'areaperil_id': items['areaperil_id'], 'vulnerability_id': items['vulnerability_id'].astype(np.int64)})
    agg = read_aggregate_vulnerability(model_storage)
    if agg is not None:
        members = pd.DataFrame({'vulnerability_id': agg['aggregate_vulnerability_id'].astype(np.int64),
                                'member_id': agg['vulnerability_id'].astype(np.int64)})
        pairs = pairs.merge(members, how='left', on='vulnerability_id')
        pairs['vulnerability_id'] = pairs['member_id'].fillna(pairs['vulnerability_id']).astype(np.int64)
    pairs = pairs[['areaperil_id', 'vulnerability_id']].drop_duplicates().sort_values('vulnerability_id', kind='stable')
    hit = footprint.areaperil_hit_bins[np.searchsorted(footprint.areaperil_ids, pairs['areaperil_id'].to_numpy())]
    vulnerability_ids, starts = np.unique(pairs['vulnerability_id'].to_numpy(), return_index=True)
    by_function = np.unpackbits(np.bitwise_or.reduceat(hit, starts, axis=0) if len(starts) else hit, axis=1)
    hit_bins = {int(vid): np.flatnonzero(bins) for vid, bins in zip(vulnerability_ids, by_function)}
    for vid in np.asarray(other_ids).tolist():
        hit_bins.setdefault(int(vid), footprint.hit_intensity_bins)
    return hit_bins


def _filter_items_by_peril(report, items, keys, peril_filter, input_dir, custom_gulcalc=None, undeclared_gulcalc=None):
    """Keep the items a peril specific run computes: those on an areaperil of a keys row whose peril is in ``peril_filter``.

    gulmc applies the filter only when the keys are written as ``keys.csv`` or ``keys.bin`` (issue #2393), and the run
    does not pass it to a custom gulcalc, so in those cases every item is kept. With an undeclared one the filter is applied, as
    the structure build still applies it.

    Reports:
        ``items.peril_filter``: how many items the filter keeps (info), none of them (error, or warning with an undeclared
        gulcalc), or that the run computes every item regardless: with parquet keys (warning) or a custom gulcalc (info).
    """
    if items is None or not peril_filter:
        return items
    if custom_gulcalc:
        report.info('items.peril_filter', f'the run does not pass peril_filter {peril_filter} to the custom ground-up binary '
                    f'{custom_gulcalc}, which computes every item unless it reads peril_filter from the analysis settings itself; '
                    'every item is checked')
        return items
    if not any(os.path.exists(os.path.join(input_dir, f'keys.{ext}')) for ext in ('csv', 'bin')):
        report.warning('items.peril_filter', f'the run ignores peril_filter {peril_filter}: gulmc only applies it when the keys are '
                       'written as keys.csv or keys.bin, not parquet (issue #2393), so it computes every item, and every item is checked')
        return items
    if keys is None or not {'PerilID', 'AreaPerilID'}.issubset(keys.columns):
        return items
    kept = np.isin(items['areaperil_id'], keys.loc[keys['PerilID'].isin(peril_filter), 'AreaPerilID'].to_numpy())
    unless = f', unless {undeclared_gulcalc} runs a ground-up binary of its own, which is not passed the filter' if undeclared_gulcalc else ''
    if not kept.any():
        report.add(WARNING if undeclared_gulcalc else ERROR, 'items.peril_filter',
                   f'peril_filter {peril_filter} keeps none of the {len(items)} items: every loss will be zero{unless}')
    else:
        report.info('items.peril_filter', f'peril_filter {peril_filter} keeps {int(kept.sum())} of {len(items)} items; '
                    f'the other items are not checked against the model data, as they are not run{unless}')
    return items[kept]


def run_model_check(report, run_dir, model_storage, analysis_settings, model_settings, merged_settings,
                    lookup_config_json=None, dynamic_footprint=False, max_events=None, full_model=False, check_portfolio=True,
                    peril_filter=None, custom_gulcalc=None, undeclared_gulcalc=None, gulmc=True):
    """Check that the model data, settings and generated inputs in ``run_dir`` form a runnable analysis.

    ``run_dir`` must be laid out like a loss run: oasis files in ``input/`` and the model data linked in ``static/``.

    Args:
        report (CheckReport): report the findings are added to.
        run_dir (str): run directory laid out like a loss run.
        model_storage (BaseStorage): storage for the model data.
        analysis_settings (dict): the user's analysis settings.
        model_settings (dict): the model settings file contents.
        merged_settings (dict): analysis settings merged over the model defaults, as a run sees them.
        lookup_config_json (str, optional): path to the built-in lookup config, to check its dictionaries.
        dynamic_footprint (bool): whether the run sets ``dynamic_footprint``.
        max_events (int, optional): check the footprint of at most this many events.
        full_model (bool): check every vulnerability function and footprint row, not just those the portfolio uses.
        check_portfolio (bool): whether ``input/`` holds generated oasis files to check.
        peril_filter (list, optional): the ``peril_filter`` option of the run; the analysis settings' one takes precedence.
        custom_gulcalc (str, optional): the run's ``model_custom_gulcalc``. The binary reads its own model data and the run opens
            no other, so the footprint, vulnerability and damage bin files are not checked.
        undeclared_gulcalc (str, optional): what may run a ground-up binary of the model's own although ``model_custom_gulcalc``
            is not set: a ``<supplier>_<model>_gulcalc`` on PATH or a ``supplier_model_runner.py``. The run still builds the
            gulmc, or modelpy and gulpy, structures first, so the errors that stop that (``STRUCTURE_BUILD_CHECKS``) stay
            errors. The other errors in the footprint, vulnerability and damage bin files are reported as warnings, as only
            gulmc, or modelpy and gulpy, would compute losses from them.
        gulmc (bool): whether the run uses gulmc, not modelpy and gulpy, when it does not use a custom ground-up binary.

    Returns:
        CheckReport: ``report``.
    """
    input_dir = os.path.join(run_dir, 'input')
    static_dir = os.path.join(run_dir, 'static')
    # as GenerateLosses._get_peril_filter
    peril_filter = [peril.upper() for peril in (merged_settings.get('peril_filter') or peril_filter or [])]

    check_settings(report, analysis_settings, model_settings, merged_settings, peril_filter)
    run_files = resolve_run_files(report, merged_settings, run_dir, model_storage)
    engine = 'gulmc' if gulmc else 'modelpy and gulpy'
    model_data_errors = nullcontext()
    if custom_gulcalc:
        report.info('model.custom_gulcalc', f'the run uses the custom ground-up binary {custom_gulcalc}, which reads its own model data; '
                    'footprint, vulnerability and damage bin files are not checked')
    elif undeclared_gulcalc:
        report.info('model.custom_gulcalc', f'model_custom_gulcalc is not set, so although {undeclared_gulcalc} may run a ground-up binary '
                    f'of its own, the run first builds the {engine} structures from the footprint, vulnerability and damage bin files; '
                    'errors that stop that are reported as errors, any others in those files as warnings')
        model_data_errors = report.errors_as_warnings(
            f'an error if the losses are computed by {engine}', keep=STRUCTURE_BUILD_CHECKS,
            keep_reason='this stops the run before any ground-up binary starts; if the model runs its own, set model_custom_gulcalc to it')

    portfolio = {'items': None, 'coverages': None}
    if check_portfolio:
        portfolio = load_portfolio(report, input_dir)
        check_keys(report, portfolio['keys'], portfolio['keys_errors'], merged_settings)
    items = _filter_items_by_peril(report, portfolio['items'], portfolio.get('keys'), peril_filter, input_dir, custom_gulcalc,
                                   undeclared_gulcalc)

    event_ids = check_event_files(report, run_files)
    amp_ids = read_lossfactor_amplification_ids(static_dir)
    if check_portfolio:
        check_items(report, items, portfolio['coverages'])
        check_amplifications(report, input_dir, amp_ids, merged_settings)
    if custom_gulcalc:
        check_lookup_dicts(report, lookup_config_json, None, {}, amp_ids, model_settings=merged_settings)
        return report

    with model_data_errors:
        damage_bins = check_damage_bins(report, model_storage)
        footprint = scan_footprint(report, model_storage, run_dir, event_ids,
                                   portfolio_areaperils=None if items is None else np.unique(items['areaperil_id']),
                                   dynamic=dynamic_footprint, max_events=max_events, full_model=full_model, gulmc=gulmc)

        vuln = load_vulnerability(report, model_storage, None if full_model else _vulnerability_ids_to_load(items, model_storage))
        agg_map = {}
        if vuln is not None:
            zero_bin_is_point = damage_bins is not None and len(damage_bins) and damage_bins['bin_to'][0] == 0
            hit_intensity_bins = _intensity_bins_hit_by_function(items, footprint, model_storage,
                                                                 other_ids=vuln.available_ids if full_model else ())
            check_vulnerability(report, vuln, damage_bins, footprint.num_intensity_bins, zero_bin_is_point=zero_bin_is_point,
                                hit_intensity_bins=hit_intensity_bins, sampled=footprint.sampled)
            if gulmc:
                agg_map = check_aggregate_vulnerability(report, model_storage, vuln.available_ids,
                                                        None if items is None else np.unique(items['vulnerability_id']))

        # modelpy and gulpy read neither aggregate nor conditional vulnerabilities, so items on one are missing from the vulnerability file
        cond_ids = get_conditional_vuln_ids(model_storage) if gulmc else ()
        if check_portfolio:
            check_items_against_model(report, items, portfolio['coverages'], vuln, agg_map, footprint, cond_ids)
    check_lookup_dicts(report, lookup_config_json, None if vuln is None else vuln.available_ids, agg_map, amp_ids, cond_ids,
                       model_settings=merged_settings)
    return report
