import logging
import os
import shutil

import numpy as np
import pandas as pd

from ods_tools.oed import fill_empty

from ..utils.exceptions import OasisException
from ..utils.log import oasis_log
from ..utils import oed

from oasislmf.pytools.converters.csvtobin.utils.common import df_to_ndarray
from oasislmf.pytools.common.data import fm_programme_dtype, fm_profile_dtype, fm_policytc_dtype, fm_xref_dtype

REINS_RISK_LEVEL_XREF_COLUMN_MAP = {
    oed.REINS_RISK_LEVEL_LOCATION_GROUP: ["LocGroup", "PortNumber", "AccNumber", "PolNumber", "LocNumber"],
    oed.REINS_RISK_LEVEL_LOCATION: ["PortNumber", "AccNumber", "LocNumber", "PolNumber"]
}
XREF_COLUMN_DEFAULT = ["PortNumber", "AccNumber", "PolNumber", "LocNumber"]

RISK_LEVEL_FIELD_MAP = {
    oed.REINS_RISK_LEVEL_PORTFOLIO: ['PortNumber'],
    oed.REINS_RISK_LEVEL_ACCOUNT: ['PortNumber', 'AccNumber'],
    oed.REINS_RISK_LEVEL_POLICY: ['PortNumber', 'AccNumber', 'PolNumber'],
    oed.REINS_RISK_LEVEL_LOCATION_GROUP: ['LocGroup'],
    oed.REINS_RISK_LEVEL_LOCATION: ['PortNumber', 'AccNumber', 'LocNumber']
}
RISK_LEVEL_ALL_FIELDS = ['PortNumber', 'AccNumber', 'PolNumber', 'LocGroup', 'LocNumber']
FILTER_LEVEL_EXTRA_FIELDS = ['CedantName', 'ProducerName', 'LOB', 'CountryCode', 'ReinsTag']

CHECK_RI_SCOPE_MAP = {
    oed.REINS_RISK_LEVEL_ACCOUNT: {'in': ['AccNumber'], 'out': ['PolNumber', 'LocNumber']},
    oed.REINS_RISK_LEVEL_POLICY: {'in': ['AccNumber', 'PolNumber'], 'out': ['LocNumber']},
    oed.REINS_RISK_LEVEL_LOCATION: {'in': ['AccNumber', 'LocNumber']},
    oed.REINS_RISK_LEVEL_LOCATION_GROUP: {'in': ['LocGroup']},
}

REINS_TYPE_EXACT_MATCH = [oed.REINS_TYPE_FAC, oed.REINS_TYPE_SURPLUS_SHARE]

NO_LOSS_PROFILE_ID = 1
PASSTHROUGH_PROFILE_ID = 2

NO_LOSS_PROFILE = dict(
    calcrule_id=oed.CALCRULE_ID_LIMIT_ONLY,
    deductible1=0.0,  # Not used
    deductible2=0.0,  # Not used
    deductible3=0.0,  # Not used
    attachment=0.0,   # Not used
    limit=0.0,
    share1=0.0,       # Not used
    share2=0.0,       # Not used
    share3=0.0        # Not used
)

PASSTHROUGH_PROFILE = dict(
    calcrule_id=oed.CALCRULE_ID_DEDUCTIBLE_ONLY,
    deductible1=0.0,
    deductible2=0.0,  # Not used
    deductible3=0.0,  # Not used
    attachment=0.0,   # Not used
    limit=0.0,        # Not used
    share1=0.0,       # Not used
    share2=0.0,       # Not used
    share3=0.0        # Not used
)


ITEM_LEVEL_ID = 1
FILTER_LEVEL_ID = 2
RISK_LEVEL_ID = 3
PROGRAM_LEVEL_ID = 4

FM_TERMS_PER_REINS_TYPE = {
    oed.REINS_TYPE_FAC: {
        RISK_LEVEL_ID: {
            'calcrule_id': {'default': oed.CALCRULE_ID_OCCURRENCE_CATASTROPHE_EXCESS_OF_LOSS},
            'deductible1': {'default': 0.},
            'deductible2': {'default': 0.},
            'deductible3': {'default': 0.},
            'attachment': {'oed_col': 'RiskAttachment', 'default': 0.},
            'limit': {'oed_col': 'RiskLimit', 'default': oed.LARGE_VALUE, 'to_default': [0.]},
            'share1': {'oed_col': 'CededPercent', 'default': 1.},
            'share2': {'oed_col': 'PlacedPercent', 'default': 1.},
            'share3': {'default': 1.},
        }
    },
    oed.REINS_TYPE_PER_RISK: {
        RISK_LEVEL_ID: {
            'calcrule_id': {'default': oed.CALCRULE_ID_OCCURRENCE_CATASTROPHE_EXCESS_OF_LOSS},
            'deductible1': {'default': 0.},
            'deductible2': {'default': 0.},
            'deductible3': {'default': 0.},
            'attachment': {'oed_col': 'RiskAttachment', 'default': 0.},
            'limit': {'oed_col': 'RiskLimit', 'default': oed.LARGE_VALUE, 'to_default': [0.]},
            'share1': {'oed_col': 'CededPercent', 'default': 1.},
            'share2': {'default': 1.},
            'share3': {'default': 1.},
        },
        PROGRAM_LEVEL_ID: {
            'calcrule_id': {'default': oed.CALCRULE_ID_OCCURRENCE_CATASTROPHE_EXCESS_OF_LOSS},
            'deductible1': {'default': 0.},
            'deductible2': {'default': 0.},
            'deductible3': {'default': 0.},
            'attachment': {'oed_col': 'OccAttachment', 'default': 0.},
            'limit': {'oed_col': 'OccLimit', 'default': oed.LARGE_VALUE, 'to_default': [0.]},
            'share1': {'default': 1.},
            'share2': {'oed_col': 'PlacedPercent', 'default': 1.},
            'share3': {'default': 1.},
        }
    },
    oed.REINS_TYPE_QUOTA_SHARE: {
        RISK_LEVEL_ID: {
            'calcrule_id': {'default': oed.CALCRULE_ID_OCCURRENCE_CATASTROPHE_EXCESS_OF_LOSS},
            'deductible1': {'default': 0.},
            'deductible2': {'default': 0.},
            'deductible3': {'default': 0.},
            'attachment': {'default': 0.},
            'limit': {'oed_col': 'RiskLimit', 'default': oed.LARGE_VALUE, 'to_default': [0.]},
            'share1': {'oed_col': 'CededPercent', 'default': 1.},
            'share2': {'default': 1.},
            'share3': {'default': 1.},
        },
        PROGRAM_LEVEL_ID: {
            'calcrule_id': {'default': oed.CALCRULE_ID_OCCURRENCE_LIMIT_AND_SHARE},
            'deductible1': {'default': 0.},
            'deductible2': {'default': 0.},
            'deductible3': {'default': 0.},
            'attachment': {'default': 0.},
            'limit': {'oed_col': 'OccLimit', 'default': oed.LARGE_VALUE, 'to_default': [0.]},
            'share1': {'default': 0.},
            'share2': {'oed_col': 'PlacedPercent', 'default': 1.},
            'share3': {'default': 1.},
        }
    },
    oed.REINS_TYPE_SURPLUS_SHARE: {
        RISK_LEVEL_ID: {
            'calcrule_id': {'default': oed.CALCRULE_ID_OCCURRENCE_CATASTROPHE_EXCESS_OF_LOSS},
            'deductible1': {'default': 0.},
            'deductible2': {'default': 0.},
            'deductible3': {'default': 0.},
            'attachment': {'oed_col': 'RiskAttachment', 'default': 0.},
            'limit': {'oed_col': 'RiskLimit', 'default': oed.LARGE_VALUE, 'to_default': [0.]},
            'share1': {'oed_col': 'CededPercent_scope', 'default': 1.},
            'share2': {'default': 1.},
            'share3': {'default': 1.},
        },
        PROGRAM_LEVEL_ID: {
            'calcrule_id': {'default': oed.CALCRULE_ID_OCCURRENCE_LIMIT_AND_SHARE},
            'deductible1': {'default': 0.},
            'deductible2': {'default': 0.},
            'deductible3': {'default': 0.},
            'attachment': {'default': 0.},
            'limit': {'oed_col': 'OccLimit', 'default': oed.LARGE_VALUE, 'to_default': [0.]},
            'share1': {'default': 0.},
            'share2': {'oed_col': 'PlacedPercent', 'default': 1.},
            'share3': {'default': 1.},
        }
    },
    oed.REINS_TYPE_CAT_XL: {
        PROGRAM_LEVEL_ID: {
            'calcrule_id': {'default': oed.CALCRULE_ID_OCCURRENCE_CATASTROPHE_EXCESS_OF_LOSS},
            'deductible1': {'default': 0.},
            'deductible2': {'default': 0.},
            'deductible3': {'default': 0.},
            'attachment': {'oed_col': 'OccAttachment', 'default': 0.},
            'limit': {'oed_col': 'OccLimit', 'default': oed.LARGE_VALUE, 'to_default': [0.]},
            'share1': {'oed_col': 'CededPercent', 'default': 1.},
            'share2': {'oed_col': 'PlacedPercent', 'default': 1.},
            'share3': {'default': 1.},
        }
    }
}


def match_filter_level_scope(filter_df, ri_filter_fields, merge_on):
    """Work out which rows of the merged filter level dataframe the reinsurance scope applies to.

    A scope row applies to a profile map row when every filter field the scope actually specifies
    (the ones flagged by the matching '<field>_valid' column) holds the same value on both sides of
    the merge, and, for a risk attaching treaty, when the policy incepts inside the treaty period.

    Args:
        filter_df (pd.DataFrame): filter level profile map rows merged with the ri scope rows, so
            the fields present on both sides carry the '_x' (profile map) and '_y' (scope) suffixes
        ri_filter_fields (list): filter fields to compare
        merge_on (list): fields the merge already joined on, which are therefore equal by construction

    Returns:
        np.ndarray: boolean mask over filter_df, True where the scope applies

    Raises:
        OasisException: if a risk attaching treaty is missing the dates needed to apply it
    """
    match = np.ones(len(filter_df), dtype='bool')
    for field in ri_filter_fields:
        if field in merge_on:
            continue
        # compared as numpy arrays so that categorical columns holding different categories still
        # compare element wise, the way the previous row wise scalar comparison did
        match &= ~filter_df[f'{field}_valid'].to_numpy(dtype='bool') | (
            filter_df[f'{field}_x'].to_numpy() == filter_df[f'{field}_y'].to_numpy()
        )

    # Risk Attaching filter for reinsurance, applied only to the rows the filter fields kept
    if "AttachmentBasis" in filter_df:
        risk_attaching = match & (filter_df["AttachmentBasis"].to_numpy() == "RA")
        if risk_attaching.any():
            # dates are compared as numpy arrays too: OED columns often arrive as unordered
            # categoricals, which pandas refuses to order compare even though their values order fine
            reins_inception = filter_df["ReinsInceptionDate"].to_numpy()
            reins_expiry = filter_df["ReinsExpiryDate"].to_numpy()
            pol_inception = filter_df["PolInceptionDate"].to_numpy()

            no_reins_dates = risk_attaching & ((reins_inception == "") | (reins_expiry == ""))
            no_pol_date = risk_attaching & ~no_reins_dates & (pol_inception == "")

            # the row wise version raised on the first offending row it reached, so report that
            # same row rather than any other row that is also missing its dates
            invalid = no_reins_dates | no_pol_date
            if invalid.any():
                first_invalid = int(np.argmax(invalid))
                if no_reins_dates[first_invalid]:
                    error_msg = ("Error: ReinsInceptionDate/ReinsExpiryDate missing, cannot use AttachmentBasis [RA]. "
                                 "Please check the ri_info file")
                    raise OasisException(error_msg)
                row = filter_df.iloc[first_invalid]
                acc_info = {
                    field: row[f'{field}_x'] if f'{field}_x' in row else row[f'{field}']
                    for field in RISK_LEVEL_FIELD_MAP[oed.REINS_RISK_LEVEL_ACCOUNT]
                    if f'{field}_x' in row or f'{field}' in row
                }
                error_msg = f"Error: PolInceptionDate missing for {acc_info}, cannot use AttachmentBasis [RA]. Please check the account file"
                raise OasisException(error_msg)

            # the policy has to incept within the treaty period
            match &= ~risk_attaching | ((reins_inception <= pol_inception) & (pol_inception <= reins_expiry))

    return match


def create_risk_level_profile_id(ri_df, profile_map_df, fm_profile_df, reins_type, risk_level, fm_level_id, logger):
    """Create new profile id from reinsurance in ri_df corresponding to reins_type.
    Add them to fm_profile_df and match the profile_ids in ri_df and profile_map_df

    Args:
        ri_df: ri info and scope
        profile_map_df: tree structure df representing each ri fm levels
        fm_profile_df: df containing all the profiles
        reins_type: type of reinsurance (one of oed.REINS_TYPES)
        risk_level: level of the reinsurance terms (one of oed.REINS_RISK_LEVELS)
        fm_level_id: fm level in profile_map_df
        logger: logger the assigned profile ids are dumped to at debug level

    Returns:
        fm_profile_df: updated version of fm_profile_df
    """
    reins_type_filter = ri_df['ReinsType'] == reins_type
    if not reins_type_filter.any():
        return fm_profile_df

    # create new fm profile from ri terms corresponding to the reins_type
    ri_term_map = {term_info['oed_col']: term for term, term_info in FM_TERMS_PER_REINS_TYPE[reins_type].get(fm_level_id, {}).items()
                   if 'oed_col' in term_info}

    if ri_term_map:
        # create a profile_id for each unique term combination
        ri_df.loc[reins_type_filter, 'profile_id'] = pd.factorize(ri_df[reins_type_filter][list(ri_term_map)].apply(tuple, axis=1)
                                                                  )[0] + 1 + fm_profile_df['profile_id'].max()

        # create complete profile from terms and add it to fm_profile_df
        cur_fm_profiles = ri_df[reins_type_filter][['profile_id'] + list(ri_term_map)].rename(columns=ri_term_map)
        for term, term_info in FM_TERMS_PER_REINS_TYPE[reins_type][fm_level_id].items():
            if term not in cur_fm_profiles:
                cur_fm_profiles[term] = term_info['default']
            else:
                fill_empty(cur_fm_profiles, [term], term_info['default'])
                cur_fm_profiles.loc[cur_fm_profiles[term].isin(term_info.get('to_default', [])), term] = term_info['default']
        cur_fm_profiles.drop_duplicates(inplace=True)
        if not cur_fm_profiles.empty:
            fm_profile_df = pd.concat([fm_profile_df, cur_fm_profiles], ignore_index=True)

    else:  # No terms at risk level
        ri_df.loc[reins_type_filter, 'profile_id'] = PASSTHROUGH_PROFILE_ID

    # update profile_map profile_id for filter and risk level
    layer_id_set = set(ri_df[reins_type_filter]['layer_id'])
    these_profile_map_layers = profile_map_df[profile_map_df['layer_id'].isin(layer_id_set)]

    # filter level
    if fm_level_id == RISK_LEVEL_ID:
        ri_filter_fields = RISK_LEVEL_ALL_FIELDS + [field for field in FILTER_LEVEL_EXTRA_FIELDS if field in ri_df]
        ri_filter_valid_fields = [field + '_valid' for field in ri_filter_fields]
        ri_date_fields = ['ReinsInceptionDate', 'ReinsExpiryDate', 'AttachmentBasis']
        merge_on = ['layer_id']
        if reins_type in REINS_TYPE_EXACT_MATCH:
            merge_on += RISK_LEVEL_FIELD_MAP[risk_level]
        filter_df = (
            these_profile_map_layers[these_profile_map_layers['level_id'] == FILTER_LEVEL_ID]
            .reset_index()
            .merge(
                ri_df[reins_type_filter][ri_filter_fields + ri_filter_valid_fields + ['layer_id'] + ri_date_fields],
                how='inner',
                on=merge_on
            )
        )

        match = match_filter_level_scope(filter_df, ri_filter_fields, merge_on)
        profile_map_df.loc[np.unique(filter_df['index'].to_numpy()[match]), 'profile_id'] = PASSTHROUGH_PROFILE_ID

    # Risk level
    layer_filter = reins_type_filter
    match_fields = list(RISK_LEVEL_FIELD_MAP[risk_level]) if fm_level_id == RISK_LEVEL_ID else []

    while layer_filter.any():
        ri_filter = layer_filter & (ri_df[match_fields] != '').all(axis=1)

        df_ = these_profile_map_layers[these_profile_map_layers['level_id'] == fm_level_id].reset_index().merge(
            ri_df[ri_filter][match_fields + ['layer_id', 'profile_id']].drop_duplicates(),
            how='inner', on=match_fields + ['layer_id'], suffixes=['', '_y']
        ).set_index('index')

        profile_map_df.loc[df_.index, 'profile_id'] = df_['profile_id_y']

        # match field are ordered by granularity, if an exact match is not needed we pop the most granular column and look for more general match
        if match_fields:
            if reins_type in REINS_TYPE_EXACT_MATCH:
                break
            else:
                layer_filter = layer_filter & (ri_df[match_fields.pop()] == '')
        else:
            break

    return fm_profile_df


def check_ri_scope_filter(ri_df, risk_level):
    # For some treaty types the scope filter must match exactly
    column_in = CHECK_RI_SCOPE_MAP.get(risk_level, {}).get('in', [])
    column_out = CHECK_RI_SCOPE_MAP.get(risk_level, {}).get('out', [])
    return (
        (~ri_df['ReinsType'].isin(REINS_TYPE_EXACT_MATCH))
        | (
            (column_in == [] or (ri_df[column_in] != "").all(axis=1))
            & (column_out == [] or (ri_df[column_out] == "").all(axis=1))
        )
    )


def get_xref_df(xref_descriptions_df, risk_level):
    """Build the cross-reference dataframe, which serves as a representation
    of the insurance programme depending on the reinsurance risk level.
    Dataframes for programme, risk, filter and items levels are created.
    The fields agg_id, level_id and to_agg_id (agg_id_to), which are used
    to construct the FM Programmes structure, are assigned. The
    aforementioned dataframes are concatenated to form a single dataframe
    called xref_df, which is returned. The returned dataframe features the
    fields necessary for the assignment of profile IDs.

    Args:
        xref_descriptions_df: Fm summary mapping enhanced by relevant information from Loc and Account
        risk_level: risk_level

    Returns:
        df_levels: dict of one dataframe per fm level, keyed in level order by
            'programme_level', 'risk_level', 'filter_level' and 'items_level'.
            Each dataframe carries the agg_id, level_id and agg_id_to fields
            used to build the FM Programmes structure. Insertion order matters:
            the caller concatenates the values into the single xref_df.
    """
    xref_descriptions = xref_descriptions_df.sort_values(by=REINS_RISK_LEVEL_XREF_COLUMN_MAP.get(risk_level, XREF_COLUMN_DEFAULT), kind='stable')
    risk_level_fields = RISK_LEVEL_FIELD_MAP[risk_level]

    df_levels = dict()
    # Programme level
    df_levels['programme_level'] = pd.DataFrame(
        {'agg_id': 1, 'level_id': PROGRAM_LEVEL_ID, 'agg_id_to': 0},
        index=[0]
    )

    # Risk level
    risk_level_df = xref_descriptions.drop_duplicates(
        subset=risk_level_fields, keep='first'
    ).reset_index(drop=True)
    risk_level_df['agg_id'] = risk_level_df.index + 1
    risk_level_df['level_id'] = RISK_LEVEL_ID
    risk_level_df['agg_id_to'] = 1
    df_levels['risk_level'] = risk_level_df

    # Filter level
    filter_level_df = xref_descriptions.drop_duplicates(
        subset=RISK_LEVEL_ALL_FIELDS
    ).reset_index(drop=True)
    filter_level_df['agg_id'] = filter_level_df.index + 1
    filter_level_df['level_id'] = FILTER_LEVEL_ID
    filter_level_df = filter_level_df.merge(
        risk_level_df[risk_level_fields + ['agg_id']], how='left', on=risk_level_fields,
        suffixes=['', '_to']
    )
    df_levels['filter_level'] = filter_level_df

    # Item level
    item_level_df = xref_descriptions.reset_index(drop=True)
    item_level_df['agg_id'] = item_level_df['output_id']
    item_level_df['level_id'] = ITEM_LEVEL_ID
    item_level_df = item_level_df.merge(
        filter_level_df[RISK_LEVEL_ALL_FIELDS + ['agg_id']], how='left',
        on=RISK_LEVEL_ALL_FIELDS, suffixes=['', '_to']
    )
    df_levels['items_level'] = item_level_df

    return df_levels


def _log_dataframe(logger, df_dict, ri_name):
    if logger.level >= logging.DEBUG:
        for df_name, df_ in df_dict.items():
            logger.debug(f'{df_name}: {ri_name}:')
            logger.debug(df_)


@oasis_log
def write_files_for_reinsurance(ri_info_df, ri_scope_df, xref_descriptions_df, output_dir, fm_xref_fp, intermediary_csv, logger):
    """Create the Oasis structures - FM Programmes, FM Profiles and FM Policy
    TCs - that represent the reinsurance structure.

    The cross-reference dataframe, which serves as a representation of the
    insurance programme depending on the reinsurance risk level, is built.
    Except facultative contracts, each contract is a
    separate layer. Profile IDs for the risk and filter levels are created
    using the merged reinsurance scope and info dataframes. These profile
    IDs are assigned according to some combination of the fields
    PortNumber, AccNumber, PolNumber, LocGroup and LocNumber, dependent on
    reinsurance risk level. Individual programme level profile IDs are
    assigned for each row of the reinsurance info dataframe. Finally, the
    Oasis structure is written out.

    Contracts with no matching scope give no recovery. If that is every
    contract of an inuring priority and risk level, their structure is still
    written, as one layer left on the default no loss profiles, so the RI
    levels do not depend on the scope.

    Args:
        ri_info_df (pandas.DataFrame): reinsurance info, one row per contract
        ri_scope_df (pandas.DataFrame): reinsurance scope, joined to ri_info_df on ReinsNumber
        xref_descriptions_df (pandas.DataFrame): Fm summary mapping enhanced by relevant
            information from Loc and Account
        output_dir (str): directory the per-layer RI_<n> sub-directories are written into
        fm_xref_fp (str): path to the direct insurance fm_xref binary the RI xref is built from
        intermediary_csv (bool): If True, also write a csv copy of each Oasis structure alongside
            the binary
        logger (logging.Logger): logger the dataframes are dumped to at debug level

    Returns:
        dict: one entry per written layer, keyed by a 1-based reinsurance index, holding the
            inuring_priority, risk_level and output directory of that layer
    """
    fm_xref_df = pd.DataFrame(np.fromfile(fm_xref_fp, dtype=fm_xref_dtype))
    fm_xref_df['agg_id'] = range(1, 1 + len(fm_xref_df))
    fill_empty(ri_scope_df, RISK_LEVEL_ALL_FIELDS, '')

    reinsurance_index = 1
    inuring_metadata = {}
    for inuring_priority in range(1, ri_info_df['InuringPriority'].max() + 1):
        for risk_level in oed.REINS_RISK_LEVELS:
            cur_ri_info_df = ri_info_df[(ri_info_df['InuringPriority'] == inuring_priority) & (ri_info_df['RiskLevel'] == risk_level)]
            if cur_ri_info_df.empty:
                continue

            output_name = f"ri_{inuring_priority}_{risk_level}"
            df_levels = get_xref_df(xref_descriptions_df, risk_level)

            _log_dataframe(logger, df_levels, output_name)

            no_loss_profile = {'profile_id': NO_LOSS_PROFILE_ID, **NO_LOSS_PROFILE}
            pass_through_profile = {'profile_id': PASSTHROUGH_PROFILE_ID, **PASSTHROUGH_PROFILE}

            fm_profile_df = pd.DataFrame([no_loss_profile, pass_through_profile])

            xref_df = pd.concat(df_levels.values(), ignore_index=True)

            # Assign default profile IDs
            xref_df['profile_id'] = NO_LOSS_PROFILE_ID
            xref_df['profile_id'] = xref_df['profile_id'].where(
                xref_df['level_id'].isin([FILTER_LEVEL_ID, RISK_LEVEL_ID]),
                PASSTHROUGH_PROFILE_ID
            )

            # Merge RI info and scope dataframes, and assign layers
            # Use as few layers as possible for FAC
            # Otherwise separate layers for each contract
            logger.debug(
                'Merging RI info and scope dataframes and assigning layers'
            )
            risk_level_fields = RISK_LEVEL_FIELD_MAP[risk_level]
            ri_df = cur_ri_info_df.merge(ri_scope_df, on='ReinsNumber', suffixes=['', '_scope'])
            valid_rows = check_ri_scope_filter(ri_df, risk_level)
            if not valid_rows.all():
                raise OasisException(
                    f'Invalid combination of Risk Level and Reinsurance Type. Please check scope file:\n{ri_df[~valid_rows]}'
                )

            ri_df['layer_id'] = 0
            ri_df.loc[ri_df['ReinsType'] == oed.REINS_TYPE_FAC, 'layer_id'] = (ri_df.loc[ri_df['ReinsType'] == oed.REINS_TYPE_FAC]
                                                                               .groupby(risk_level_fields, observed=True).cumcount() + 1)
            ri_info_no_fac = cur_ri_info_df[cur_ri_info_df['ReinsType'] != oed.REINS_TYPE_FAC].reset_index(drop=True)
            ri_info_no_fac['layer_id'] = ri_info_no_fac.index + 1 + ri_df['layer_id'].max()
            ri_df = ri_df.merge(ri_info_no_fac, how='left', on=ri_info_no_fac.columns.to_list()[:-1], suffixes=['', '_y'])
            ri_df.loc[~ri_df['layer_id_y'].isna(), 'layer_id'] = ri_df.loc[~ri_df['layer_id_y'].isna(), 'layer_id_y'].astype('int')
            ri_df = ri_df.drop('layer_id_y', axis=1)

            for field in RISK_LEVEL_ALL_FIELDS:
                ri_df[field + '_valid'] = (ri_df[field] != '')
            for field in FILTER_LEVEL_EXTRA_FIELDS:
                if field in ri_df.columns:
                    fill_empty(ri_df, [field], '')
                    ri_df[field + '_valid'] = (ri_df[field] != '')

            del ri_info_no_fac

            if ri_df.empty:
                logger.warning(
                    f'No reinsurance scope found for the treaties with inuring priority {inuring_priority} '
                    f'and risk level {risk_level}: they give no recovery'
                )
                layer_count = 1
                ri_df['profile_id'] = NO_LOSS_PROFILE_ID
            else:
                layer_count = ri_df['layer_id'].max()

            profile_maps = [xref_df.copy() for i in range(layer_count)]
            for i, df in enumerate(profile_maps):
                df['layer_id'] = i + 1
            profile_map_df = pd.concat(profile_maps, ignore_index=True)

            logger.debug('Creating risk level and filter level profile IDs:')
            for fm_level_id in [RISK_LEVEL_ID, PROGRAM_LEVEL_ID]:
                for reins_type in FM_TERMS_PER_REINS_TYPE:
                    logger.debug(f'level_id {fm_level_id}, {reins_type} profiles...')
                    fm_profile_df = create_risk_level_profile_id(ri_df, profile_map_df, fm_profile_df, reins_type, risk_level, fm_level_id, logger)

            ri_df['profile_id'] = ri_df['profile_id'].astype('int64')
            profile_map_df['profile_id'] = profile_map_df['profile_id'].astype('int64')
            fm_profile_df['profile_id'] = fm_profile_df['profile_id'].astype('int64')

            _log_dataframe(logger, {'ri_df': ri_df, 'profile_map_df': profile_map_df, 'fm_profile_df': fm_profile_df}, output_name)

            # create fm df
            fm_programme_df = xref_df[xref_df['agg_id_to'] != 0][['agg_id', 'level_id', 'agg_id_to']].reset_index(drop=True)
            fm_programme_df.columns = ['from_agg_id', 'level_id', 'to_agg_id']
            fm_profile_df = fm_profile_df.sort_values(by='profile_id', kind='stable').reset_index(drop=True)
            fm_profile_df = fm_profile_df.rename(
                columns={
                    'deductible': 'deductible1',
                    'deductible_min': 'deductible2',
                    'deductible_max': 'deductible3',
                    'attachment': 'attachment1',
                    'limit': 'limit1',
                    'share': 'share1'
                }
            )

            fm_policytc_df = profile_map_df[profile_map_df['level_id'] > 1][
                ['level_id', 'agg_id', 'layer_id', 'profile_id']
            ].reset_index(drop=True)
            fm_policytc_df['level_id'] = fm_policytc_df['level_id'] - 1
            # fmpy outputs net_loss[layer_i] = IL - sum(ceded_1..i), so pointing
            # fm_xref to the maximum layer gives the final net retained after all
            # parallel treaties at this inuring priority.
            fm_xref_df['layer_id'] = fm_policytc_df['layer_id'].max()

            _log_dataframe(logger, {'fm_programme_df': fm_programme_df, 'fm_profile_df': fm_profile_df,
                                    'fm_policytc_df': fm_policytc_df}, output_name)

            # Write out Oasis structure
            ri_output_dir = os.path.join(output_dir, "RI_{}".format(reinsurance_index))
            if os.path.exists(ri_output_dir):
                shutil.rmtree(ri_output_dir)
            os.makedirs(ri_output_dir)

            df_to_ndarray(fm_programme_df, fm_programme_dtype).tofile(os.path.join(ri_output_dir, "fm_programme.bin"))
            df_to_ndarray(fm_profile_df, fm_profile_dtype).tofile(os.path.join(ri_output_dir, "fm_profile.bin"))
            df_to_ndarray(fm_policytc_df, fm_policytc_dtype).tofile(os.path.join(ri_output_dir, "fm_policytc.bin"))
            df_to_ndarray(fm_xref_df, fm_xref_dtype).tofile(os.path.join(ri_output_dir, "fm_xref.bin"))

            if intermediary_csv:
                fm_programme_df.to_csv(os.path.join(ri_output_dir, "fm_programme.csv"), index=False)
                fm_profile_df.to_csv(os.path.join(ri_output_dir, "fm_profile.csv"), index=False)
                fm_policytc_df.to_csv(os.path.join(ri_output_dir, "fm_policytc.csv"), index=False)
                fm_xref_df.to_csv(os.path.join(ri_output_dir, "fm_xref.csv"), index=False)

            inuring_metadata[reinsurance_index] = {
                'inuring_priority': inuring_priority,
                'risk_level': risk_level,
                'directory': ri_output_dir
            }

            reinsurance_index = reinsurance_index + 1

    return inuring_metadata
