"""
This module is intended to fill the missing baseline csv data (scenario_data_BASELINE.csv)
for electricity, methane and coal. It takes data from ecoinvent thrugh Brightway to do so.
The baseline (2020) represents the starting point from which future scenario assumptions modify
technology shares and energy supply mixes.

Main capabilities
-----------------
- Build country-level electricity technology mixes across high-, medium-, and
  low-voltage networks.
- Build country-level methane supply mixes, including domestic production and
  import routes.
- Build the European hard coal supply mix.
- Convert baseline data into the lookup format required by the scenario model.
- Populate scenario CSV files with baseline values.
- Validate the generated electricity baseline against EMBER electricity
  generation statistics.

Typical workflow
----------------
1. Extract baseline shares from an ecoinvent database.
2. Map ecoinvent activities to the project's standardized variables.
3. Populate the scenario input table using `build_baseline()`.
4. Optionally compare the resulting electricity baseline with EMBER data using
   `baseline_comparison_with_ember_data()`.
"""


from pathlib import Path
import pandas as pd
import bw2data as bd
from consts import TECH_MAPPING, ISO_MAPPING


def _redistribute_row_imports(data: dict, keys_to_remove: list, default_key: str = None) -> dict:
    """Redistribute removed import shares across the remaining import routes.

    Parameters
    ----------
    data : dict
        Nested dictionary with countries as first-level keys and technology shares as values.
    keys_to_remove : list
        Import routes to remove from each country mix.
    default_key : str, optional
        Route receiving the removed share when no other import route is available.

    Returns
    -------
    dict
        Updated nested dictionary with removed routes redistributed and deleted.
    """
    for country, techs in data.items():
        amount_to_redistribute = 0
        for r_key in keys_to_remove:
            if r_key in techs:
                amount_to_redistribute += techs[r_key]

        target_keys = [
            k for k in techs.keys()
            if 'import' in k and k not in keys_to_remove
        ]

        current_target_sum = sum(techs[k] for k in target_keys)

        if amount_to_redistribute > 0:
            if current_target_sum > 0:
                for k in target_keys:
                    share_of_pool = techs[k] / current_target_sum
                    techs[k] += amount_to_redistribute * share_of_pool
            else:
                if default_key not in techs:
                    techs[default_key] = 0.0
                techs[default_key] += amount_to_redistribute

        for r_key in keys_to_remove:
            if r_key in techs:
                del techs[r_key]

    return data


def _build_mapped_dict(mix_by_country: dict, carrier_mapping: dict, carrier_name: str) -> dict:
    """Map country-level raw mixes to standardized scenario variables.

    Parameters
    ----------
    mix_by_country : dict
        Nested dictionary with countries as first-level keys and raw activity shares as values.
    carrier_mapping : dict
        Dictionary linking standardized variable names to matching keywords.
    carrier_name : str
        Carrier type used to select the mapping logic.

    Returns
    -------
    dict
        Nested dictionary with standardized scenario-variable keys by country.
    """
    out_all = {}

    for country, country_mix in mix_by_country.items():
        out = _map_country_mix(country_mix, carrier_mapping, carrier_name)
        out_all[country] = out

    return out_all


def _treat_domestic_supply(name: str, amount: float, ex):
    """
    This function intercepts the composite activity
    ``"natural gas, high pressure, domestic supply with seasonal storage"``
    and decomposes it into its upstream production components by traversing
    the technosphere exchanges of the corresponding activity.
    """
    if name == 'natural gas, high pressure, domestic supply with seasonal storage':
        act = ex.input
        out = {}
        for e in act.technosphere():
            name_ = e.input['name']
            amount_ = e['amount'] * amount
            if name_ in ['petroleum and gas production, onshore', 'petroleum and gas production, offshore']:
                out[name_] = amount_
        return out
    return None


def _map_country_mix(country_mix: dict, electricity_mapping: dict, carrier: str) -> dict:
    """
    This function translates raw country-level carrier data into the framework’s
    canonical variable format (e.g., ``"Share|Carrier|Route"``) using a
    keyword-based mapping.

    The mapping is applied differently depending on the carrier type:

      - **Electricity:**
        For each target route, all country mix entries whose names contain any
        of the specified keywords are aggregated (summed) to produce the final
        share. This supports grouping multiple generation technologies into a
        single standardized route.

      - **Other carriers (e.g., methane, coal):**
        For each target route, the function searches for a single matching
        country mix entry whose name contains the specified keyword and assigns
        its value directly. No aggregation across multiple entries is performed.
    """
    items = [(str(k).lower(), float(v)) for k, v in country_mix.items()]
    out = {}

    for share_key, keywords in electricity_mapping.items():
        kws = [str(kw).strip().lower() for kw in keywords if kw and str(kw).strip()]
        if not kws:
            out[share_key] = 0.0
            continue
        if carrier == 'electricity':
            s = 0.0
            for k_low, v in items:
                if any(kw in k_low for kw in kws):
                    s += v
            out[share_key] = s
        else:
            amount = 0.0
            for item in items:
                if keywords.lower() in item[0]:
                    amount = item[1]
            if amount == 0:
                out[share_key] = amount
            else:
                out[share_key] = amount
    return out


def _wide_to_lookup(df: pd.DataFrame, index_name: str, region_name: str = "region") -> pd.DataFrame:
    """
    Turns a wide df (shares in columns) into long lookup: (region, variables) -> value.
    Works whether `index_name` is an index or a column.
    """
    if df.index.name == index_name:
        df = df.reset_index()

    if index_name not in df.columns:
        df = df.reset_index().rename(columns={"index": index_name})

    long = df.melt(
        id_vars=[index_name],
        var_name="variables",
        value_name="value"
    ).rename(columns={index_name: region_name})

    return long


def _voltage_loop(act):
    """
    This function inspects a Brightway electricity market activity and resolves its
    technosphere structure into a dictionary of country-specific technology mixes.
    It supports both:
      - **Direct country-level activities** (non-grouped markets), and
      - **Grouped regional markets** (e.g., European market groups composed of
        country-specific sub-activities).

    The procedure is:
      1. If the activity name does not contain ``"group"``, the function treats the
         activity as a country-level market and directly collects all upstream
         technosphere exchanges as the country’s technology mix.
      2. If the activity is a group market, the function iterates over each
         country-specific sub-activity and extracts its upstream technosphere
         exchanges as a separate country-level mix.
      3. During extraction, composite domestic natural gas supply routes are
         optionally decomposed into onshore and offshore production components
         via ``_treat_domestic_supply``.

    All extracted exchanges are recorded as unnormalized shares or amounts. Any
    subsequent normalization or rebalancing (e.g., by voltage level) is handled
    by downstream processing functions.
    """
    technology_shares = {}
    if 'group' not in act['name']:
        country_data = {}
        for e in act.technosphere():
            name = e.input['name']
            amount = e['amount']
            country_data[name] = amount
        technology_shares[act['location']] = country_data
    else:
        for ex in act.technosphere():
            country_act = ex.input
            loc = country_act['location']
            country_data = {}
            for e in country_act.technosphere():
                name = e.input['name']
                amount = e['amount']
                out = _treat_domestic_supply(name, amount, e)
                if out is not None:
                    country_data = (country_data | out)
                else:
                    country_data[name] = amount
            technology_shares[loc] = country_data
    return technology_shares


def _rescale_methane(data: dict):
    """Normalize methane supply routes so each country's fossil supply mix sums to one.

    Parameters
    ----------
    data : dict
        Nested dictionary with countries as first-level keys and methane supply flows as values.

    Returns
    -------
    dict
        Copy of the input data with selected methane supply flows normalized by country.
    """
    supply_prefixes = (
        'natural gas, high pressure, import from',
        'petroleum and gas production'
    )

    rescaled_data = {}

    for country, flows in data.items():
        supply_keys = [k for k in flows.keys() if k.startswith(supply_prefixes)]

        current_sum = sum(flows[k] for k in supply_keys)

        new_flows = flows.copy()

        if current_sum > 0:
            for k in supply_keys:
                new_flows[k] = flows[k] / current_sum
        else:
            print(f"Warning: No supply flows found for {country} to rescale.")

        rescaled_data[country] = new_flows

    return rescaled_data


def methane_baseline(bw25_project_name: str, database_name: str):
    """
    Build a country-level baseline methane (natural gas) supply mix from a Brightway database.

    This function extracts the technosphere composition of European natural gas markets,
    maps upstream supply routes into a standardized set of scenario variables
    (``"Share|Methane|Route"``), and returns the resulting country-level shares as a dataframe.

    The baseline is assembled from:
      - **Europe without Switzerland:** using the ecoinvent activity
        ``"market group for natural gas, high pressure"`` with location
        ``"Europe without Switzerland"``.
      - **Switzerland (CH):** using the country-specific ecoinvent activity
        ``"market for natural gas, high pressure"`` with location ``"CH"``.

    **Main steps:**
      1. **Define mapping rules:** ``mapping_methane`` provides a keyword-based mapping from
         standardized scenario keys to substrings used to match upstream activity names.
         This includes:
           - Domestic fossil production routes (onshore/offshore),
           - Import routes from specific countries (e.g., GB, NO, RU, DZ, US, NG),
           - Placeholders for non-fossil methane production routes (e.g., membrane,
             amine scrubbing, Sabatier routes), which may remain zero in the baseline
             depending on the underlying database composition.
      2. **Extract upstream mixes:** Use ``_voltage_loop`` to traverse the technosphere of the
         methane market activities and collect country-level upstream contributions.
         (Despite the name, ``_voltage_loop`` is used here as a generic traversal helper.)
      3. **Map to standardized variables:** Apply ``_build_mapped_dict`` / ``_map_country_mix``
         to convert the raw upstream contributions into standardized methane share keys.
      4. **Merge Europe and CH:** Combine the Europe-without-CH and CH results into a single
         country-indexed dataset.
      5. **Assemble output:** Convert the merged dictionary to a dataframe (missing values
         filled with 0.0), indexed by country code.
    """
    bd.projects.set_current(bw25_project_name)
    mapping_methane = {
        "Share|Methane|Membrane": "",
        "Share|Methane|AminoWashing": "",
        "Share|Methane|AmineScrubbing": "",
        "Share|Methane|Swing": "",
        "Share|Methane|SabatierBiological": "",
        "Share|Methane|SabatierElectrochemical": "",
        "Share|Methane|FossilOnshore": "petroleum and gas production, onshore",
        "Share|Methane|FossilOffshore": "petroleum and gas production, offshore",
        "Share|Methane|ImportGB": "from GB",
        "Share|Methane|ImportDE": "from DE",
        "Share|Methane|ImportIT": "from IT",
        "Share|Methane|ImportFR": "from FR",
        "Share|Methane|ImportFI": "from FI",
        "Share|Methane|ImportQA": "from QA",
        "Share|Methane|ImportNO": "from NO",
        "Share|Methane|ImportBE": "from BE",
        "Share|Methane|ImportLY": "from LY",
        "Share|Methane|ImportRU": "from RU",
        "Share|Methane|ImportDZ": "from DZ",
        "Share|Methane|ImportNL": "from NL",
        "Share|Methane|ImportTR": "from TR",
        "Share|Methane|ImportUS": "from US",
        "Share|Methane|ImportNG": "from NG",
    }
    methane_act = [a for a in bd.Database(database_name) if a['name'] == 'market group for natural gas, high pressure'
                   and a['location'] == 'Europe without Switzerland'][0]
    methane_act_ch = [a for a in bd.Database(database_name) if a['name'] == 'market for natural gas, high pressure'
                   and a['location'] == 'CH'][0]

    technology_shares = _voltage_loop(methane_act)
    technology_shares_ch = _voltage_loop(methane_act_ch)
    technology_shares = _redistribute_row_imports(data=technology_shares, keys_to_remove=[
        'natural gas, high pressure, import from EG',
        'natural gas, high pressure, import from PE',
        'natural gas, high pressure, import from TT',
        'natural gas, high pressure, import from SK',
        'natural gas, high pressure, import from AZ',
        'natural gas, high pressure, import from RoE',
        'natural gas, high pressure, import from RO',
        'natural gas, high pressure, import from AT',
        'natural gas, high pressure, import from DK',
        'natural gas, high pressure, import from GR',
        'natural gas, high pressure, import from CH',
        'natural gas, high pressure, import from ES',
        'natural gas, high pressure, import from HU',
    ], default_key='natural gas, high pressure, import from NO')
    technology_shares_ch = _redistribute_row_imports(data=technology_shares_ch, keys_to_remove=[
        'natural gas, high pressure, import from EG',
        'natural gas, high pressure, import from PE',
        'natural gas, high pressure, import from TT',
        'natural gas, high pressure, import from SK',
        'natural gas, high pressure, import from AZ',
        'natural gas, high pressure, import from RoE',
        'natural gas, high pressure, import from RO',
        'natural gas, high pressure, import from AT',
        'natural gas, high pressure, import from DK',
        'natural gas, high pressure, import from GR',
        'natural gas, high pressure, import from CH',
        'natural gas, high pressure, import from ES',
        'natural gas, high pressure, import from HU',
    ], default_key='natural gas, high pressure, import from NO')
    technology_shares = _rescale_methane(data=technology_shares)
    technology_shares_ch = _rescale_methane(data=technology_shares_ch)
    methane_map = {k: v for k, v in mapping_methane.items() if k.startswith("Share|Methane|")}
    methane = _build_mapped_dict(technology_shares, methane_map, 'methane')
    methane_ch = _build_mapped_dict(technology_shares_ch, methane_map, 'methane')
    methane_total = (methane | methane_ch)
    df = (
        pd.DataFrame.from_dict(methane_total, orient="index")
        .fillna(0.0)
        .rename_axis("country")
        .sort_index()
        .sort_index(axis=1)
    )
    row_sums = df.sum(axis=1)
    df = df.div(row_sums, axis=0).fillna(0.0)
    return df


def coal_baseline(database_name: str, bw25_project_name: str, ei_312: bool = False):
    """
    If we use ecoinvent 3.9.1:
    This function extracts the technosphere composition of the ecoinvent activity
    ``"market for hard coal"`` for the region ``"Europe, without Russia and Turkey"``
    and maps selected upstream supply routes to standardized scenario variables of the
    form ``"Share|Coal|Route"``.

    The mapping distinguishes between:
      - **Domestic hard coal extraction/preparation**, and
      - **Imports from specific regions/countries** (e.g., RU, RLA, RNA, AU, ZA, ID),
        as represented by upstream ecoinvent import activities.

    If we use ecoinvent 3.12:
    In this case there is no "Europe, without Russia and Turkey" market but national markets instead.
    1. Redistributing imports from regions unexistent in 3.9.1 (RoW, CZ and PL)
    2. Obtain European shares by ponderating national shares * their contribution to the european market.
    3. Apply a normalization
    """
    bd.projects.set_current(bw25_project_name)
    if not ei_312:
        mapping_coal = {
            "hard coal mine operation and hard coal preparation": "Share|Coal|HardCoal",
            "hard coal, import from RU": "Share|Coal|HardCoalImportsRU",
            "hard coal, import from RLA": "Share|Coal|HardCoalImportsRLA",
            "hard coal, import from RNA": "Share|Coal|HardCoalImportsRNA",
            "hard coal, import from AU": "Share|Coal|HardCoalImportsAU",
            "hard coal, import from ZA": "Share|Coal|HardCoalImportsZA",
            "hard coal, import from ID": "Share|Coal|HardCoalImportsID",
        }
        coal_act = [a for a in bd.Database(database_name) if a['name'] == 'market for hard coal'
                    and a['location'] == 'Europe, without Russia and Turkey'][0]
        out = {}
        for ex in coal_act.technosphere():
            name = ex.input['name']
            if name not in mapping_coal.keys():
                continue
            out_key = mapping_coal[name]
            out[out_key] = ex['amount']
        df = pd.DataFrame.from_dict({'Europe, without Russia and Turkey': out}, orient="index")

    else:
        mapping_coal = {
            "hard coal mine operation and hard coal preparation": "Share|Coal|HardCoal",
            "hard coal, import from RU": "Share|Coal|HardCoalImportsRU",
            "hard coal, import from RLA": "Share|Coal|HardCoalImportsRLA",
            "hard coal, import from RNA": "Share|Coal|HardCoalImportsRNA",
            "hard coal, import from AU": "Share|Coal|HardCoalImportsAU",
            "hard coal, import from ZA": "Share|Coal|HardCoalImportsZA",
            "hard coal, import from ID": "Share|Coal|HardCoalImportsID",
        }
        coal_act = \
        [a for a in bd.Database(database_name) if a['name'] == 'market group for hard coal'
         and a['location'] == 'RER'][0]

        technology_shares = _voltage_loop(coal_act)
        technology_shares = _redistribute_row_imports(data=technology_shares, keys_to_remove=[
        'hard coal, import from RoW',
        'hard coal, import from CZ',
        'hard coal, import from PL'
    ])
        weights_raw = [e for e in coal_act.technosphere()]
        weights = {e.input['location']: e['amount'] for e in weights_raw}

        final_data = {}
        for country, shares in technology_shares.items():
            weight = weights.get(country, 0)
            for tech_key, share_val in shares.items():
                if tech_key in mapping_coal:
                    mapped_name = mapping_coal[tech_key]

                    weighted_val = share_val * weight
                    final_data[mapped_name] = final_data.get(mapped_name, 0) + weighted_val

        final_data_sum = sum(final_data.values())
        if final_data_sum > 0:
            for k in final_data:
                final_data[k] = final_data[k] / final_data_sum

        df = pd.DataFrame.from_dict({'Europe, without Russia and Turkey': final_data}, orient="index")

    return df


def _build_national_electricity_mix(technology_shares_hv_europe,
                                    technology_shares_lv_europe,
                                    technology_shares_mv_europe):
    """
    Calculates the absolute contribution of technologies across all voltage levels
    to the final national electricity consumption mix. This is what we usually understand
    as National Electricity Mix.

    This function performs a "downward" scaling of technology shares. Since ecoinvent
    market data provides shares relative to a specific voltage level, this function
    converts those relative shares into absolute shares of the total low-voltage
    consumption by multiplying them by the relevant transformation factors (gates).

    Args:
        technology_shares_hv_europe (dict): Nested dictionary {region: {tech: share}}
            for high-voltage markets.
        technology_shares_lv_europe (dict): Nested dictionary {region: {tech: share}}
            for low-voltage markets.
        technology_shares_mv_europe (dict): Nested dictionary {region: {tech: share}}
            for medium-voltage markets.

    Returns:
        tuple: A tuple containing:
            - df_techs (pd.DataFrame): The absolute shares of all technologies
              (Production, Cogeneration, Imports, and Waste) for each region.
              The values represent the total mix as seen from the LV consumer.
            - df_transfo (pd.DataFrame): The extracted transformation factors
              (HVMV and MVLV) for each region.

    Scaling Logic:
        The function applies a hierarchical weight based on the physical flow
        of electricity:
        1. **Low Voltage (LV):** Technologies connected directly to LV (like local
           residential solar) are kept at their face value (Weight = 1.0).
        2. **Medium Voltage (MV):** Technologies connected to MV are scaled by
           the MV-to-LV transformation factor (Weight = f_MVLV).
        3. **High Voltage (HV):** Technologies connected to HV (large plants and
           imports) are scaled by both transformation steps
           (Weight = f_MVLV * f_HVMV).

    Validation:
        The function performs a summation check for each region. After scaling, the
        sum of all absolute technology shares across all levels should equal 1.0
        (100% of the electricity mix).
    """

    transfo_rows = []
    for reg in technology_shares_hv_europe.keys():
        transfo_rows.append({
            'country': reg,
            'Share|ElectricityMV|TransformationHVMV': technology_shares_mv_europe[reg][
                'electricity voltage transformation from high to medium voltage'],
            "Share|ElectricityLV|TransformationMVLV": technology_shares_lv_europe[reg]['electricity voltage transformation from medium to low voltage']
        })
    df_transfo = pd.DataFrame(transfo_rows).set_index('country')

    tech_keywords = ['heat and power co-generation', 'electricity production', 'import from',
                     'municipal waste incineration']
    all_reg_results = []

    for reg in technology_shares_hv_europe.keys():
        scaled_shares = {'country': reg}
        f_ml = df_transfo.loc[reg, 'Share|ElectricityLV|TransformationMVLV']
        f_hm = df_transfo.loc[reg, 'Share|ElectricityMV|TransformationHVMV']

        for k, v in technology_shares_lv_europe[reg].items():
            if any(kw in k for kw in tech_keywords):
                scaled_shares[k] = v

        for k, v in technology_shares_mv_europe[reg].items():
            if any(kw in k for kw in tech_keywords):
                scaled_shares[k] = v * f_ml

        for k, v in technology_shares_hv_europe[reg].items():
            if any(kw in k for kw in tech_keywords):
                scaled_shares[k] = v * f_ml * f_hm

        all_reg_results.append(scaled_shares)

    df_techs = pd.DataFrame(all_reg_results).set_index('country').fillna(0)
    row_totals = df_techs.sum(axis=1)
    for region, total in row_totals.items():
        deviation = abs(1 - total)
        if deviation > 0.0001:
            print(f"WARNING: Region {region} sum deviates from 1 by {deviation:.6f} (Total: {total:.6f})")

    return df_techs, df_transfo


def _get_mapped_name(original_key, mapping):
    """Return the standardized mapping name matching an original activity key.

    Parameters
    ----------
    original_key : str
        Original activity or technology name.
    mapping : dict
        Dictionary linking standardized names to substrings used for matching.

    Returns
    -------
    str
        Standardized mapped name, or the original key if no mapping is found.
    """
    for mapped_name, substrings in mapping.items():
        if any(sub in original_key for sub in substrings if sub):
            return mapped_name
    return original_key


def _finalize_and_aggregate(df, mapping):
    """Aggregate columns after mapping original activity names to standardized variables.

    Parameters
    ----------
    df : pd.DataFrame
        Wide table of technology shares.
    mapping : dict
        Dictionary linking standardized names to matching substrings.

    Returns
    -------
    pd.DataFrame
        Wide table with mapped columns grouped and summed.
    """
    col_map = {col: _get_mapped_name(col, mapping) for col in df.columns}
    return df.T.groupby(col_map).sum().T


def _pv_rooftop_split(df_techs_final: pd.DataFrame, commercial_share: float):
    """Split residential rooftop PV between residential LV and commercial MV categories.

    Parameters
    ----------
    df_techs_final : pd.DataFrame
        Electricity technology shares with standardized scenario-variable columns.
    commercial_share : float
        Fraction of residential rooftop PV reassigned to the commercial rooftop PV category.

    Returns
    -------
    pd.DataFrame
        Updated electricity share table with sorted columns and conserved row totals.
    """
    if 'Share|ElectricityLV|SolarPVRoofResidential' in df_techs_final.columns:
        res_val = df_techs_final['Share|ElectricityLV|SolarPVRoofResidential']

        df_techs_final['Share|ElectricityMV|SolarPVRoofCommercial'] = res_val * commercial_share

        df_techs_final['Share|ElectricityLV|SolarPVRoofResidential'] = res_val * (1 - commercial_share)
    else:
        print("Warning: 'Share|ElectricityLV|SolarPVRoofResidential' not found in DataFrame.")

    df_techs_final = df_techs_final.reindex(sorted(df_techs_final.columns), axis=1)

    row_sums = df_techs_final.sum(axis=1)
    for reg, total in row_sums.items():
        if abs(1 - total) > 0.0001:
            print(f"WARNING: Region {reg} total is {total:.6f} after the PV split.")

    return df_techs_final


def _rescale_bottom_up(df_final):
    """Normalize electricity shares from HV to LV and update transformation gates.

    Parameters
    ----------
    df_final : pd.DataFrame
        Electricity technology shares by region and voltage level.

    Returns
    -------
    pd.DataFrame
        Rescaled electricity share table where HV, MV, and LV groups each sum to one.
    """
    hv_techs = [c for c in df_final.columns if "Share|ElectricityHV|" in c and "Transformation" not in c]
    mv_techs = [c for c in df_final.columns if "Share|ElectricityMV|" in c and "Transformation" not in c]
    lv_techs = [c for c in df_final.columns if "Share|ElectricityLV|" in c and "Transformation" not in c]

    hv_sum = df_final[hv_techs].sum(axis=1)
    df_final[hv_techs] = df_final[hv_techs].div(hv_sum, axis=0).fillna(0)

    mv_local_sum = df_final[mv_techs].sum(axis=1)
    df_final['Share|ElectricityMV|TransformationHVMV'] = 1.0 - mv_local_sum

    lv_local_sum = df_final[lv_techs].sum(axis=1)
    df_final['Share|ElectricityLV|TransformationMVLV'] = 1.0 - lv_local_sum

    levels = {
        "HV": hv_techs,
        "MV": mv_techs + ['Share|ElectricityMV|TransformationHVMV'],
        "LV": lv_techs + ['Share|ElectricityLV|TransformationMVLV']
    }

    for level, cols in levels.items():
        total = df_final[cols].sum(axis=1)
        for reg, s in total.items():
            if abs(1 - s) > 0.000001:
                print(f"WARNING: {reg} {level} deviates: {s:.6f}")

    return df_final


def electricity_baseline(database: str, bw25_project_name: str):
    """
    Calculates a consistent baseline of electricity technology shares across voltage levels
    (HV, MV, LV) for European regions using ecoinvent data.

    The function extracts market data for High, Medium, and Low voltage levels, aggregates
    technologies into standardized categories, and ensures mathematical consistency through
    a bottom-up rescaling process where each voltage level's inputs (local production +
    transformation from higher voltages) sum exactly to 1.0.

    Args:
        database (str): Name of the ecoinvent database in the Brightway2 project.
            Defaults to 'ecoinvent-3.12-cutoff'.
        bw25_project_name (str): The Brightway2.5 project name to use.
            Defaults to 'bw25_matrix'.

    Returns:
        pd.DataFrame: A processed DataFrame where:
            - Rows represent regions (ISO codes).
            - Columns represent shares of specific technologies (e.g., 'Share|ElectricityHV|Coal')
              and transformation gates (e.g., 'Share|ElectricityLV|TransformationMVLV').
            - Every voltage level (HV, MV, LV) for every region sums to 1.0.

    Process Workflow:
        1.  **Data Extraction:** Retrieves HV, MV, and LV market group activities for
            'Europe without Switzerland' and 'Switzerland' from the specified database.
        2.  **Initial Rescaling:** Harmonizes the raw ecoinvent shares to ensure baseline
            consistency before mapping (avoidance of electricity production from gas treatment
            in industries).
        3.  **Aggregation:** Groups granular ecoinvent activities into broader technology
            categories (e.g., combining hard coal and lignite into 'Coal') and identifies
            import/export flows.
        4.  **Solar PV Split:** Distributes rooftop solar shares between residential (LV)
            and commercial (MV) levels based on a 56/44 split (Fraunhofer ISE benchmark).
        5.  **Bottom-Up Rescaling:** Executes a final normalization where HV technologies
            are treated as the baseline, and transformation 'gates' (MVLV and HVMV) are
            calculated as residuals of the local technologies at each level.
    """
    electricity_mapping = {
        "Share|ElectricityHV|Coal": ["hard coal", 'lignite', 'peat'],
        "Share|ElectricityHV|CombinedCycle": ["electricity production, natural gas, combined cycle power plant"],
        "Share|ElectricityHV|GasTurbine": ["electricity production, natural gas, conventional power plant"],
        "Share|ElectricityHV|CogenerationGas": ["heat and power co-generation, natural gas"],
        "Share|ElectricityHV|Nuclear": ["nuclear"],
        "Share|ElectricityHV|Oil": [", oil"],
        "Share|ElectricityHV|Geothermal": ["deep geothermal"],
        "Share|ElectricityHV|HydroRunofRiver": ["hydro, run-of-river"],
        "Share|ElectricityHV|HydroReservoir": ["hydro, reservoir"],
        "Share|ElectricityHV|Biomass": ["wood chips"],
        "Share|ElectricityHV|Biogas": ["biogas"],
        "Share|ElectricityHV|WindOnshore": ["onshore"],
        "Share|ElectricityHV|WindOffshore": ["offshore"],
        "Share|ElectricityHV|SolarThermal": ["solar tower", 'parabolic trough'],
        "Share|ElectricityHV|SolarPVOpen": ["570kWp"],
        "Share|ElectricityHV|Hydrogen": [""],
        "Share|ElectricityHV|BatteryHydro": ["pumped storage"],

        **{f"Share|ElectricityHV|Imports{cc}": [f"import from {cc}"] for cc in [
            "ES", "BG", "SE", "AT", "MK", "MD", "HR", "XK", "LU", "GR", "IS", "BA", "EE", "SK", "ME", "LT", "SI", "IE",
            "BE", "RS", "RO", "NL", "UA", "PL", "FR", "GB", "NO", "CZ", "MT", "DK", "IT", "LV", "DE", "PT", "FI", "BY",
            "GI", "AL", "HU", "CH", 'TR', "RU", "MA"
        ]},

        "Share|ElectricityMV|TransformationHVMV": ["from high to medium voltage"],
        "Share|ElectricityMV|SolarPVRoofCommercial": [""],
        "Share|ElectricityMV|Waste": ["municipal waste incineration"],

        "Share|ElectricityLV|TransformationMVLV": ["from medium to low voltage"],
        "Share|ElectricityLV|BatteryChemical": [""],
        "Share|ElectricityLV|SolarPVRoofResidential": ["3kWp"], }


    bd.projects.set_current(bw25_project_name)

    act_hv_europe = [a for a in bd.Database(database) if a['name'] == 'market group for electricity, high voltage' and a[
        'location'] == 'Europe without Switzerland'][0]
    act_mv_europe = [a for a in bd.Database(database) if
              a['name'] == 'market group for electricity, medium voltage' and a[
                  'location'] == 'Europe without Switzerland'][0]
    act_lv_europe = [a for a in bd.Database(database) if
              a['name'] == 'market group for electricity, low voltage' and a[
                  'location'] == 'Europe without Switzerland'][0]
    technology_shares_lv_europe = _voltage_loop(act_lv_europe)
    technology_shares_mv_europe = _voltage_loop(act_mv_europe)
    technology_shares_hv_europe = _voltage_loop(act_hv_europe)

    act_hv_ch = \
        [a for a in bd.Database(database) if a['name'] == 'market for electricity, high voltage' and a[
            'location'] == 'CH'][0]
    act_mv_ch = [a for a in bd.Database(database) if
                 a['name'] == 'market for electricity, medium voltage' and a[
                     'location'] == 'CH'][0]
    act_lv_ch = [a for a in bd.Database(database) if
                 a['name'] == 'market for electricity, low voltage' and a[
                     'location'] == 'CH'][0]
    technology_shares_lv_ch = _voltage_loop(act_lv_ch)
    technology_shares_mv_ch = _voltage_loop(act_mv_ch)
    technology_shares_hv_ch = _voltage_loop(act_hv_ch)

    technology_shares_lv_europe['CH'] = technology_shares_lv_ch['CH']
    technology_shares_mv_europe['CH'] = technology_shares_mv_ch['CH']
    technology_shares_hv_europe['CH'] = technology_shares_hv_ch['CH']

    dicts = {'HV': technology_shares_hv_europe,
             'MV': technology_shares_mv_europe,
             'LV': technology_shares_lv_europe}
    keywords = ['heat and power co-generation', 'electricity production', 'import from', 'voltage transformation',
                'municipal waste incineration']

    for volt, regions in dicts.items():
        for reg, techs in regions.items():
            relevant_keys = [k for k in techs if any(kw in k for kw in keywords)]
            current_sum = sum(techs[k] for k in relevant_keys)

            if current_sum > 0:
                for k in relevant_keys:
                    techs[k] = techs[k] / current_sum

            new_sum = sum(techs[k] for k in relevant_keys)
            if abs(1 - new_sum) > 0.0001:
                print(f"WARNING: {volt} in {reg} deviates by {abs(1 - new_sum):.5f}.")

    df_techs, df_transfo = _build_national_electricity_mix(technology_shares_hv_europe=technology_shares_hv_europe,
                                                          technology_shares_lv_europe=technology_shares_lv_europe,
                                                          technology_shares_mv_europe=technology_shares_mv_europe)

    df_techs_final = _finalize_and_aggregate(df_techs, electricity_mapping)

    row_sums = df_techs_final.sum(axis=1)
    for reg, total in row_sums.items():
        if abs(1 - total) > 0.0001:
            print(f"WARNING: Region {reg} total is {total:.6f}, which deviates > 0.0001 from 1.")

    df_techs_final = _pv_rooftop_split(commercial_share=0.72, df_techs_final=df_techs_final)

    df_final = _rescale_bottom_up(df_techs_final)

    df_final['Share|ElectricityHV|Hydrogen'] = 0.0
    df_final['Share|ElectricityLV|BatteryChemical'] = 0.0
    df_final['Share|ElectricityHV|ImportsIS'] = 0.0
    df_final['Share|ElectricityHV|ImportsGI'] = 0.0

    return df_final


def build_baseline(scenario_data_path, ref_database_name: str, bw25_project_name: str):
    """
    Populate a scenario input table with a 2020 baseline for electricity, methane, and coal. With data from ecoinvent.
    """
    scenario_data = pd.read_csv(scenario_data_path)
    df_methane = methane_baseline(database_name=ref_database_name, bw25_project_name=bw25_project_name)
    df_methane = _wide_to_lookup(df_methane, 'country')
    df_coal = coal_baseline(database_name=ref_database_name, ei_312=True, bw25_project_name=bw25_project_name)
    df_coal = _wide_to_lookup(df_coal, 'country')
    df_electricity = electricity_baseline(database=ref_database_name, bw25_project_name=bw25_project_name)
    df_electricity = _wide_to_lookup(df_electricity, 'country')
    lookup = pd.concat([df_electricity, df_methane, df_coal], ignore_index=True)

    out = scenario_data.merge(lookup, on=["region", "variables"], how="left")
    out["2020"] = out["2020"].fillna(out["value"])
    out = out.drop(columns=["value"])

    in_path = Path(scenario_data_path)
    save_path = in_path.with_name(f"{in_path.stem[:-13]}_BASELINE.csv")

    out.to_csv(save_path, index=False)
    return save_path, out


def _calculate_fossil_and_renewables_shares(group: pd.DataFrame, year: str) -> pd.DataFrame:
    """Calculate fossil, renewable, battery, import, and nuclear shares for one region.

    Parameters
    ----------
    group : pd.DataFrame
        Region-specific subset of the long-format baseline table.
    year : str
        Year column used to calculate category shares.

    Returns
    -------
    pd.Series
        Aggregated shares using the categories defined in ``TECH_MAPPING`` plus imports.
    """
    try:
        trans_mv_lv = group.loc[group['variables'].str.contains('TransformationMVLV'), year].values[0]
        trans_hv_mv = group.loc[group['variables'].str.contains('TransformationHVMV'), year].values[0]
    except IndexError:
        trans_mv_lv, trans_hv_mv = 1.0, 1.0

    regional_results = {k: 0.0 for k in TECH_MAPPING.keys()}
    regional_results['Imports'] = 0.0

    for _, row in group.iterrows():
        var = row['variables']
        val = row[year]

        parts = var.split('|')
        if len(parts) < 3: continue

        level, tech = parts[1], parts[2]

        if tech in ['TransformationHVMV', 'TransformationMVLV']:
            continue

        if level == 'ElectricityLV':
            adj_val = val
        elif level == 'ElectricityMV':
            adj_val = val * trans_mv_lv
        elif level == 'ElectricityHV':
            adj_val = val * trans_hv_mv * trans_mv_lv
        else:
            adj_val = val

        assigned = False
        for category, techs in TECH_MAPPING.items():
            if tech in techs:
                regional_results[category] += adj_val
                assigned = True
                break

        if not assigned and tech.startswith('Imports'):
            regional_results['Imports'] += adj_val

    return pd.Series(regional_results)


def _shares_per_type(df: pd.DataFrame, year: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate electricity baseline shares into broad production categories.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format baseline table with region, variable, and year columns.
    year : str
        Year column used to calculate category shares.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Category shares with imports included, and domestic-only shares rescaled without imports.
    """
    regions_to_delete = [
        'RoE',
        'RER',
        'Europe without Switzerland',
        'Europe, without Russia and Turkey'
    ]
    df_clean = df[df['variables'].str.contains('Electricity', case=False, na=False)]
    df_clean = df_clean[~df_clean['region'].isin(regions_to_delete)]
    results_with_imports_df = df_clean.groupby('region').apply(_calculate_fossil_and_renewables_shares, include_groups=False, year=year)
    results_with_imports_df['Total'] = results_with_imports_df.sum(axis=1)
    domestic_cols = ['Fossils', 'Renewables', 'Batteries', 'Nuclear']
    domestic_sum = results_with_imports_df[domestic_cols].sum(axis=1)
    results_wo_imports_df = results_with_imports_df.copy()
    for col in domestic_cols:
        results_wo_imports_df[col] = results_wo_imports_df[col] / domestic_sum
    results_wo_imports_df['Imports'] = 0.0
    results_wo_imports_df['Total'] = results_wo_imports_df[domestic_cols].sum(axis=1)

    return results_with_imports_df, results_wo_imports_df


def baseline_comparison_with_ember_data(df_ember_raw: pd.DataFrame,
                                        df_baseline: pd.DataFrame,
                                        year: str = '2020') -> pd.DataFrame:
    """
    This is a validation check for the baseline creation. It calculates how the baseline that we've created deviates
    from EMBER's data for the 'latest available data' of the power system in Europe. The comparison is for aggregated
    categories of 'Nuclear', 'Renewables', and 'Fossil'. In general, 'Latest' for 2023, while ecoinvent's 3.12 are from
    2022.
    Positive results: EMBER estimates the values higher than our Ecoinvent's calculations.
    Negative results: EMBER estimates the values lower than our Ecoinvent's calculations.
    """
    necp_latest = df_ember_raw[df_ember_raw['TIME'] == 'Latest'].copy()
    necp_latest['iso_code'] = necp_latest['COUNTRY_NAME'].map(ISO_MAPPING)
    necp_pivoted = necp_latest.pivot(index='iso_code', columns='TYPE', values='VALUE')
    necp_pivoted = necp_pivoted / 100.0

    out_with, out_without = _shares_per_type(df=df_baseline, year=year)

    comparison = out_without.join(necp_pivoted, how='inner')

    comparison['Diff_Nuclear'] = (
            (comparison['Clean share of generation (%)'] - comparison['Renewables share of generation (%)'])
            - comparison['Nuclear']
    )

    comparison['Diff_Renewables'] = (
            comparison['Renewables share of generation (%)']
            - (comparison['Renewables'] + comparison['Batteries'])
    )

    comparison['Diff_Fossils'] = (
            comparison['Fossil share of generation (%)']
            - comparison['Fossils']
    )

    diff_summary = comparison[['Diff_Nuclear', 'Diff_Renewables', 'Diff_Fossils']]
    return diff_summary
