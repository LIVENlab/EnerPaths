"""
Prospective LCI database construction and adaptation utilities.

This module creates the prospective Brightway database used by the framework.
Starting from an ecoinvent database updated with Premise, it performs a series
of modifications, regionalisations, and inventory adaptations to generate a
consistent life cycle inventory (LCI) database suitable for prospective life
cycle assessment.

The implemented adaptations modify existing inventories and create new
activities so that energy carriers, transport, industrial processes, heat
production, and material production are consistent with the scenarios generated
in the previous workflow steps.

Main capabilities
-----------------
- Regionalise inventories to European markets.
- Create new market activities for electricity, methane, hydrogen, heat and
  other energy carriers.
- Adapt transport inventories to prospective fuel mixes and emission factors.
- Create scenario-dependent heat production markets.
- Modify inventories for steel, cement, ammonia, methanol, charcoal and other
  industrial processes.
- Update biosphere exchanges and direct emissions where required.
- Generate feedstock-specific hydrogen and methane markets.
- Build a complete prospective Brightway database ready for LCA calculations.

Typical workflow
----------------
1. Generate a Premise database for the selected year.
2. Apply regionalisation and inventory adaptations.
3. Create scenario-specific market activities.
4. Relink inventories to the newly created markets.

This module constitutes the database-construction stage of the framework,
bridging the scenario definitions with the final prospective life cycle
inventories used for environmental assessment.
"""

import bw2data as bd
import wurst.searching as ws
from premise import NewDatabase
from datapackage import Package
import pickle
import copy
import uuid
import pandas as pd
from pathlib import Path
import json


def regionalise_steel_production(data):
    """
    Steel production routes in premise have a GLO region. By applying this function, we make sure to create a RER
    market that has the appropriate European inputs.
    """
    act_names_to_be_replaced = [
    "iron pellet production",
    "pig iron production, blast furnace, with carbon capture and storage",
    "steel production, blast furnace-basic oxygen furnace, with carbon capture and storage, low-alloyed",
    "pig iron production, top gas recycling-blast furnace",
    "steel production, blast furnace-basic oxygen furnace, with top gas recycling, low-alloyed",
    "pig iron production, blast furnace, with top gas recycling, with carbon capture and storage",
    "steel production, blast furnace-basic oxygen furnace, with top gas recycling, with carbon capture and storage, low-alloyed",
    "pig iron production, by electrowinning",
    "steel production, electrowinning-electric arc furnace, low-alloyed",
    "pig iron production, hydrogen-based direct reduction iron",
    "preheating of iron ore pellets",
    "preheating of hydrogen",
    "steel production, hydrogen-based direct reduction iron-electric arc furnace, low-alloyed",
    "pig iron production, with natural gas-based direct reduction",
    "steel production, natural gas-based direct reduction iron-electric arc furnace, low-alloyed",
    "steel production, natural gas-based direct reduction iron-electric arc furnace, with carbon capture and storage, low-alloyed",
    "pig iron production, with natural gas-based direct reduction, with carbon capture and storage",
    "steel production, blast furnace-basic oxygen furnace, unalloyed",
    "steel production, blast furnace-basic oxygen furnace, with carbon capture and storage, unalloyed",
        "steel production, blast furnace-basic oxygen furnace, with top gas recycling, unalloyed",
        "steel production, blast furnace-basic oxygen furnace, with top gas recycling, with carbon capture and storage, unalloyed",
        "steel production, natural gas-based direct reduction iron-electric arc furnace, unalloyed",
        "steel production, natural gas-based direct reduction iron-electric arc furnace, with carbon capture and storage, unalloyed",
        "steel production, hydrogen-based direct reduction iron-electric arc furnace, unalloyed",
        "steel production, electrowinning-electric arc furnace, unalloyed",
        "carbon dioxide, captured at steel production plant using direct reduction iron, using vacuum pressure swing adsorption"  # NOTE: we assume the CO2 used is the one captured at the steel production plant
]
    acts_to_be_replaced = [a for a in data if a['name'] in act_names_to_be_replaced][2:]
    for act in acts_to_be_replaced:
        new_act = copy.deepcopy(act)
        new_act['location'] = 'RER'
        for prod_ex in ws.production(new_act):
            prod_ex['location'] = 'RER'
        data.append(new_act)

        electricity_map = {
            "high": {
                "names": ["market for electricity, high voltage", "market group for electricity, high voltage"],
                "product": "electricity, high voltage",
            },
            "medium": {
                "names": ["market for electricity, medium voltage", "market group for electricity, medium voltage"],
                "product": "electricity, medium voltage",
            },
            "low": {
                "names": ["market for electricity, low voltage", "market group for electricity, low voltage"],
                "product": "electricity, low voltage",
            },
        }
        for ex in ws.technosphere(new_act):
            ### SUBSTITUTE INPUTS ###
            # electricity
            for level, cfg in electricity_map.items():
                if ex["name"] in cfg["names"]:
                    ex["name"] = f"market group for electricity, {level} voltage"
                    ex["product"] = cfg["product"]
                    ex["location"] = "RER"
                    break

            # natural gas
            if ex["name"] in ['market group for natural gas, high pressure', 'market for natural gas, high pressure']:
                ex['name'] = "market group for natural gas, high pressure"
                ex['product'] = "natural gas, high pressure"
                ex['location'] = "Europe without Switzerland"

            # heat
            elif (
                    any(s in ex["name"] for s in [
                        "heat production,",
                        "market for heat, district or industrial",
                        "market group for heat, district or industrial",
                    ])
                    and "heat, district or industrial" in ex["product"]
            ):
                ex['name'] = "market group for heat, district or industrial, natural gas"
                ex['product'] = "heat, district or industrial, natural gas"
                ex['location'] = "RER"

            elif ( any(s in ex["name"] for s in [
                        'heat production,', 'market heat, central or small-scale',
                        'market group for heat, central or small-scale'
                    ])
                 and "heat, central or small-scale" in ex["product"]):
                ex['name'] = "market group for heat, central or small-scale, natural gas"
                ex['product'] = "heat, central or small-scale, natural gas"
                ex['location'] = "RER"


            ### RELINK ###
            if ex['name'] in act_names_to_be_replaced:
                ex['location'] = 'RER'
            elif ex['name'] == 'market for iron pellet':
                ex['name'] = "iron pellet production"
                ex['location'] = 'RER'
    return data

def _create_copy_and_change_location(act_name: str, act_original_location: str, act_new_location: str, data,
                                     name_addition: str = ''):
    if act_original_location:
        act = [a for a in data if a['name'] == act_name and a['location'] == act_original_location][0]
    else:
        act = [a for a in data if a['name'] == act_name][0]
    act_copy = copy.deepcopy(act)
    new_code = uuid.uuid4().hex
    act_copy['code'] = new_code
    act_copy['location'] = act_new_location
    production_exchange = [ex for ex in act_copy['exchanges'] if ex['type'] == 'production'][0]
    production_exchange['location'] = act_new_location
    if name_addition != '':
        new_name = f"{act_copy['name']}, {name_addition}"
        act_copy['name'] = new_name
        production_exchange['name'] = new_name
    data.append(act_copy)
    return act_copy

def _change_some_technosphere_input(act, old_product: list, new_product: list,
                                    amount_multiplier: float = 1.0):
    """
    :param act: brightway activity
    :param old_product: [name, product, location], OR [name, product]
    :param new_product: [name, product, location]
    :return:
    """
    if len(old_product) == 2: # for any location
        for ex in ws.technosphere(act):
            if ex['name'] == old_product[0] and ex['product'] == old_product[1]:
                ex['name'] = new_product[0]
                ex['product'] = new_product[1]
                ex['location'] = new_product[2]
                ex['amount'] = ex['amount'] * amount_multiplier
    elif len(old_product) == 3: # for a specific location
        for ex in ws.technosphere(act):
            if ex['name'] == old_product[0] and ex['product'] == old_product[1] and ex['location'] == old_product[2]:
                ex['name'] = new_product[0]
                ex['product'] = new_product[1]
                ex['location'] = new_product[2]
                ex['amount'] = ex['amount'] * amount_multiplier

def transport_adaptations(data):
    # passenger aircraft
    # 1. create copy and change location
    for haul_dimension in ['short', 'medium', 'long']:
        passenger_aircraft_act = _create_copy_and_change_location(act_name=f'transport, passenger aircraft, {haul_dimension} haul',
                                         act_new_location='RER', act_original_location=None, data=data)

        # 2. add european kerosene act
        _change_some_technosphere_input(passenger_aircraft_act,
                                        old_product=['market for kerosene', 'kerosene'],
                                        new_product=['market for kerosene (new)', 'kerosene (new)', 'RER'])

    # train passenger, high-speed
    # 1. create copy and change location
    train_passenger_highspeed_act = _create_copy_and_change_location(act_name='transport, passenger train, high-speed',
                                                              act_new_location='RER', act_original_location='FR', data=data)
    # 2. add european electricity mix
    _change_some_technosphere_input(train_passenger_highspeed_act,
                                    old_product=['market for electricity, high voltage (new)', 'electricity, high voltage (new)', 'FR'],
                                    new_product=['market group for electricity, high voltage', 'electricity, high voltage', 'RER'])

    # train passenger
    # 1. create two copies (and change location): one for electricity and the other for diesel
    train_passenger_diesel_act = _create_copy_and_change_location(act_name='transport, passenger train',
                                                                  act_new_location='RER', act_original_location='FR',
                                                                  data=data, name_addition='diesel')
    train_passenger_electricity_act = _create_copy_and_change_location(act_name='transport, passenger train',
                                                                  act_new_location='RER', act_original_location='FR',
                                                                  data=data, name_addition='electricity')

    # 2. add european electricity mix (to electricity act)
    _change_some_technosphere_input(train_passenger_electricity_act,
                                    old_product=['market for electricity, high voltage (new)',
                                                 'electricity, high voltage (new)', 'FR'],
                                    new_product=['market group for electricity, high voltage',
                                                 'electricity, high voltage', 'RER'])

    # 3. calculate current total useful energy (in kWh). Assumptions: (i) 30% diesel efficiency; (ii) LHV: 43 MJ/kg
    useful_energy_kwh_dict = {}
    for ex in ws.technosphere(train_passenger_electricity_act):
        if ex['product'] == 'electricity, high voltage':
            useful_energy_kwh_dict['electricity'] = ex['amount']
        elif ex['product'] == 'diesel (new)':
            useful_energy_kwh_dict['diesel'] = ex['amount'] * 43 * 0.278 * 0.3

    useful_energy_kwh = sum(list(useful_energy_kwh_dict.values()))

    # 4. electricity act: (i) delete biosphere (emissions from diesel burning),
    # (ii) allocate upscale electricity input, (iii) delete diesel
    train_passenger_electricity_act['exchanges'] = [
        ex for ex in train_passenger_electricity_act['exchanges']
        if ex['type'] != 'biosphere' and ex['product'] != 'diesel (new)'
    ]

    train_passenger_electricity_act['exchanges'] = [
        ex for ex in train_passenger_electricity_act['exchanges']
        if not (ex['type'] == 'technosphere' and ex['product'] == 'diesel (new)')
    ]
    for ex in ws.technosphere(train_passenger_electricity_act):
        if ex['product'] == 'electricity, high voltage':
            ex['amount'] = useful_energy_kwh

    # 5. diesel act: (i) upscale diesel input, (ii) reconvert diesel to kg units, (iii) delete electricity
    train_passenger_diesel_act['exchanges'] = [
        ex for ex in train_passenger_diesel_act['exchanges']
        if not (ex['type'] == 'technosphere' and ex['product'] == 'electricity, high voltage (new)')
    ]
    diesel = {}
    for ex in ws.technosphere(train_passenger_diesel_act):
        if ex['product'] == 'diesel (new)':
            diesel['original'] = ex['amount']
            ex['amount'] =  useful_energy_kwh / (0.3 * 43 * 0.278)
            diesel['new'] = ex['amount']

    for ex in ws.biosphere(train_passenger_diesel_act):
        ex['amount'] = ex['amount'] / (diesel['original'] / diesel['new'])

    # scooter gasoline
    # 1. create copy and change location
    scooter_gasoline_act = _create_copy_and_change_location(act_name='transport, Scooter, gasoline, 4-11kW, EURO-3',
                                                                         act_new_location='RER',
                                                                         act_original_location='CH', data=data)
    # 2. change gasoline blend (LHV: 44.2 MJ/kg) for diesel (LHV: 43 MJ/kg). LHV to adjust energy balance (although
    # technically the substitution is not feasible).
    _change_some_technosphere_input(scooter_gasoline_act,
                                        old_product=['fuel supply for gasoline vehicles',
                                                     'gasoline blend', 'CH'],
                                        new_product=['market for diesel (new)',
                                                     'diesel (new)', 'RER'], amount_multiplier=44.2/43)

    # scooter electric
    # 1. create copy and change location
    scooter_electric_act = _create_copy_and_change_location(act_name='transport, Scooter, battery electric, 4-11kW',
                                                            act_new_location='RER',
                                                            act_original_location='CH', data=data)
    # 2. change Swiss electricity for european electricity
    _change_some_technosphere_input(scooter_electric_act,
                                    old_product=['market for electricity, low voltage (new)',
                                                'electricity, low voltage (new)', 'CH'],
                                    new_product=['market group for electricity, low voltage',
                                                 'electricity, low voltage', 'RER'])

    # aircraft, freight
    for haul_dimension in ['short', 'medium', 'long']:
        # 1. create copy and change location
        aircraft_freight_act = _create_copy_and_change_location(act_name=f'transport, freight, aircraft, dedicated freight, {haul_dimension} haul',
                                                                act_new_location='RER',
                                                                act_original_location='GLO', data=data)
        # 2. change kerosene for european kerosene
        _change_some_technosphere_input(aircraft_freight_act,
                                        old_product=['market for kerosene',
                                                    'kerosene'],
                                        new_product=['market for kerosene (new)',
                                                     'kerosene (new)', 'RER'])

    return data


def exchange_input_name(ex):
    inp = ex.get("input")
    if isinstance(inp, dict):
        return inp.get("name", "")
    return ex.get("name", "")


def get_biosphere_exchanges(activity):
    return [
        ex for ex in activity.get("exchanges", [])
        if ex.get("type") == "biosphere"
    ]


def get_co2_total(activity):
    return sum(
        ex["amount"]
        for ex in get_biosphere_exchanges(activity)
        if exchange_input_name(ex) in [
            "Carbon dioxide, fossil",
            "Carbon dioxide, non-fossil",
        ]
    )


def rescale_biosphere_exchange(ex, target_co2, biosphere_adjustment, original_co2_total):
    name = exchange_input_name(ex)

    if name in ["Carbon dioxide, fossil", "Carbon dioxide, non-fossil"]:
        ex["amount"] = target_co2 * ex["amount"] / original_co2_total
    else:
        ex["amount"] = ex["amount"] * biosphere_adjustment


def modify_transport_activity_dict(
    original_activity,
    new_name,
    target_fuel_name,
    target_fuel_amount,
    target_co2,
):
    new_activity = copy.deepcopy(original_activity)
    new_code = uuid.uuid4().hex
    new_activity['code'] = new_code
    new_activity["name"] = new_name
    production_exchange = [ex for ex in new_activity['exchanges'] if ex['type'] == 'production'][0]
    production_exchange['name'] = new_name

    original_co2_total = get_co2_total(new_activity)

    if original_co2_total == 0:
        raise ValueError(f"No CO2 biosphere exchanges found in {new_activity['name']}")

    biosphere_adjustment = target_co2 / original_co2_total

    fuel_exchange_found = False

    for ex in new_activity.get("exchanges", []):
        if ex.get("type") == "production":
            continue

        input_name = exchange_input_name(ex)

        if target_fuel_name in input_name:
            if not fuel_exchange_found:
                ex["amount"] = target_fuel_amount
                fuel_exchange_found = True
            else:
                ex["amount"] = 0

        elif ex.get("type") == "biosphere":
            rescale_biosphere_exchange(
                ex,
                target_co2,
                biosphere_adjustment,
                original_co2_total,
            )

    if not fuel_exchange_found:
        raise ValueError(
            f"Fuel exchange '{target_fuel_name}' not found in {new_activity['name']}"
        )

    return new_activity


def adapt_transport_maritime_air(data: list):
    original_hfo = next(
        a for a in data
        if a["name"] == "transport, freight, sea, container ship"
        and a["location"] == "RER"
    )

    original_diesel = next(
        a for a in data
        if a["name"] == "transport, freight, sea, container ship, powered with diesel"
        and a["location"] == "RER"
    )

    original_aircraft = next(
        a for a in data
        if a["name"] == "transport, freight, aircraft, dedicated freight, long haul"
        and a["location"] == "RER"
    )


    activities_to_create = [
        # Diesel
        (original_diesel, f'{original_diesel["name"]}, intra-EU (new)',
         "diesel production, low-sulfur, petroleum refinery operation", 0.01686, 0.0541),

        (original_diesel, f'{original_diesel["name"]}, extra-EU (new)',
         "diesel production, low-sulfur, petroleum refinery operation", 0.0051, 0.0164),

        (original_diesel, f'{original_diesel["name"]}, inland (new)',
         "diesel production, low-sulfur, petroleum refinery operation", 0.00688095, 0.021),

        (original_diesel, f'{original_diesel["name"]}, coastal (new)',
         "diesel production, low-sulfur, petroleum refinery operation", 0.019785714, 0.0615),

        # HFO
        (original_hfo, f'{original_hfo["name"]}, intra-EU (new)',
         "market group for heavy fuel oil", 0.01255, 0.0377),

        (original_hfo, f'{original_hfo["name"]}, extra-EU (new)',
         "market group for heavy fuel oil", 0.0038, 0.0114),

        (original_hfo, f'{original_hfo["name"]}, coastal (new)',
         "market group for heavy fuel oil", 0.01402597402, 0.0416),

        # Aircraft
        (original_aircraft, f'{original_aircraft["name"]} (new)',
         "market for kerosene (new)", 0.0917, 0.276),
    ]


    for original_activity, new_name, fuel_name, fuel_amount, target_co2 in activities_to_create:
        new_activity = modify_transport_activity_dict(
            original_activity,
            new_name,
            fuel_name,
            fuel_amount,
            target_co2,
        )

        data.append(new_activity)

    return data


def replace_hydrogen_market_inputs(data: list, new_activity: dict):
    old_input_name = "market for hydrogen (new)"

    filter_names = ['kerosene production', 'liquefied petroleum gas production', 'diesel production',
                    'gasoline production', 'RWGS']

    filtered_data = [
        a for a in data
        if any(name in a['name'] for name in filter_names)
    ]

    for activity in filtered_data:
        for ex in activity.get("exchanges", []):
            if (
                ex.get("type") == "technosphere"
                and ex.get("name") == old_input_name
            ):
                ex["name"] = new_activity["name"]
                ex["product"] = new_activity["reference product"]
                ex["code"] = new_activity["code"]
                ex["location"] = new_activity["location"]
                ex["unit"] = new_activity["unit"]

    return data


def electrolysis_hydrogen_production(data: list, rfnb_from_electrolysis: bool):
    # original electrolysis activity
    hydrogen_input = [
            a for a in data
            if a['name'] == 'hydrogen production, gaseous, 30 bar, from PEM electrolysis, from grid electricity'
        ][0]

    # create new market activity
    new_activity = copy.deepcopy(hydrogen_input)

    new_code = uuid.uuid4().hex
    new_activity['code'] = new_code

    new_name = "market for hydrogen, for RFNBO (new)"
    new_activity["name"] = new_name

    # keep production exchange only
    new_activity['exchanges'] = [
            ex for ex in new_activity['exchanges']
            if ex['type'] == 'production'
        ]

    # rename production exchange
    production_exchange = new_activity['exchanges'][0]
    production_exchange['name'] = new_name

    # add technosphere input from original hydrogen activity
    new_exchange = {
            'name': hydrogen_input['name'],
            'product': hydrogen_input['reference product'],
            'unit': hydrogen_input['unit'],
            'location': hydrogen_input['location'],
            'code': hydrogen_input['code'],
            'amount': 1,
            'type': 'technosphere',
        }

    new_activity['exchanges'].append(new_exchange)

    data.append(new_activity)

    if rfnb_from_electrolysis:
        # replace inputs to old market with inputs to new market
        data = replace_hydrogen_market_inputs(data, new_activity)
    return data

def _strip_new_suffix(s: str) -> str:
    return s[:-6] if s.endswith(" (new)") else s


def create_cement_database(source_db: str, source_version:str):
    """
    1. Creates a premise database and updates cement (without efficiency increases since it is scenario 2020).
    This adds the clinker production routes to the database.
    2.  Finds the clinker production routes and changes its location from WEU to RER.
    3. Returns the list cf clinker production routes.
    """
    ndb_cement = NewDatabase(
            scenarios=[
                {"model": "image", "pathway": "SSP2-L", "year": 2020},
            ],
            source_db=source_db,
            source_version=source_version,
            key='tUePmX_S5B8ieZkkM7WUU2CnO8SmShwmAeWK9x2rTFo='
        )
    ndb_cement.update('cement')
    pickle_path = ndb_cement.scenarios[0]['database filepath']
    try:
        with open(pickle_path, "rb") as f:
            data = pickle.load(f)
    except:
        print("There is no pickled database")
    cement = [a for a in data if
              a['reference product'] == 'clinker' and 'clinker production' in a['name'] and a['location'] == 'WEU']
    for a in cement:
        a['location'] = 'RER'
        production_exchange = [e for e in a['exchanges'] if e['type'] == 'production'][0]
        production_exchange['location'] = 'RER'
        for ex in ws.technosphere(a):
            if 'carbon dioxide, captured, at cement production plant,' in ex['name']:
                ex['location'] = 'RER'

    return cement

def _create_heat_acts(filter_string: str, df: pd.DataFrame,
                               location: str, act_name: str, ref_product: str, unit: str, data: dict, district_act,
                               year):
    # technologies to be added
    biomass_act = [a for a in data if a['name'] == 'heat production, wood pellet, at furnace 9kW'
                   and a['location'] == 'Europe without Switzerland'][0]
    if 'Water' in filter_string:
        heat_pump_act = \
        [a for a in data if a['name'] == 'heat, residential, electric storage heater, using electricity from grid'
         and a['location'] == 'CH'][0]
    else:
        heat_pump_act = [a for a in data if a['name'] == 'heat production, at heat pump 30kW, allocation exergy'
                         and a['location'] == 'Europe without Switzerland'][0]
    gas_act = [a for a in data if a['name'] == 'market for heat, central or small-scale, natural gas'
               and a['location'] == 'Europe without Switzerland'][0]
    coal_act = [a for a in data if a['name'] == 'heat production, anthracite, at stove 5-15kW'
                and a['location'] == 'Europe without Switzerland'][0]
    oil_act = \
    [a for a in data if a['name'] == 'heat production, light fuel oil, at boiler 100kW condensing, non-modulating'
     and a['location'] == 'Europe without Switzerland'][0]
    thermal_act = \
        [a for a in data if 'electric, flat plate, multiple dwelling' in a['name']
         and a['location'] == 'CH'][0]

    electricity_heater = [a for a in data if a['name'] == 'heat, residential, electric storage heater, using electricity from grid'
                          and a['location'] == 'RER'][0]

    if filter_string == 'HeatServiceSpace':
        tech_mapping = {
            'Biomass': biomass_act,
            'Electricity': heat_pump_act,
            'ResistanceHeater': electricity_heater,
            'Methane': gas_act,
            'Coal': coal_act,
            'Oil': oil_act,
            'SolarThermal': thermal_act,
            'District': district_act,
        }
    else:
        tech_mapping = {
            'Biomass': biomass_act,
            'Electricity': heat_pump_act,
            'Methane': gas_act,
            'Coal': coal_act,
            'Oil': oil_act,
            'SolarThermal': thermal_act,
            'District': district_act,
        }

    # base act with production process
    code = uuid.uuid4().hex
    act = {'comment': '',
           'exchanges': [
               {'amount': 1.0,
                'loc': 1.0,
                'location': location,
                'name': act_name,
                'product': ref_product,
                'production volume': 1.0,
                'type': 'production',
                'uncertainty type': 0,
                'unit': unit},
           ],
           'location': location,
           'name': act_name,
           'reference product': ref_product,
           'unit': unit,
           'code': code
           }
    # add technosphere exchanges
    df_filtered = df[df['variables'].str.contains(filter_string, na=False)]
    for tech_name, input_act in tech_mapping.items():
        amount = float(df_filtered.loc[
                               df_filtered['variables'].str.contains(tech_name, na=False), str(year)
                           ].item())
        new_exchange = {
            'amount': amount,
            'loc': amount,
            'location': input_act['location'],
            'name': input_act['name'],
            'product': input_act['reference product'],
            'production volume': 0.0,
            'type': 'technosphere',
            'uncertainty type': 0,
            'unit': input_act['unit'],
        }
        act['exchanges'].append(new_exchange)
    return act

def heat_acts_adaptation(data, pkgs_dict):
    # 1. change market for heat district
    heat_district_act = [a for a in data if a['name'] == 'market for heat, district or industrial (new)'][0]
    for ex in ws.technosphere(heat_district_act):
        if 'hard coal' in ex['name']:
            ex['location'] = 'DE'
        elif 'waste incineration' in ex['name']:
            ex['location'] = 'CH'
        elif 'wood chips' in ex['name']:
            ex['location'] = 'CH'

    for pkg_file, pkg in pkgs_dict.items():
        if pkg_file == 'baseline':
            name = 'baseline'
            year = 2020
        else:
            # 1. name
            name = Path(pkg_file).stem.split('_')[-1]
            year = 2050

        # 2. take data from scenario data
        resource = pkg.get_resource('scenario_data')
        df = pd.DataFrame(resource.read(), columns=resource.headers)

        # 3. add_acts
        # HouseholdsSpace
        act = _create_heat_acts(filter_string='HeatHouseholdsSpace', df=df,
                          location='RER', act_name=f'market for heat, for households space heating, {name} (new)',
                          ref_product=f'heat, for households space heating, {name} (new)',
                          unit='megajoule', data=data, year=year, district_act=heat_district_act)
        data.append(act)

        # HouseholdsWater
        act = _create_heat_acts(filter_string='HeatHouseholdsWater', df=df,
                                location='RER', act_name=f'market for heat, for households water heating, {name} (new)',
                                ref_product=f'heat, for households water heating, {name} (new)',
                                unit='megajoule', data=data, year=year, district_act=heat_district_act)
        data.append(act)

        # ServiceSpace
        act = _create_heat_acts(filter_string='HeatServiceSpace', df=df,
                                location='RER', act_name=f'market for heat, for service space heating, {name} (new)',
                                ref_product=f'heat, for service space heating, {name} (new)',
                                unit='megajoule', data=data, year=year, district_act=heat_district_act)
        data.append(act)

        # ServiceWater
        act = _create_heat_acts(filter_string='HeatServiceWater', df=df,
                                location='RER', act_name=f'market for heat, for service water heating, {name} (new)',
                                ref_product=f'heat, for service water heating, {name} (new)',
                                unit='megajoule', data=data, year=year, district_act=heat_district_act)
        data.append(act)
    return data

def create_cement_acts(data: list):
    # cement portland and class II/A (less clinker, similar properties)
    target_acts = [a for a in data if 'cement' in a['reference product']
                   and a['location'] == 'Europe without Switzerland' and
                   (a['name'] == 'cement production, Portland' or
                    a['name'] == 'cement production, CEM II/A')]
    clinker_acts = [a for a in data if a['reference product'] == 'clinker' and
                    a['location'] == 'RER']

    for act in target_acts:
        for clinker_type in clinker_acts:
            act_copy = copy.deepcopy(act)
            new_uuid = uuid.uuid4()
            act_copy['code'] = new_uuid

            # modify name
            name_addition_list = clinker_type['name'].split(',')
            if len(name_addition_list) == 1:
                name_addition = 'conventional clinker'
            elif len(name_addition_list) == 3:
                name_addition = 'efficient clinker'
            else:
                name_addition = f'{name_addition_list[2][1:]} clinker, {name_addition_list[3][1:]}'
            act_copy['name'] = f"{act_copy['name']}, {name_addition}"
            production_exchange = list(ws.production(act_copy))[0]
            production_exchange['product'] = f"{act_copy['reference product']}, {name_addition}"
            act_copy['reference product'] = f"{act_copy['reference product']}, {name_addition}"
            # change clinker type
            for ex in ws.technosphere(act_copy):
                if ex['product'] == 'clinker':
                    ex['location'] = clinker_type['location']
                    ex['name'] = clinker_type['name']
            # append to database
            data.append(act_copy)
    return data

def adapt_clinker_and_steel(data: list):
    """
    1. Make heat for clinker traceable
    2. Use the European coal
    """
    clinker_acts = [a for a in data if 'clinker production' in a['name'] and a['location'] == 'RER']
    for a in clinker_acts:
        for ex in ws.technosphere(a):
            if ex['product'] == 'hard coal':
                ex['location'] = 'Europe, without Russia and Turkey'
            elif ex['product'] == 'heavy fuel oil' or ex['product'] == 'light fuel oil':
                ex['product'] = 'heat, district or industrial, other than natural gas'
                ex['name'] = 'heat production, heavy fuel oil, at industrial furnace 1MW'
                ex['location'] = 'Europe without Switzerland'
                ex['unit'] = 'megajoule'
                ex['amount'] = ex['amount'] * 39.16

    steel_eaf = [a for a in data if a['name'] == 'steel production, electric, low-alloyed'
                 and a['location'] == 'Europe without Switzerland and Austria'][0]
    for ex in ws.technosphere(steel_eaf):
        if ex['product'] == 'hard coal':
            ex['location'] = 'Europe, without Russia and Turkey'
    return data

def adapt_ammonia_act(data: list):
    ammonia_act = [a for a in data if a['name'] == 'ammonia production, hydrogen from electrolysis'][0]
    new_act = copy.deepcopy(ammonia_act)
    new_act['location'] = 'RER'
    production_exchange = list(ws.production(new_act))[0]
    production_exchange['location'] = 'RER'
    new_uuid = uuid.uuid4()
    new_act['code'] = new_uuid
    for ex in ws.technosphere(new_act):
        if ex['product'] == 'electricity, high voltage':
            ex['location'] = 'RER'
    data.append(new_act)

    ammonia_act = [a for a in data if a['name'] == 'ammonia production, steam reforming, liquid'
                   and a['location'] == 'RER w/o RU' and a['reference product'] == 'ammonia, anhydrous, liquid'][0]
    for ex in ws.technosphere(ammonia_act):
        if ex['product'] == 'heat, district or industrial, natural gas':
            ex['product'] = 'heat, district or industrial (new)'
            ex['name'] = 'market for heat, district or industrial (new)'
    return data


def adapt_charcoal(data: list):
    act = [a for a in data if a['name'] == 'charcoal production'][0]
    new_act = copy.deepcopy(act)
    new_act['location'] = 'RER'
    production_exchange = list(ws.production(new_act))[0]
    production_exchange['location'] = 'RER'
    new_uuid = uuid.uuid4()
    new_act['code'] = new_uuid
    for ex in ws.technosphere(new_act):
        if ex['product'] == 'electricity, medium voltage':
            ex['location'] = 'RER'
        elif ex['product'] == 'heat, central or small-scale, other than natural gas':
            ex['name'] = 'market for heat, district or industrial (new)'
            ex['product'] = 'heat, district or industrial (new)'
            ex['location'] = 'Europe without Switzerland'
        elif ex['product'] == 'cleft timber, measured as dry mass':
            ex['location'] = 'Europe without Switzerland'

    data.append(new_act)

    # substitute
    coal = [a for a in data if a['name'] == 'market for coal, for energy uses (new)'][0]
    lignite = [a for a in data if a['name'] == 'market for lignite, for energy uses (new)'][0]
    for ex in ws.technosphere(coal):
        if 'charcoal production' in ex['product']:
            ex['location'] = 'RER'
    for ex in ws.technosphere(lignite):
        if 'charcoal production' in ex['product']:
            ex['location'] = 'RER'

    return data

def adapt_methanol_act(data: list):
    # ---- methanol, from natural gas ---- #
    methanol_act = [a for a in data if a['name'] == 'methanol production' and a['location'] == 'GLO'][0]
    new_act = copy.deepcopy(methanol_act)
    new_act['location'] = 'RER'
    production_exchange = list(ws.production(new_act))[0]
    production_exchange['location'] = 'RER'
    new_uuid = uuid.uuid4()
    new_act['code'] = new_uuid

    substitutable_products = ['electricity, medium voltage', 'heat, district or industrial, natural gas']
    for ex in ws.technosphere(new_act):
        if ex['product'] in substitutable_products:
            ex['location'] = 'RER'
        elif ex['product'] == 'natural gas, high pressure':
            ex['location'] = 'Europe without Switzerland'

    data.append(new_act)

    print('Substituting GLO methanol production for RER in market for methanol (new)')
    market_for_methanol = [a for a in data if a['name'] == 'market for methanol (new)'][0]
    for ex in ws.technosphere(market_for_methanol):
        if ex['product'] == 'methanol' and ex['name'] == 'methanol production':
            ex['location'] = 'RER'

    # fix: methanol synthesis, hydrogen from coal gasification should come from RoW (not RER)
    methanol_coal_gasification = [a for a in data if
                                  a['name'] == 'methanol synthesis, hydrogen from coal gasification' and
                                  a['location'] == 'RoW'][0]
    for ex in ws.technosphere(methanol_coal_gasification):
        if ex['product'] == 'hydrogen, gaseous (new)':
            ex['location'] = 'RoW'
            ex['product'] = 'hydrogen, gaseous, low pressure'
            ex['name'] = 'hydrogen production, coal gasification'


    # ---- methanol, from biomass ---- #
    # 1. ensure that methanol from biomass is CH and not RoW
    methanol_act = [a for a in data if a['name'] == 'market for methanol (new)'][0]
    for ex in ws.technosphere(methanol_act):
        if ex['name'] == 'methanol production, from synthetic gas' and ex['location'] == 'RoW':
            ex['location'] = 'CH'
    return data


def _steel_filter_and_rescale(exchange_list, target_name, exclude_locations):
    # 1. Identify the relevant exchanges
    targets = [ex for ex in exchange_list if ex.get('name') == target_name]

    if not targets:
        return exchange_list

    # 2. Calculate the original total amount
    original_total = sum(ex['amount'] for ex in targets)

    # 3. Filter out the excluded locations
    remaining = [ex for ex in targets if ex.get('location') not in exclude_locations]

    if not remaining:
        print(f"Warning: All exchanges for '{target_name}' were filtered out.")
        return [ex for ex in exchange_list if ex.get('name') != target_name]

    # 4. Calculate new total and rescaling factor
    new_total = sum(ex['amount'] for ex in remaining)
    rescale_factor = original_total / new_total if new_total != 0 else 0

    # 5. Apply rescaling to the remaining items
    for ex in remaining:
        ex['amount'] *= rescale_factor
        # Also update 'loc' if it needs to match 'amount'
        if 'loc' in ex:
            ex['loc'] = ex['amount']

    # 6. Reconstruct the list: keep non-targets + the rescaled remaining targets
    others = [ex for ex in exchange_list if ex.get('name') != target_name]
    return others + remaining


def adapt_steel_act(data: list):
    steel_act = [a for a in data if a['name'] == 'market for steel, low-alloyed' and a['location'] == 'GLO'][0]
    new_act = copy.deepcopy(steel_act)
    new_name = 'market for steel, low-alloyed (without Europe)'
    new_act['name'] = new_name
    production_exchange = list(ws.production(new_act))[0]
    production_exchange['name'] = new_name
    new_uuid = uuid.uuid4()
    new_act['code'] = new_uuid

    original_exchanges = new_act['exchanges']
    exchanges = _steel_filter_and_rescale(
        original_exchanges,
        "steel production, electric, low-alloyed",
        ['Europe without Switzerland and Austria', 'CH', 'AT']
    )

    exchanges = _steel_filter_and_rescale(
        exchanges,
        "steel production, converter, low-alloyed",
        ['RER']
    )
    new_act['exchanges'] = exchanges

    data.append(new_act)

    return data


def _add_copied_exchanges_to_act(biosphere, technosphere, act):
    for e in biosphere:
        exchange_dict = e.as_dict()
        exchange_dict_copy = copy.deepcopy(exchange_dict)
        new_exchange_dict = {}
        for key in ['uncertainty type', 'loc', 'amount', 'type', 'production volume', 'name', 'unit']:
            try:
                new_exchange_dict[key] = exchange_dict_copy[key]
            except:
                pass

        new_exchange_dict['categories'] = e.input['categories']
        act['exchanges'].append(new_exchange_dict)

    for e in technosphere:
        exchange_dict = e.as_dict()
        exchange_dict_copy = copy.deepcopy(exchange_dict)
        new_exchange_dict = {}
        if 'market for electricity,' in e.input['name']:
            name = f"{e.input['name']} (new)"
            product = f'{e.input["reference product"]} (new)'
        elif 'market for natural gas, high pressure' in e.input['name']:
            name = 'market for methane, high pressure (new)'
            product = 'methane, high pressure (new)'
        elif 'market for heat, district' in e.input['name']:
            name = 'market for heat, district or industrial (new)'
            product = 'heat, district or industrial (new)'
        else:
            name = e.input['name']
            product = e.input['reference product']
        for key in ['uncertainty type', 'loc', 'amount', 'type', 'production volume', 'unit']:
            try:
                new_exchange_dict[key] = exchange_dict_copy[key]
            except:
                pass
        new_exchange_dict['product'] = product
        new_exchange_dict['name'] = name
        new_exchange_dict['location'] = e.input['location']
        act['exchanges'].append(new_exchange_dict)


def add_losses_and_network_electricity(new_electricity_acts, base_database: str):
    """
    reference_database: last updated Ecoinvent database we want to take the technosphere data from
    base_database: base Ecoinvent database we are using for the modelling. We will take the biosphere data from it.

    Note that we cannot take the biosphere data from the reference_database, as there might be flows inexistent in biosphere3
    """
    for act in new_electricity_acts:
        # 1. find the original equivalent in the reference database
        try:
            ecoinvent_act = [a for a in bd.Database(base_database) if
                             a['name'] == act['name'][:-6] and a['reference product'] == act['reference product'][:-6]
                             and a['location'] == act['location']][0]
        except:
            print(f'{act["name"][:-6]} [{act["location"]}] is not in {base_database}')
            continue

        # 2. copy the biosphere, and find in the technosphere: itself, transmission, sulfur hexafluoride
        biosphere = [e for e in ecoinvent_act.biosphere()]
        technosphere = [e for e in ecoinvent_act.technosphere() if e.input['name'] == ecoinvent_act['name']
                        or 'transmission' in e.input['name'] or 'sulfur' in e.input['name']]
        # 3. add the copied exchanges to act
        _add_copied_exchanges_to_act(biosphere, technosphere, act)


def add_losses_and_pipeline_gas(base_database: str, data: list):
    """
        reference_database: last updated Ecoinvent database we want to take the technosphere data from
        base_database: base Ecoinvent database we are using for the modelling. We will take the biosphere data from it.

        Note that we cannot take the biosphere data from the reference_database, as there might be flows inexistent in biosphere3
        """
    nat_gas_acts = [a for a in data if '(new)' in a['name'] and 'methane' in a['name']]
    for act in nat_gas_acts:
        # 1. find the original equivalent in the reference database
        try:
            ecoinvent_act = [a for a in bd.Database(base_database) if
                         a['name'] == 'market for natural gas, high pressure' and a['location'] == act['location']][0]
        except:
            print(f'market for natural gas, high pressure [{act["location"]}] is not in {base_database}')
            continue
        # 2. copy the biosphere, and find in the technosphere: itself, pipeline, electricity, heat
        biosphere = [e for e in ecoinvent_act.biosphere()]
        technosphere = [e for e in ecoinvent_act.technosphere() if e.input['name'] == ecoinvent_act['name']
                        or 'pipeline' in e.input['name'] or 'electricity' in e.input['name']
                        or 'heat' in e.input['name']]
        # 3. add the copied exchanges to act
        _add_copied_exchanges_to_act(biosphere, technosphere, act)


def add_losses_and_land_coal(base_database: str, data: list):
    """
        reference_database: last updated Ecoinvent database we want to take the technosphere data from
        base_database: base Ecoinvent database we are using for the modelling. We will take the biosphere data from it.

        Note that we cannot take the biosphere data from the reference_database, as there might be flows inexistent in biosphere3
        """
    coal_act = [a for a in data if '(new)' in a['name'] and 'coal' in a['name']][0]
    # 1. find the original equivalent in the reference database
    ecoinvent_act = [a for a in bd.Database(base_database) if
                         a['name'] == 'market for hard coal' and a['location'] == 'Europe, without Russia and Turkey'][0]
    # 2. copy the biosphere, and find in the technosphere: itself, electricity
    biosphere = [e for e in ecoinvent_act.biosphere()]
    technosphere = [e for e in ecoinvent_act.technosphere() if e.input['name'] == ecoinvent_act['name']
                        or 'electricity' in e.input['name'] or 'transport' in e.input['name']]
    # 3. add the copied exchanges to act
    _add_copied_exchanges_to_act(biosphere, technosphere, coal_act)


def _update_biosphere(transport_act, fuel_act_name: str, data: list, transport_type: str):
    """
    - CO2: maintain the amount. Move biomass, H2, and methanol CO2 to non-fossil.
           - H2-derived fuels: fossil/non-fossil split is determined from 'market for hydrogen (new)' inputs.
           - Limitation: in case there is H2 from natural gas, it treats it as 100% fossil, although it may have
                         significant amount of biomethane.
    - CO: same as CO2.
    - PMs: eliminated by 50% in planes. For road activities, we consider 10% of PMs come from fuel combustion.
      We eliminate 25% (of the non-fossil diesel) of this 10%. This is because synthetic
      and biomass fuels are aromatic-free.
    - SO2: we treat synthetic and biomass as sulfur-free.
    """

    fuel_configs = {
        'diesel': {
            'names': {'market for diesel (new)'},
            'partial_names': ['market group for diesel'],
            'location': 'RER',
            'pm_reduction': 0.25
        },
        'kerosene': {
            'names': {'market for kerosene (new)'},
            'partial_names': [],
            'location': None,
            'pm_reduction': 0.50
        }
    }

    if fuel_act_name not in fuel_configs:
        raise ValueError(f"Unsupported fuel type: {fuel_act_name}")

    config = fuel_configs[fuel_act_name]

    fuel_acts = [
        a for a in data
        if a['name'] in config['names']
        or (
            any(p in a['name'] for p in config['partial_names'])
            and a['location'] == config['location']
        )
    ]

    hydrogen_acts = [
        a for a in data
        if a['name'] == 'market for hydrogen (new)'
    ]

    # Hydrogen production route classification
    h2_non_fossil_keywords = [
        'hydrogen production, gaseous, 25 bar, from gasification of woody biomass in entrained flow gasifier, with ccs',
        'hydrogen production, gaseous, 25 bar, from gasification of woody biomass in entrained flow gasifier',
        'hydrogen production, gaseous, 30 bar, from pem electrolysis, from grid electricity',
    ]

    h2_fossil_keywords = [
        'hydrogen production, steam methane reforming',
        'hydrogen production, auto-thermal reforming',
        'hydrogen production, coal gasification, with ccs',
        'hydrogen production, coal gasification',
    ]

    h2_amounts = {'fossil': 0.0, 'non_fossil': 0.0}

    for h2_act in hydrogen_acts:
        for exc in h2_act['exchanges']:
            if exc.get('type') == 'technosphere':
                name = exc['name'].lower()

                if any(k in name for k in h2_non_fossil_keywords):
                    h2_amounts['non_fossil'] += exc['amount']
                elif any(k in name for k in h2_fossil_keywords):
                    h2_amounts['fossil'] += exc['amount']

    h2_total = h2_amounts['fossil'] + h2_amounts['non_fossil']

    if h2_total > 0:
        h2_fossil_share = h2_amounts['fossil'] / h2_total
        h2_non_fossil_share = h2_amounts['non_fossil'] / h2_total
    else:
        # Conservative fallback: unknown hydrogen is treated as fossil
        h2_fossil_share = 1.0
        h2_non_fossil_share = 0.0

    pm_reduction_val = config['pm_reduction']

    amounts = {
        k: 0.0 for k in [
            'fossil',
            'methanol',
            'biomass',
            'nat_gas',
            'h2_direct'
        ]
    }

    for fuel_act in fuel_acts:
        for exc in fuel_act['exchanges']:
            if exc.get('type') == 'technosphere':
                name = exc['name'].lower()

                if 'petroleum refinery operation' in name:
                    amounts['fossil'] += exc['amount']

                elif 'production, from methanol, hydrogen from electrolysis, co2 from dac, energy allocation' in name:
                    amounts['methanol'] += exc['amount']

                elif 'production, via fischer-tropsch, from forest residues, energy allocation' in name:
                    amounts['biomass'] += exc['amount']

                elif 'production, synthetic, fischer tropsch process, from natural gas, energy allocation' in name:
                    amounts['nat_gas'] += exc['amount']

                elif 'production, synthetic, fischer tropsch process, hydrogen from electrolysis, energy allocation' in name:
                    amounts['h2_direct'] += exc['amount']

    total_amount = sum(amounts.values())

    if total_amount > 0:
        shares = {k: v / total_amount for k, v in amounts.items()}
    else:
        shares = {k: 0.0 for k in amounts}

    # Split direct H2-derived synthetic fuel according to hydrogen market
    h2_direct_fossil = shares['h2_direct'] * h2_fossil_share
    h2_direct_non_fossil = shares['h2_direct'] * h2_non_fossil_share

    fossil_c_fraction = (
        shares['fossil']
        + shares['nat_gas']
        + h2_direct_fossil
    )

    non_fossil_c_fraction = (
        shares['methanol']
        + shares['biomass']
        + h2_direct_non_fossil
    )

    # Safety normalization in case of small numerical inconsistencies
    total_c_fraction = fossil_c_fraction + non_fossil_c_fraction

    if total_c_fraction > 0:
        fossil_c_fraction /= total_c_fraction
        non_fossil_c_fraction /= total_c_fraction

    new_exchanges = []
    updated_exchanges = []

    for exc in transport_act['exchanges']:
        if exc.get('type') != 'biosphere':
            updated_exchanges.append(exc)
            continue

        e = exc.copy()
        name = e['name']

        # CO2 & CO logic
        if name in ['Carbon dioxide, fossil', 'Carbon monoxide, fossil']:
            orig_amount = e['amount']

            e['amount'] = orig_amount * fossil_c_fraction

            new_exchanges.append({
                **e,
                'name': name.replace('fossil', 'non-fossil'),
                'amount': orig_amount * non_fossil_c_fraction
            })

        # PM logic
        elif 'Particulate' in name:
            fuel_pm_scaling = (
                fossil_c_fraction
                + non_fossil_c_fraction * (1.0 - pm_reduction_val)
            )

            if transport_type == 'road':
                e['amount'] *= 0.9 + 0.1 * fuel_pm_scaling
            else:
                e['amount'] *= fuel_pm_scaling

        # SO2 logic
        elif name == 'Sulfur dioxide':
            e['amount'] *= fossil_c_fraction

        updated_exchanges.append(e)

    transport_act['exchanges'] = updated_exchanges + new_exchanges


def find_lci_act_in_raw_db(lci_data, data):
    lci = [a for a in data if
           a['name'] == lci_data['name'] and a['location'] == lci_data['location']
           and a['reference product'] == lci_data['product']][0]
    return lci

def adapt_direct_emissions_transport(demand_data_path: str, data: list):
    """
    Adapt direct emissions of all transport activity demands that require diesel or kerosene:
        - CO2: maintain the amount. Move biomass, H2, and methanol CO2 to non-fossil.
          LIMITATION: it treats CO2 emissions from H2 as if they all came from DAC, which is not directly True.
        - CO: same approach as CO2.
        - PMs: eliminated by 50% in planes. For road activities, we consider 10% of PMs come from fuel combustion.
          We eliminate 25% (of the non-fossil diesel) of this 10%. This is because synthetic
          and biomass fuels are aromatic-free.
        - SO2: we treat synthetic and biomass as sulfur-free.
    """
    # transport acts
    with open(demand_data_path, "r", encoding="utf-8") as f:
        demand_data = json.load(f)
    for sector_name, sector_data in demand_data.items():
        if sector_name != 'transport':
            continue
        for act_name, act_data in sector_data.items():
            if act_data['carrier'] not in ['diesel', 'kerosene']:
                continue
            lci_data = act_data['lci']
            act = find_lci_act_in_raw_db(lci_data, data)
            _update_biosphere(transport_act=act, data=data, fuel_act_name=act_data['carrier'],
                              transport_type=act_data['type'])


def adaptations_heat_pump(data: list):
    # adapt heat pump inventory to a COP = 3
    heat_pump_act = [a for a in data if a['name'] == 'heat production, at heat pump 30kW, allocation exergy'
                     and a['location'] == 'Europe without Switzerland'][0]
    for ex in ws.technosphere(heat_pump_act):
        if 'electricity' in ex['product']:
            ex['amount'] = 0.27777777 / 3  # assumption COP = 3

    # adapt electric heater efficiency to 0.9 and change electricity mix to Europe
    heater_act = [a for a in data if a['name'] == 'heat, residential, electric storage heater, using electricity from grid'
                     and a['location'] == 'CH'][0]
    for ex in ws.technosphere(heater_act):
        if 'electricity' in ex['product']:
            ex['amount'] = ex['amount'] * 0.9
            ex['product'] = 'electricity, low voltage'
            ex['name'] = 'market group for electricity, low voltage'
            ex['location'] = 'Europe without Switzerland'

    return data

def create_electric_heater(data: list):
    # adapt electric heater efficiency to 100% and change electricity mix to Europe
    heater_act = \
    [a for a in data if a['name'] == 'heat, residential, electric storage heater, using electricity from grid'
     and a['location'] == 'CH'][0]
    new_act = copy.deepcopy(heater_act)
    new_act['location'] = 'RER'
    production_exchange = list(ws.production(new_act))[0]
    production_exchange['location'] = 'RER'
    new_uuid = uuid.uuid4()
    new_act['code'] = new_uuid
    for ex in ws.technosphere(heater_act):
        if 'electricity' in ex['product']:
            ex['amount'] = 0.277777777777777
            ex['product'] = 'electricity, low voltage'
            ex['name'] = 'market group for electricity, low voltage'
            ex['location'] = 'Europe without Switzerland'

    data.append(new_act)

    return data


def adapt_heat_production_with_coal_and_oil(data: list):
    # change coal input from RU to Europe
    coal_act = [a for a in data if a['name'] == 'heat production, anthracite, at stove 5-15kW'
               and a['location'] == 'Europe without Switzerland'][0]
    for ex in ws.technosphere(coal_act):
        if ex['product'] == 'hard coal':
            ex['name'] = 'market for coal, for energy uses (new)'
            ex['location'] = 'Europe, without Russia and Turkey'
            ex['product'] = 'coal (new)'

    # change efficiency to 90% in oil act
    oil_act = [a for a in data if a['name'] == 'heat production, light fuel oil, at boiler 100kW condensing, non-modulating'
               and a['location'] == 'Europe without Switzerland'][0]
    for ex in ws.technosphere(oil_act):
        if ex['product'] == 'light fuel oil':
            ex['amount'] = 0.026

    return data


def adapt_ship_container(data: list):
    # create RER copy of bilge oil transport
    ship_container_act = [a for a in data if a['name'] == 'transport, freight, sea, container ship'
                and a['location'] == 'GLO'][0]
    new_act = copy.deepcopy(ship_container_act)
    new_act['location'] = 'RER'
    production_exchange = list(ws.production(new_act))[0]
    production_exchange['location'] = 'RER'
    new_uuid = uuid.uuid4()
    new_act['code'] = new_uuid

    # change heavy fuel oil input (all european)
    for ex in ws.technosphere(new_act):
        if ex['product'] == 'heavy fuel oil':
            ex['name'] = 'market group for heavy fuel oil'
            ex['location'] = 'RER'

    # change emission inventory (ref: https://www.climatiq.io/data/emission-factor/60bb0ec0-4749-46e5-a455-61ac251f9916)
    # in heavy fuel oil act and in diesel act
    diesel_act = [a for a in data if a['name'] == 'transport, freight, sea, container ship, powered with diesel'
                and a['location'] == 'RER'][0]
    for act in [diesel_act, new_act]:
        for ex in ws.biosphere(act):
            if 'Carbon dioxide' in ex['name']:
                ex['amount'] = 0.01592
            elif 'Methane' in ex['name']:
                ex['amount'] = 0.0000007
            elif 'Dinitrogen monoxide' in ex['name']:
                ex['amount'] = 0.000000728

    data.append(new_act)
    return data


def adapt_coking(data: list):
    coking_market_act = [a for a in data if a['name'] == 'market for coke' and a['location'] == 'GLO'][0]
    new_act = copy.deepcopy(coking_market_act)
    new_act['location'] = 'RER'
    new_act['name'] = 'heat, from coke'
    new_act['reference product'] = 'heat, from coke'
    production_exchange = list(ws.production(new_act))[0]
    production_exchange['location'] = 'RER'
    production_exchange['product'] = 'heat, from coke'
    production_exchange['name'] = 'heat, from coke'
    new_uuid = uuid.uuid4()
    new_act['code'] = new_uuid
    for ex in ws.technosphere(new_act):
        if ex['product'] == 'coke':
            ex['location'] = 'DE'
            ex['name'] = 'coking'
        elif 'transport, freight train' in ex['product'] or 'transport, freight, light commercial vehicle' in ex['product']:
            ex['location'] = 'RER'

    data.append(new_act)

    # relink European
    for a in data:
        if a['location'] in ['RER', 'CH', 'Europe without Switzerland', 'IAI Area, EU27 & EFTA']:
            for ex in ws.technosphere(a):
                if ex['name'] == 'market for coke':
                    ex['name'] = 'heat, from coke'
                    ex['location'] = 'RER'
                    ex['product'] = 'heat, from coke'
    return data


def hydrogen_and_methane_feedstock(data: list):
    #### hydrogen
    hydrogen_act = [a for a in data if a['name'] == 'market for hydrogen (new)'][0]

    new_h2_act = copy.deepcopy(hydrogen_act)
    new_h2_act['name'] = 'market for hydrogen, as feedstock (new)'
    new_h2_act['reference product'] = 'hydrogen, gaseous, as feedstock (new)'
    production_exchange = list(ws.production(new_h2_act))[0]
    production_exchange['name'] = 'market for hydrogen, as feedstock (new)'
    production_exchange['product'] = 'hydrogen, gaseous, as feedstock (new)'
    new_uuid = uuid.uuid4()
    new_h2_act['code'] = new_uuid

    data.append(new_h2_act)

    # relink European
    exclude_list = ['carbon monoxide', 'diesel production', 'electricity, residential', 'gasoline production',
            'heat production', 'heat, residential', 'hydrogen storage', 'hydrogen supply',
            'hydrogen, used in a fuel cell', 'kerosene production', 'liquefied petroleum gas', 'methane,',
            'methanol synthesis', 'syngas,', 'transport,']
    filtered_a = [
        item for item in data
        if not any(word in item['name'] for word in exclude_list)
    ]
    for a in filtered_a:
        for ex in ws.technosphere(a):
            if ex['name'] == 'market for hydrogen (new)':
                ex['name'] = 'market for hydrogen, as feedstock (new)'
                ex['product'] = 'hydrogen, gaseous, as feedstock (new)'

    ####### methane
    # national markets
    methane_acts = [a for a in data if a['name'] == 'market for methane, high pressure (new)']
    for a in methane_acts:
        new_ch4_act = copy.deepcopy(a)
        new_ch4_act['name'] = 'market for methane, high pressure, as feedstock (new)'
        new_ch4_act['reference product'] = 'methane, high pressure, as feedstock (new)'
        production_exchange = list(ws.production(new_ch4_act))[0]
        production_exchange['name'] = 'market for methane, high pressure, as feedstock (new)'
        production_exchange['product'] = 'methane, high pressure, as feedstock (new)'
        new_uuid = uuid.uuid4()
        new_ch4_act['code'] = new_uuid
        data.append(new_ch4_act)

    # european market
    methane_act = [a for a in data if a['name'] == 'market group for natural gas, high pressure'
                   and a['location'] == 'Europe without Switzerland'][0]
    new_ch4_act = copy.deepcopy(methane_act)
    new_ch4_act['name'] = 'market group for methane, as feedstock (new)'
    new_ch4_act['reference product'] = 'methane, high pressure, as feedstock (new)'
    production_exchange = list(ws.production(new_ch4_act))[0]
    production_exchange['name'] = 'market group for methane, as feedstock (new)'
    production_exchange['product'] = 'methane, high pressure, as feedstock (new)'
    new_uuid = uuid.uuid4()
    new_ch4_act['code'] = new_uuid
    # relink inputs
    for ex in ws.technosphere(new_ch4_act):
        ex['name'] = 'market for methane, high pressure, as feedstock (new)'
        ex['product'] = 'methane, high pressure, as feedstock (new)'
    data.append(new_ch4_act)

    # create methane heat act copy (new) to keep track of it later
    heat_act = [a for a in data if a['name'] == 'heat production, natural gas, at industrial furnace >100kW'
                and a['location'] == 'Europe without Switzerland'][0]
    new_heat_act = copy.deepcopy(heat_act)
    new_heat_act['name'] = 'heat production, natural gas, at industrial furnace >100kW (new)'
    new_heat_act['reference product'] = 'heat, industry, natural gas (new)'
    production_exchange = list(ws.production(new_heat_act))[0]
    production_exchange['name'] = 'heat production, natural gas, at industrial furnace >100kW (new)'
    production_exchange['product'] = 'heat, industry, natural gas (new)'
    new_uuid = uuid.uuid4()
    new_heat_act['code'] = new_uuid
    data.append(new_heat_act)

    # relink upstream
    maintain_list = ['electricity production', 'heat and power co-generation', 'market group for natural gas',
                    'natural gas, high pressure, import', 'transport, pipeline', 'kerosene production',
                    'hydrogen production', 'heavy fuel oil production', 'diesel production', 'market for heat',
                    'naphta production', 'natural gas production', 'petroleum coke production',
                    'petroleum refinery operation', 'syngas production', 'transport, ', 'mine operation', 'heat production, '
                    'natural gas pressure reduction', 'compressed gas,', 'primary zinc production',
                    'market for methane, high pressure (new)', 'natural gas pressure reduction, from high to low pressure',
                    'natural gas, burned in gas turbine', 'biomethane production', 'heat production,', 'biomethane pressure reduction',
                          'mixed natural gas and biomethane',
                          'drying, natural gas', 'sweetening', 'pig iron', 'sulfate pulp', 'steel production,', 'paper', 'rare earth oxides', 'roof tile',
                       'containerboard',
                       'iron sinter', 'clay brick', 'cast iron', 'cabin, for lorry', 'graphite purification',
                       'clinker production', 'corrugated', 'folding boxboard', 'paper', 'carton', 'glass',
                       'iron-nickel',
                       'quicklime', 'tires and wheels'
                    ]
    heat_exclusion_list = ['electricity production', 'heat and power co-generation', 'market group for natural gas',
                    'natural gas, high pressure, import', 'transport, pipeline', 'kerosene production',
                    'hydrogen production', 'heavy fuel oil production', 'diesel production', 'market for heat',
                    'naphta production', 'natural gas production', 'petroleum coke production',
                    'petroleum refinery operation', 'syngas production', 'transport, ', 'mine operation', 'heat production, '
                    'natural gas pressure reduction', 'compressed gas,', 'primary zinc production',
                    'market for methane, high pressure (new)', 'natural gas pressure reduction, from high to low pressure',
                    'natural gas, burned in gas turbine', 'biomethane production', 'heat production,', 'biomethane pressure reduction',
                          'mixed natural gas and biomethane',
                          'drying, natural gas', 'sweetening']

    filtered_a = [
        item for item in data
        if not any(word in item['name'] for word in maintain_list)
    ]

    for a in filtered_a:
        for ex in ws.technosphere(a):
            if ex['name'] == 'market for methane, high pressure (new)':
                ex['name'] = 'market for methane, high pressure, as feedstock (new)'
                ex['product'] = 'methane, high pressure, as feedstock (new)'
            elif (ex['name'] == 'market group for natural gas, high pressure' and
                  ex['location'] == 'Europe without Switzerland'):
                ex['name'] = 'market group for methane, as feedstock (new)'
                ex['product'] = 'methane, high pressure, as feedstock (new)'

    filtered_b = [item for item in data
        if not any(word in item['name'] for word in heat_exclusion_list)]

    for b in filtered_b:
        for ex in ws.technosphere(b):
            if ex['name'] == 'market for methane, high pressure (new)':
                ex['name'] = 'heat production, natural gas, at industrial furnace >100kW (new)'
                ex['product'] = 'heat, industry, natural gas (new)'
                ex['unit'] = 'megajoule'
                ex['location'] = 'Europe without Switzerland'
                ex['amount'] = ex['amount'] / 0.02721547521650791
            elif (ex['name'] == 'market group for natural gas, high pressure' and
                  ex['location'] == 'Europe without Switzerland'):
                ex['name'] = 'heat production, natural gas, at industrial furnace >100kW (new)'
                ex['product'] = 'heat, industry, natural gas (new)'
                ex['unit'] = 'megajoule'
                ex['location'] = 'Europe without Switzerland'
                ex['amount'] = ex['amount'] / 0.02721547521650791

    return data

def fix_methane_locations(data: list):
    methane_acts = [a for a in data if a['name'] == 'market for methane, high pressure (new)']
    for a in methane_acts:
        for ex in ws.technosphere(a):
            if 'petroleum and gas production' in ex['name'] and ex['location'] != a['location']:
                ex['location'] = 'DE'
            elif 'import' in ex['name'] and ex['location'] == 'RoW':
                ex['location'] = 'RoE'
            elif ex['name'] == 'natural gas, burned in gas turbine' and ex['location'] == 'RoW':
                ex['location'] = 'RoE'
    return data


def fix_location_biogas_swing(data: list):
    market_for_methane = [a for a in data if 'market for methane,' in a['name']]
    for a in market_for_methane:
        for ex in ws.technosphere(a):
            if ex['name'] == 'biogas purification to biomethane by pressure swing adsorption':
                ex['location'] = 'CH'
    return data


def avoid_double_accounting(data: list) -> list:
    eu_locations = {
        'RER', 'Europe', "AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "ES", "FI",
        "FR", "GR", "HR", "HU", "IE", "IT", "LT", "LU", "LV", "MT",
        "NL", "PL", "PT", "RO", "SE", "SI", "SK"
    }
    european_acts = [
        a for a in data
        if a.get('location') in eu_locations or 'Europe' in a['location'] or 'RER' in a['location']
    ]

    # product acts
    steel_acts = [a for a in data if 'market for steel,' in a['name'] and 'chromium steel' not in a['name']]
    cement_acts = [a for a in data if 'market for cement,' in a['name']]
    methanol_acts = [a for a in data if a['name'] == 'market for methanol (new)']
    ammonia_acts = [a for a in data if a['name'] == 'market for ammonia, anhydrous, liquid']
    freight_transport = [a for a in data if 'market for transport, freight,' in a['name']]
    car_transport = [a for a in data if a['name'] == 'market for transport, passenger car']
    all_acts = steel_acts + cement_acts + methanol_acts + ammonia_acts + freight_transport + car_transport
    target_identifiers = {(a['name'], a['reference product'], a['location']) for a in all_acts}

    # 1. remove methanol, ammonia, cement and steel produced anywhere from European acts
    for act in european_acts:
        act['exchanges'] = [
            ex for ex in act['exchanges']
            if not (
                    ex.get('type') == 'technosphere' and
                    (ex['name'], ex['product'], ex['location']) in target_identifiers
            )
        ]

    # 2. remove ammonia and cement produced in Europe from any other act
    european_cement_acts = [a for a in cement_acts if a['location'] == 'Europe without Switzerland']
    target_identifiers = {(a['name'], a['reference product'], a['location']) for a in european_cement_acts}
    target_identifiers.add(('market for ammonia, anhydrous, liquid', 'ammonia, anhydrous, liquid', 'RER'))
    for act in data:
        act['exchanges'] = [
            ex for ex in act['exchanges']
            if not (
                    ex.get('type') == 'technosphere' and
                    (ex.get('name'), ex.get('product'), ex.get('location')) in target_identifiers
            )
        ]

    return data


def unlink_support_technosphere(data: list) -> list:
    """
    Objective: unlink transport and infrastructure from the energy system.
    It will delete links between all exchanges that have unit = 'unit' (infrastructure),
    and unit = 'ton kilometer' (transport).
    Uranium production is an exception. It has unit = 'unit' despite not being an infrastructure. We exclude them
    from the unlink.
    """
    target_units = {"unit", "ton kilometer", "kilometer"}

    target_activities = {
        ("market for road", "GLO"),
        ("market for road maintenance", "RoW"),
        ("market for road maintenance", "RER"),
        ("road construction", "CH"),
        ("passenger car production, diesel", None),
    }

    for act in data:
        act["exchanges"] = [
            ex for ex in act["exchanges"]
            if not (
                    ex.get("type") == "technosphere"
                    and (
                            (
                                    ex.get("unit") in target_units
                                    and "uranium" not in ex.get("name", "")
                            )
                            or (
                                    (ex.get("name"), ex.get("location")) in target_activities
                                    or (ex.get("name"), None) in target_activities
                            )
                    )
            )
        ]

    return data


def unlink_feedstock_acts(data: list) -> list:
    """
    Objective: unlink EC as feedstock activities (coal, methane, hydrogen, oil)
    For methane and hydrogen: we unlink their acts to any other act.
    For oil, we take the basic chemicals in the database (ethylene and propylene) and remove all their biosphere inputs.
    Moreover, we remove the links for pitch production, sulfur production and white spirit production.
    """
    # propylene
    propylene = [a for a in data if a['name'] == 'propylene production' and a['location'] == 'RER'][0]
    # ethylene
    ethylene = [a for a in data if a['name'] == 'ethylene production, average' and a['location'] == 'RER'][0]
    # combined
    propylene['exchanges'] = [
            ex for ex in propylene['exchanges']
            if ex.get('type') == 'production'
        ]
    ethylene['exchanges'] = [
            ex for ex in ethylene['exchanges']
            if ex.get('type') == 'production'
        ]
    # products of petroleum refinery
    oil_names = ['white spirit production, petroleum refinery operation',
                    'sulfur production, petroleum refinery operation',
                    'pitch production, petroleum refinery operation',
                    ]
    other_names = ['market for hydrogen, as feedstock (new)',
                   'market for methane, high pressure, as feedstock (new)',
                   'market group for methane, as feedstock (new)']
    for a in data:
        a['exchanges'] = [
            ex for ex in a['exchanges']
            if not (
                    ex.get('type') == 'technosphere' and (
                    (
                            ex.get('name') in oil_names and
                            ex.get('location') == 'Europe without Switzerland'
                    ) or (
                            ex.get('name') == 'market for hard coal' and
                            ex.get('location') == 'Europe, without Russia and Turkey'
                    ) or (
                            ex.get('name') in other_names
                    )
            )
            )
        ]
    return data


def electricity_mix_subs(data: list):
    voltages = ["high", "medium", "low"]

    all_voltages = [
        a for a in data
        if any(
            a["name"] == f"market for electricity, {v} voltage (new)"
            and a["reference product"] == f"electricity, {v} voltage (new)"
            for v in voltages
        )
    ]

    acts_to_be_replaced = []
    for act in all_voltages:
        name_wo_new_suffix = _strip_new_suffix(act['name'])
        product_wo_new_suffix = _strip_new_suffix(act['reference product'])
        act_to_be_replaced = [a for a in data if
                              a['name'] == name_wo_new_suffix and a['reference product'] == product_wo_new_suffix and a[
                                  'location'] == act['location']]
        acts_to_be_replaced.append(act_to_be_replaced[0])

    counter = 0
    for replaceable_act in acts_to_be_replaced:
        replacing_act = all_voltages[counter]
        for act in data:
            for exchange in ws.technosphere(act):
                if exchange['product'] == replaceable_act['reference product'] and exchange['name'] == replaceable_act[
                    'name'] and exchange['unit'] == replaceable_act['unit'] and exchange['location'] == replaceable_act[
                    'location']:
                    if not exchange['name'] == act['name']:
                        exchange['product'] = replacing_act['reference product']
                        exchange['name'] = replacing_act['name']
        counter += 1

    return data, all_voltages


def natural_gas_mix_subs(data: list):
    locations = [
        "AT", "BE", "CH", "CZ", "DE", "DK", "ES", "FI", "FR", "GB", "GR", "HU", "IE", "IT",
        "NL", "NO", "PL", "RO", "SE", "SK", "RoE"
    ]
    acts_to_be_replaced = [a for a in data if
                           a['name'] == 'market for natural gas, high pressure' and a['location'] in locations]
    for replaceable_act in acts_to_be_replaced:
        for act in data:
            for exchange in ws.technosphere(act):
                if (exchange['product'] == replaceable_act['reference product'] and
                        exchange['name'] == replaceable_act['name'] and
                        exchange['unit'] == replaceable_act['unit'] and
                        exchange['location'] == replaceable_act['location']):
                    if not exchange['name'] == act['name']:
                        exchange['product'] = 'methane, high pressure (new)'
                        exchange['name'] = 'market for methane, high pressure (new)'
    return data


def biomass_substitution(data: list):
    # 1. Calculate LHV of new market:
    new_biomass_act = [a for a in data if a['name'] == 'market for biomass, used as fuel (new)'][0]
    forest_act = False
    chips_act = False
    for ex in ws.technosphere(new_biomass_act):
        if ex['name'] == 'supply of forest residue':
            forest_heat = ex['amount'] * 19
            forest_act = True
        elif ex['name'] == 'market for wood chips, wet, measured as dry mass':
            chips_heat = ex['amount'] * 16.2
            chips_act = True
    if not forest_act:
        forest_heat = 0
    if not chips_act:
        chips_heat = 0
    new_biomass_act_lhv = forest_heat + chips_heat
    # 2. replace acts
    locations = ['CH', 'Europe without Switzerland']
    acts_to_be_replaced_wet = [a for a in data if a['name'] == 'market for wood chips, wet, measured as dry mass' and a[
        'location'] in locations]
    acts_to_be_replaced_dry = [a for a in data if a['name'] == 'market for wood chips, dry, measured as dry mass' and a[
        'location'] == 'RER']
    acts_to_be_replaced_pellet = [a for a in data if a['name'] == 'market for wood pellet, measured as dry mass' and a[
        'location'] == 'RER']
    acts_to_be_replaced = acts_to_be_replaced_wet + acts_to_be_replaced_dry + acts_to_be_replaced_pellet

    indirect_energy_acts = ['ethanol production', 'synthetic natural gas', 'biomethane production', 'syngas',
                            'hydrogen production']
    energy_data = [
        a for a in data
        if (
                ('heat' in a['reference product'] and 'megajoule' in a['unit'])
                or ('electricity, high voltage' in a['reference product'] and 'kilowatt hour' in a['unit'])
                or any(name in a['name'] for name in indirect_energy_acts)
        )
    ]
    replacement_names = {
        'market for wood chips, wet, measured as dry mass',
        'market for wood chips, dry, measured as dry mass',
        'market for wood pellet, measured as dry mass',
    }

    factor = 16.2 / new_biomass_act_lhv

    for replaceable_act in acts_to_be_replaced:
        for act in energy_data:
            for exchange in ws.technosphere(act):
                matches_exchange = (
                        exchange['product'] == replaceable_act['reference product']
                        and exchange['name'] == replaceable_act['name']
                        and exchange['unit'] == replaceable_act['unit']
                )

                if matches_exchange and replaceable_act['name'] in replacement_names:
                    exchange['product'] = 'biomass, used as fuel (new)'
                    exchange['name'] = 'market for biomass, used as fuel (new)'
                    exchange['location'] = 'Europe without Switzerland'
                    exchange['amount'] *= factor
    return data


def coal_and_lignite_substitution(data: list):
    """
       Substitute conventional hard coal and lignite exchanges in energy-related
       activities with new fossil/biogenic blended fuel markets while preserving
       delivered thermal energy.

       The function performs two main operations:

       1. Calculate the lower heating value (LHV) of the new fuel markets:
          - "market for coal, for energy uses (new)"
          - "market for lignite, for energy uses (new)"

          The LHV is calculated from the weighted contribution of their
          technosphere inputs:
          - hard coal: 26.4 MJ/kg
          - lignite: 11 MJ/kg
          - charcoal: 28.4 MJ/kg

       2. Replace exchanges in heat and electricity activities:
          - conventional hard coal markets are replaced by the new coal market
          - conventional lignite markets are replaced by the new lignite market

          Exchange amounts are rescaled according to the ratio between the
          original fuel LHV and the calculated LHV of the new market so that
          equivalent energy input is maintained."""

    def get_activity(name, reference_product=None, location=None):
        matches = [
            a for a in data
            if a["name"] == name
            and (reference_product is None or a["reference product"] == reference_product)
            and (location is None or a["location"] == location)
        ]
        if not matches:
            raise ValueError(f"Activity not found: {name}")
        return matches[0]

    def calculate_market_lhv(activity, fossil_name, fossil_lhv):
        total_lhv = 0

        for ex in ws.technosphere(activity):
            if ex["name"] == fossil_name:
                total_lhv += ex["amount"] * fossil_lhv

            elif ex['product'] == 'hard coal':
                total_lhv += ex["amount"] * fossil_lhv

            elif ex["product"] == "charcoal":
                total_lhv += ex["amount"] * 28.4

        if total_lhv == 0:
            raise ValueError(f"Calculated LHV is zero for {activity['name']}")

        return total_lhv

    # New markets
    new_lignite_act = get_activity("market for lignite, for energy uses (new)")
    new_coal_act = get_activity("market for coal, for energy uses (new)")

    new_lignite_act_lhv = calculate_market_lhv(
        new_lignite_act,
        fossil_name="market for lignite",
        fossil_lhv=11,
    )

    new_coal_act_lhv = calculate_market_lhv(
        new_coal_act,
        fossil_name="market for hard coal",
        fossil_lhv=26.4,
    )

    # Old markets to replace
    coal_act = get_activity(
        name="market for hard coal",
        reference_product="hard coal",
        location="Europe, without Russia and Turkey",
    )

    lignite_act = get_activity(
        name="market for lignite",
        reference_product="lignite",
        location="RER",
    )

    replacements = {
        "market for hard coal": {
            "old_activity": coal_act,
            "new_product": "coal (new)",
            "new_name": "market for coal, for energy uses (new)",
            "new_location": "Europe, without Russia and Turkey",
            "old_lhv": 26.4,
            "new_lhv": new_coal_act_lhv,
        },
        "market for lignite": {
            "old_activity": lignite_act,
            "new_product": "lignite (new)",
            "new_name": "market for lignite, for energy uses (new)",
            "new_location": "RER",
            "old_lhv": 11,
            "new_lhv": new_lignite_act_lhv,
        },
    }

    energy_data = [
        a for a in data
        if (
            (
                "heat" in a["reference product"]
                and ("heat" in a["name"] or "electricity" in a["name"])
            )
            or (
                "electricity" in a["reference product"]
                and ("heat" in a["name"] or "electricity" in a["name"])
            )
        )
    ]

    for act in energy_data:
        for exchange in ws.technosphere(act):
            for replacement in replacements.values():
                old = replacement["old_activity"]

                is_target_exchange = (
                    exchange["product"] == old["reference product"]
                    and exchange["name"] == old["name"]
                    and exchange["unit"] == old["unit"]
                    and exchange["location"] == old["location"]
                )

                if is_target_exchange:
                    exchange["product"] = replacement["new_product"]
                    exchange["name"] = replacement["new_name"]
                    exchange["location"] = replacement["new_location"]
                    exchange["amount"] *= replacement["old_lhv"] / replacement["new_lhv"]

    return data


def syn_gas_substitution(data: list):
    """
    1. Replace all existing technosphere inputs of the syngas-from-natural-gas activity (RER) with a single natural gas
    market input, using the sum of the previous input amounts as the new amount.
    2. In Swiss synthetic-gas-from-wood activities, replace wood-chip inputs with the newly defined biomass fuel market.
    """
    syngas_act = [a for a in data if a['name'] == 'syngas production, from natural gas' and a['location'] == 'RER'
                  and a['reference product'] == 'syngas, from natural gas'][0]
    input_amounts = []
    for ex in ws.technosphere(syngas_act):
        input_amounts.append(ex['amount'])
    inputs_sum = sum(input_amounts)
    new_exchanges = [ex for ex in syngas_act['exchanges'] if ex['type'] != 'technosphere']
    syngas_act['exchanges'] = new_exchanges
    syngas_act['exchanges'].append({'amount': inputs_sum,
                                    'comment': 'It should be low pressure, but we prefer location representativeness',
                                    'location': 'Europe without Switzerland',
                                    'name': 'market group for natural gas, high pressure',
                                    'product': 'natural gas, high pressure',
                                    'reference product': 'natural gas, high pressure',
                                    'type': 'technosphere',
                                    'uncertainty type': 0,
                                    'unit': 'cubic meter'})
    # change input of synthetic gas (from wood) for market for biomass (new)
    syn_gas_acts = [a for a in data if 'synthetic gas production, from wood' in a['name'] and a['location'] == 'CH']
    for a in syn_gas_acts:
        for ex in ws.technosphere(a):
            if 'market for wood chips' in ex['name']:
                ex['name'] = 'market for biomass, used as fuel (new)'
                ex['location'] = 'Europe without Switzerland'
                ex['product'] = 'biomass, used as fuel (new)'
    return data


def liquid_fuels_substitution(data: list):
    """
    Substitution of diesel (low-sulfur), diesel, kerosene, and biodisel
    """
    # low-sulfur
    locations = ['Europe without Switzerland', 'CH']
    acts_to_be_replaced = [a for a in data if
                           (a['name'] == 'market for diesel, low-sulfur' or a['name'] == 'market for diesel')
                           and a['location'] in locations]
    for replaceable_act in acts_to_be_replaced:
        for act in data:
            for exchange in ws.technosphere(act):
                if (exchange['product'] == replaceable_act['reference product'] and
                        exchange['name'] == replaceable_act['name'] and
                        exchange['unit'] == replaceable_act['unit'] and
                        exchange['location'] == replaceable_act['location']):
                    if not exchange['name'] == act['name']:
                        exchange['product'] = 'diesel (new)'
                        exchange['name'] = 'market for diesel (new)'
                        exchange['location'] = 'RER'
    # biodiesel
    act = [a for a in data if
           a['name'] == 'biodiesel production, via Fischer-Tropsch, from forest residues, energy allocation'][0]
    for ex in ws.technosphere(act):
        if ex['name'] == 'supply of forest residue':
            ex['name'] = 'market for biomass, used as fuel (new)'
            ex['location'] = 'Europe without Switzerland'
            ex['product'] = 'biomass, used as fuel (new)'
    # kerosene
    act = [a for a in data if
           a['name'] == 'kerosene production, via Fischer-Tropsch, from forest residues, energy allocation'][0]
    for ex in ws.technosphere(act):
        if ex['name'] == 'supply of forest residue':
            ex['name'] = 'market for biomass, used as fuel (new)'
            ex['location'] = 'Europe without Switzerland'
            ex['product'] = 'biomass, used as fuel (new)'
    # diesel: ensure diesel is European
    act = [a for a in data if
           a['name'] == 'market for diesel (new)'][0]
    for ex in ws.technosphere(act):
        if ex['name'] == 'diesel production, petroleum refinery operation':
            ex['location'] = 'Europe without Switzerland'
    # kerosene: ensure kerosene is European
    act = [a for a in data if
           a['name'] == 'market for kerosene (new)'][0]
    for ex in ws.technosphere(act):
        if ex['name'] == 'kerosene production, petroleum refinery operation':
            ex['location'] = 'Europe without Switzerland'


def relink_scooter_road_inputs(data: list):
    """
    Relink road construction and road maintenance inputs in scooter transport
    activities before the database is written to Brightway.

    The function modifies the raw database list `data` directly.

    For gasoline and battery-electric scooter transport activities in RER:
    - road maintenance inputs are replaced by "market for road maintenance" (RER)
    - road construction inputs are replaced by "market for road" (GLO)
    - the road maintenance amount is recalculated using the original correction factor

    Parameters
    ----------
    data : list
        List of Brightway-style activity dictionaries before database import.

    Returns
    -------
    list
        Modified dataset with corrected scooter road infrastructure inputs.
    """

    road_maintenance_amount = 0.00026542 * 0.000113 / 0.00091139

    road_construction_input = {
        "name": "market for road",
        "product": "road",
        "reference product": "road",
        "location": "GLO",
    }

    road_maintenance_input = {
        "name": "market for road maintenance",
        "product": "road maintenance",
        "reference product": "road maintenance",
        "location": "RER",
    }

    scooter_names = {
        "transport, Scooter, gasoline, 4-11kW, EURO-3",
        "transport, Scooter, battery electric, 4-11kW",
    }

    for act in data:
        if act.get("name") in scooter_names and act.get("location") == "RER":
            for ex in act.get("exchanges", []):
                if ex.get("type") != "technosphere":
                    continue

                if ex.get("name") == "road maintenance":
                    ex.update(road_maintenance_input)
                    ex["amount"] = road_maintenance_amount

                elif ex.get("name") == "road construction":
                    ex.update(road_construction_input)

    return data


def change_fuel_diesel_ship(data: list):
    """
    Relink low-sulfur diesel inputs in container ship freight transport
    activities to the RER market group for low-sulfur diesel.

    Parameters
    ----------
    data : list
        List of Brightway-style activity dictionaries.

    Returns
    -------
    list
        Modified dataset where selected ship diesel inputs are relinked.
    """

    acts = [
        a for a in data
        if "transport, freight, sea, container ship, powered with diesel" in a["name"]
    ]

    for act in acts:
        for ex in ws.technosphere(act):
            if ex.get("type") == "technosphere" and ex.get("product") == "diesel, low-sulfur":
                ex["name"] = "market group for diesel, low-sulfur"
                ex["location"] = "RER"
                ex["product"] = "diesel, low-sulfur"

    return data


def create_custom_database(output_database_name: str,
                           year: int,
                           external_scenario_json_path,
                           bw25_project_name: str,
                           demand_data_path: str,
                           other_scenario_jsons_list: list = [],
                           avoid_double_counting: bool = False,
                           unlink_supporting_technosphere: bool = False,
                           unlink_feedstocks: bool = False,
                           base_database: str = "cutoff391",
                           source_version: str = "3.9.1"
                           ):
    """
    1. Creates a new database using premise 'external' without writing it.
    2. Creates steel markets in Europe (from the GLO ones).
    3. Creates clinker production routes in Europe (RER)
    3. Makes the substitutions (unlink old for new acts) for electricity, natural gas, biomass, coal, and syn gas.
    4. Writes the new brightway database. We are still missing the application of WindTrace
    """
    bd.projects.set_current(bw25_project_name)
    pkg = Package(external_scenario_json_path)

    external_scenario = [
        {"scenario": "Business As Usual", "data": pkg},
    ]
    ndb = NewDatabase(
        scenarios=[
            {
                "model": "image",
                "pathway": "SSP2-L",
                "year": year,
                "external scenarios": external_scenario,
            }
        ],
        source_db=base_database,
        source_version=source_version,
        key="tUePmX_S5B8ieZkkM7WUU2CnO8SmShwmAeWK9x2rTFo=",
    )
    ndb.update("external")

    pickle_path = ndb.scenarios[0]['database filepath']
    try:
        with open(pickle_path, "rb") as f:
            data = pickle.load(f)
    except:
        print("There is no pickled database")

    # european production routes for cement
    print('Creating European production routes for cement')
    cement = create_cement_database(source_version=source_version, source_db=base_database)
    # add clinker inventories to the main database
    for a in cement:
        data.append(a)

    # delete "World" markets
    data = [a for a in data if a['location'] != 'World']

    ########## CARRIER PRODUCTION ADAPTATIONS ###########
    # electricity mixes substitutions
    print('Starting electricity mix substitutions')
    data, all_voltages = electricity_mix_subs(data=data)

    # natural gas substitutions
    print('Starting natural gas substitutions')
    data = natural_gas_mix_subs(data=data)

    # biomass substitution
    print('Starting biomass substitutions')
    data = biomass_substitution(data=data)

    # coal and lignite substitutions
    print('Starting coal and lignite substitutions')
    data = coal_and_lignite_substitution(data=data)

    # relink diesel
    print('Starting diesel relinking and fixes')
    liquid_fuels_substitution(data=data)

    # Fix syngas (only European inputs)
    print('Starting syngas substitutions')
    data = syn_gas_substitution(data=data)

    # rfnb hydrogen
    print('creating electrolysis hydrogen activity')
    if 'necp' in output_database_name:
        rfnb_from_electrolysis = True
    else:
        rfnb_from_electrolysis = False
    data = electrolysis_hydrogen_production(data=data, rfnb_from_electrolysis=rfnb_from_electrolysis)

    # add infrastructure and losses to coal, natural gas and electricity
    print('Adding losses and biosphere exchanges to coal, natural gas and electricity')
    add_losses_and_land_coal(data=data, base_database=base_database)
    add_losses_and_network_electricity(new_electricity_acts=all_voltages, base_database=base_database)
    add_losses_and_pipeline_gas(data=data, base_database=base_database)

    # adapt charcoal
    print('Adapting charcoal activities')
    data = adapt_charcoal(data=data)

    # adapt coking
    print('Adapting coking')
    data = adapt_coking(data=data)

    # fixing methane locations
    print('Fixing methane locations')
    data = fix_methane_locations(data=data)

    # fixing biomethane swing location
    print("Fixing biomethane swing locations")
    data = fix_location_biogas_swing(data=data)

    # adapt hydrogen and methane as feedstocks
    print('Creating hydrogen and methane feedstock activities')
    data = hydrogen_and_methane_feedstock(data=data)

    ########## END-USES ADAPTATIONS ###########
    # european production routes for steel
    print('Creating European production routes for steel')
    data = regionalise_steel_production(data=data)

    # transport activities adaptation
    print('Starting transport adaptations')
    data = transport_adaptations(data=data)

    # create electric heater (space)
    print('creating electric boiler activities')
    data = create_electric_heater(data=data)

    # create heat acts
    print("Creating heat activities")
    pkg_dict = {r'baseline': pkg}
    for scenario_json in other_scenario_jsons_list:
        pkg_ = Package(scenario_json)
        pkg_dict[scenario_json] = pkg_
    data = heat_acts_adaptation(data=data, pkgs_dict=pkg_dict)

    # adapt heat pumps and create electric boiler act
    print('Adapting heat pump and electric boiler activities')
    data = adaptations_heat_pump(data=data)

    # adapt heat production
    print('Adapting heat production from coal and oil')
    data = adapt_heat_production_with_coal_and_oil(data=data)

    # adapt ship container
    print('Adapting ship container activities')
    data = adapt_ship_container(data=data)

    # create cement acts
    print("Creating cement activities")
    data = create_cement_acts(data=data)

    # adapt ammonia acts
    print("Adapting ammonia activities")
    data = adapt_ammonia_act(data=data)

    # adapt methanol acts
    print("Adapting methanol activities")
    data = adapt_methanol_act(data=data)

    # adapt steel acts
    print("Adapting steel activities")
    data = adapt_steel_act(data=data)

    # adapt clinker and steel
    print('Adapting clinker and steel activities')
    data = adapt_clinker_and_steel(data=data)

    # rescale road maintenance in scooters (with cars data):
    print('Relinking scooter road maintenance inputs')
    data = relink_scooter_road_inputs(data=data)

    # adapt transport maritime & air
    print('Adapting maritime and air transport')
    data = adapt_transport_maritime_air(data=data)

    # relink diesel to diesel ships
    print('Changing fuel input in diesel ships')
    data = change_fuel_diesel_ship(data=data)

    # adapt direct emissions transport
    print("Adapting transport direct emissions")
    adapt_direct_emissions_transport(demand_data_path=demand_data_path, data=data)

    # database different cases
    if avoid_double_counting:
        print("Avoiding double accounting")
        data = avoid_double_accounting(data=data)
    if unlink_supporting_technosphere:
        print("Unlinking supporting technosphere")
        data = unlink_support_technosphere(data=data)
    if unlink_feedstocks:
        print("Unlinking feedstock activities")
        data = unlink_feedstock_acts(data=data)

    with open(pickle_path, "wb") as f:
        pickle.dump(data, f)

    ndb.write_db_to_brightway(output_database_name)
