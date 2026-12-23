from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PIL import ImageDraw
from PIL import ImageFilter
from scipy.ndimage import gaussian_filter

from app.core.config import settings

_logger = logging.getLogger(__name__)

# 18-zone coastal study area (6 cols x 3 rows) modeled on a coastal harbor corridor
# Columns move inland from West (harbor) to East (highland ridge)
BASE_ZONES: list[dict[str, Any]] = [
    # Row 0 (North)
    {"zone_id": "Z01", "name": "Harbor North Pier", "zone_type": "harbor", "row": 0, "col": 0, "population_density": 14200, "hospital_proximity_km": 2.4, "critical_infra_count": 5},
    {"zone_id": "Z02", "name": "Backwater North", "zone_type": "low_lying", "row": 0, "col": 1, "population_density": 17500, "hospital_proximity_km": 2.0, "critical_infra_count": 3},
    {"zone_id": "Z03", "name": "North Canal Ward", "zone_type": "ward", "row": 0, "col": 2, "population_density": 21000, "hospital_proximity_km": 1.6, "critical_infra_count": 3},
    {"zone_id": "Z04", "name": "Civic Core", "zone_type": "ward", "row": 0, "col": 3, "population_density": 19500, "hospital_proximity_km": 1.2, "critical_infra_count": 5},
    {"zone_id": "Z05", "name": "Tech Park North", "zone_type": "ridge", "row": 0, "col": 4, "population_density": 9200, "hospital_proximity_km": 3.5, "critical_infra_count": 4},
    {"zone_id": "Z06", "name": "East Ridge Heights", "zone_type": "ridge", "row": 0, "col": 5, "population_density": 6800, "hospital_proximity_km": 4.4, "critical_infra_count": 1},
    # Row 1 (Central critical corridor)
    {"zone_id": "Z07", "name": "Hospital Corridor", "zone_type": "hospital", "row": 1, "col": 0, "population_density": 22500, "hospital_proximity_km": 0.2, "critical_infra_count": 6},
    {"zone_id": "Z08", "name": "Central Bridge", "zone_type": "bridge", "row": 1, "col": 1, "population_density": 16800, "hospital_proximity_km": 0.9, "critical_infra_count": 6},
    {"zone_id": "Z09", "name": "Railway Junction", "zone_type": "ward", "row": 1, "col": 2, "population_density": 24000, "hospital_proximity_km": 1.1, "critical_infra_count": 5},
    {"zone_id": "Z10", "name": "Old Wharf District", "zone_type": "harbor", "row": 1, "col": 3, "population_density": 18200, "hospital_proximity_km": 1.8, "critical_infra_count": 4},
    {"zone_id": "Z11", "name": "Market Ward", "zone_type": "ward", "row": 1, "col": 4, "population_density": 25200, "hospital_proximity_km": 1.5, "critical_infra_count": 4},
    {"zone_id": "Z12", "name": "Suburb East", "zone_type": "residential", "row": 1, "col": 5, "population_density": 11500, "hospital_proximity_km": 3.8, "critical_infra_count": 2},
    # Row 2 (South)
    {"zone_id": "Z13", "name": "Lighthouse Point", "zone_type": "harbor", "row": 2, "col": 0, "population_density": 10800, "hospital_proximity_km": 3.1, "critical_infra_count": 4},
    {"zone_id": "Z14", "name": "Shipyard South", "zone_type": "harbor", "row": 2, "col": 1, "population_density": 13600, "hospital_proximity_km": 2.5, "critical_infra_count": 5},
    {"zone_id": "Z15", "name": "Low-Lying Flats", "zone_type": "low_lying", "row": 2, "col": 2, "population_density": 20400, "hospital_proximity_km": 2.2, "critical_infra_count": 3},
    {"zone_id": "Z16", "name": "University Hill", "zone_type": "ridge", "row": 2, "col": 3, "population_density": 12800, "hospital_proximity_km": 2.9, "critical_infra_count": 3},
    {"zone_id": "Z17", "name": "South Link Bridge", "zone_type": "bridge", "row": 2, "col": 4, "population_density": 14900, "hospital_proximity_km": 2.6, "critical_infra_count": 4},
    {"zone_id": "Z18", "name": "Greenbelt Terrace", "zone_type": "ridge", "row": 2, "col": 5, "population_density": 5400, "hospital_proximity_km": 5.2, "critical_infra_count": 1},
]

# Coastal study area bounds (Visakhapatnam coastal corridor, Andhra Pradesh, India)
STUDY_AREA_CENTER: list[float] = [17.6868, 83.2185]
_LAT_MAX = 17.716
_LAT_STEP = 0.019
_LNG_MIN = 83.162
_LNG_STEP = 0.020

# Non-overlapping coastal sector offsets used when rendering all 3 scenarios simultaneously
SCENARIO_OFFSETS: dict[str, tuple[float, float, str, str]] = {
    "cyclone_landfall": (0.0, 0.0, "CYC", "Central Vizag Port"),
    "flash_flood": (0.072, 0.032, "FF", "North Rushikonda Corridor"),
    "cloud_obscured_aftermath": (-0.072, -0.028, "CLD", "South Gangavaram Coast"),
}

ALL_HAZARD_TAGS: tuple[str, ...] = (
    "Structural Collapse",
    "Flash Flood",
    "Bridge Washout",
    "Wind Damage",
    "Cloud Occluded",
    "No clear signal",
)


def derive_hazard_tag(
    zone_type: str,
    damage_class: str,
    urgency_tags: list[str],
    gt_damage_class: str = "",
) -> str:
    """Rule-based filter label. Legacy gt_damage_class is ignored to prevent leakage."""
    if damage_class == "Cloud Occluded":
        return "Cloud Occluded"
    if zone_type == "bridge" and (
        "Bridge Collapsed" in urgency_tags
        or damage_class in ("Structural Collapse", "Flooded")
    ):
        return "Bridge Washout"
    if damage_class == "Structural Collapse":
        return "Structural Collapse"
    if damage_class == "Flooded" or "Flooding" in urgency_tags:
        return "Flash Flood"
    if damage_class == "Minor Damage":
        return "Wind Damage"
    return "No clear signal"


def _zone_polygon(
    row: int,
    col: int,
    seed: int,
    lat_offset: float = 0.0,
    lng_offset: float = 0.0,
) -> tuple[dict[str, Any], list[float]]:
    rng = np.random.default_rng(seed)
    pad = 0.0012
    lat_n = _LAT_MAX + lat_offset - row * _LAT_STEP - pad
    lat_s = _LAT_MAX + lat_offset - (row + 1) * _LAT_STEP + pad
    lng_w = _LNG_MIN + lng_offset + col * _LNG_STEP + pad
    lng_e = _LNG_MIN + lng_offset + (col + 1) * _LNG_STEP - pad
    # Slight deterministic corner bevel for tactical district feel
    j = lambda: float(rng.uniform(-0.0005, 0.0005))
    coords = [
        [round(lng_w + j(), 6), round(lat_n + j(), 6)],
        [round(lng_e + j(), 6), round(lat_n + j(), 6)],
        [round(lng_e + j(), 6), round(lat_s + j(), 6)],
        [round(lng_w + j(), 6), round(lat_s + j(), 6)],
        [round(lng_w + j(), 6), round(lat_n + j(), 6)],
    ]
    # Close polygon ring exactly
    coords[-1] = coords[0]
    centroid = [round((lat_n + lat_s) / 2.0, 6), round((lng_w + lng_e) / 2.0, 6)]
    return {"type": "Polygon", "coordinates": [coords]}, centroid


SCENARIO_CATALOG: dict[str, dict[str, Any]] = {
    "cyclone_landfall": {
        "scenario_id": "cyclone_landfall",
        "name": "Cyclone Landfall (Mixed + Edge Cases)",
        "description": (
            "Severe coastal cyclone causing structural collapse along the harbor, surge flooding in low-lying wards, "
            "plus 1 cloud-occluded Hospital SOS zone (Z07) and 1 unverified rumor spike (Z16)."
        ),
        "hazard_type": "Cyclone",
        "highlight_notes": [
            "Z07 Hospital Corridor: Cloud-occluded tile + verified Medical SOS (VISUAL_OCCLUDED)",
            "Z16 University Hill: Clear intact imagery + single unverified rumor (NEEDS_VERIFICATION)",
        ],
    },
    "flash_flood": {
        "scenario_id": "flash_flood",
        "name": "Flash Flood (Hospital Bridge Cut-Off)",
        "description": (
            "Extreme rainfall submerges drainage basins and cuts off the Central Bridge corridor, "
            "plus 1 hard high-confidence disagreement zone at Market Ward (Z11)."
        ),
        "hazard_type": "Flash Flood",
        "highlight_notes": [
            "Z08 Central Bridge: Severe bridge collapse & flooding cutting off hospital corridor",
            "Z11 Market Ward: Clear intact roof imagery vs. verified indoor flood SOS (CONFLICT_DETECTED)",
        ],
    },
    "cloud_obscured_aftermath": {
        "scenario_id": "cloud_obscured_aftermath",
        "name": "Cloud-Obscured Aftermath (40% Blind Tiles)",
        "description": (
            "Dense post-storm cloud cover obscures 7 of 18 (39%) aerial tiles, forcing the confidence-weighted "
            "fusion engine to dynamically shift authority to credible ground incident reports."
        ),
        "hazard_type": "Cyclone + Cloud Cover",
        "highlight_notes": [
            "7 of 18 zones (39%) obscured by dense white clouds",
            "Dynamic fusion preserves critical SOS zones that Vision-Only misses",
        ],
    },
}


# Per-scenario zone specs: (visual_type, gt_damage_class, gt_severity, reports)
# visual_type drives the auto-generated post-disaster tile texture:
#   "collapse" | "flood" | "minor" | "cloud" | "intact"
def _rep(text: str, source_type: str, credibility: float, verified: bool, timestamp: str) -> dict[str, Any]:
    return {
        "text": text,
        "source_type": source_type,
        "credibility": credibility,
        "verified": verified,
        "timestamp": timestamp,
    }


SCENARIO_DATA: dict[str, dict[str, dict[str, Any]]] = {
    "cyclone_landfall": {
        "Z01": {
            "visual_type": "collapse",
            "gt_damage_class": "Structural Collapse",
            "gt_severity": 94.0,
            "reports": [
                _rep("Major warehouse collapse at Harbor North Pier, multiple dock workers trapped under rubble needing urgent rescue.", "official_ndrf", 0.95, True, "14:05 UTC"),
                _rep("Concrete cranes and roofs destroyed by 180 km/h cyclone gusts, emergency medical SOS declared at gate 2.", "port_control", 0.92, True, "14:08 UTC"),
                _rep("Power outage across entire north pier and surrounding streets after transformer exploded.", "citizen_report", 0.62, False, "14:11 UTC"),
            ],
        },
        "Z02": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 80.0,
            "reports": [
                _rep("Storm surge flooding in Backwater North, chest-deep floodwater submerging ground floors and blocking roads.", "municipal_alert", 0.88, True, "14:04 UTC"),
                _rep("Families stranded on rooftops requesting boats for immediate evacuation and dry water.", "volunteer_team", 0.78, False, "14:10 UTC"),
            ],
        },
        "Z03": {
            "visual_type": "minor",
            "gt_damage_class": "Minor Damage",
            "gt_severity": 48.0,
            "reports": [
                _rep("Fallen trees blocking two lanes in North Canal Ward with moderate roof shingle damage and intermittent power outage.", "municipal_alert", 0.84, True, "14:12 UTC"),
                _rep("Local shop signs down and puddles on side streets, residents mostly safe indoors.", "citizen_report", 0.58, False, "14:15 UTC"),
            ],
        },
        "Z04": {
            "visual_type": "minor",
            "gt_damage_class": "Minor Damage",
            "gt_severity": 52.0,
            "reports": [
                _rep("Partial wind damage to Civic Core bus depot roof and downed power lines causing localized blackout.", "utility_ops", 0.86, True, "14:07 UTC"),
                _rep("Debris cleared from main avenue; minor damage reported near old courtyard.", "volunteer_team", 0.72, False, "14:14 UTC"),
            ],
        },
        "Z05": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 16.0,
            "reports": [
                _rep("Tech Park North buildings intact and dry roads open, backup generators running normally.", "facility_ops", 0.89, True, "14:09 UTC"),
                _rep("All clear from campus security; light wind and rain only, no injuries.", "citizen_report", 0.65, False, "14:13 UTC"),
            ],
        },
        "Z06": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 10.0,
            "reports": [
                _rep("East Ridge Heights completely undamaged, clear roads, power steady and no emergency calls.", "police_beat", 0.90, True, "14:06 UTC"),
                _rep("Calm conditions on the ridge, residents safe with zero structural damage.", "citizen_report", 0.60, False, "14:18 UTC"),
            ],
        },
        # Intentional Edge Case 1: VISUAL_OCCLUDED (dense clouds + high-confidence Medical SOS)
        "Z07": {
            "visual_type": "cloud",
            "gt_damage_class": "Structural Collapse",
            "gt_severity": 92.0,
            "reports": [
                _rep("URGENT MEDICAL SOS at Hospital Corridor: east wing roof collapsed, ICU patients trapped without oxygen, immediate evacuation required.", "hospital_director", 0.97, True, "14:03 UTC"),
                _rep("Ambulance approach blocked by fallen wall and rubble outside emergency entrance; critical casualties awaiting triage.", "paramedic_unit", 0.94, True, "14:07 UTC"),
                _rep("Complete power outage in surgical block, diesel backup failing while storm clouds blind aerial drones.", "official_ndrf", 0.93, True, "14:10 UTC"),
            ],
        },
        "Z08": {
            "visual_type": "collapse",
            "gt_damage_class": "Structural Collapse",
            "gt_severity": 89.0,
            "reports": [
                _rep("Central Bridge collapsed at pillar 3, highway washed away and cutting off main hospital access route completely.", "traffic_police", 0.96, True, "14:02 UTC"),
                _rep("Two vehicles stranded on damaged bridge span, rescue crane and dive team dispatched urgently.", "official_ndrf", 0.94, True, "14:06 UTC"),
            ],
        },
        "Z09": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 76.0,
            "reports": [
                _rep("Severe urban flooding across Railway Junction tracks, waist-deep muddy water halting trains and trapping commuters.", "rail_control", 0.92, True, "14:05 UTC"),
                _rep("Subway underpass submerged and power outage affecting station signals.", "volunteer_team", 0.76, False, "14:12 UTC"),
            ],
        },
        "Z10": {
            "visual_type": "collapse",
            "gt_damage_class": "Structural Collapse",
            "gt_severity": 86.0,
            "reports": [
                _rep("Three historic buildings collapsed in Old Wharf District, people trapped inside crushed lower floors calling for rescue.", "fire_rescue", 0.93, True, "14:04 UTC"),
                _rep("Heavy rubble blocking narrow lanes, medical team needed for injured civilians.", "volunteer_team", 0.80, False, "14:09 UTC"),
            ],
        },
        "Z11": {
            "visual_type": "minor",
            "gt_damage_class": "Minor Damage",
            "gt_severity": 44.0,
            "reports": [
                _rep("Broken awnings and fallen trees in Market Ward after gusts, minor waterlogging near drainage grates.", "municipal_alert", 0.82, True, "14:11 UTC"),
                _rep("Power flickering at eastern stalls, shopkeepers sweeping glass, no major structural collapse.", "citizen_report", 0.64, False, "14:16 UTC"),
            ],
        },
        "Z12": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 14.0,
            "reports": [
                _rep("Suburb East remains safe and dry, normal terrain and undamaged buildings reported on patrol.", "police_beat", 0.88, True, "14:08 UTC"),
                _rep("Minor puddles cleared quickly, roads fully passable.", "citizen_report", 0.62, False, "14:19 UTC"),
            ],
        },
        "Z13": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 72.0,
            "reports": [
                _rep("Coastal storm surge flooded Lighthouse Point promenade, sea water inundating beachside homes.", "coast_guard", 0.91, True, "14:03 UTC"),
                _rep("Boats moved inland; flooding cutting off southern access lane.", "citizen_report", 0.68, False, "14:11 UTC"),
            ],
        },
        "Z14": {
            "visual_type": "collapse",
            "gt_damage_class": "Structural Collapse",
            "gt_severity": 88.0,
            "reports": [
                _rep("Shipyard South drydock shed collapsed completely, steel girders crushed two offices with workers trapped.", "port_control", 0.94, True, "14:05 UTC"),
                _rep("Severe structural rubble and medical SOS for five injured engineers.", "fire_rescue", 0.92, True, "14:09 UTC"),
            ],
        },
        "Z15": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 82.0,
            "reports": [
                _rep("Low-Lying Flats deeply submerged under muddy floodwater, over 200 residents stranded on second floors needing evacuation.", "official_ndrf", 0.93, True, "14:04 UTC"),
                _rep("Embankment breached near canal culvert; water level rising rapidly.", "volunteer_team", 0.81, False, "14:08 UTC"),
            ],
        },
        # Intentional Edge Case 2: NEEDS_VERIFICATION (Rumor Guard: clear intact tile + 1 low-cred viral rumor)
        "Z16": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 15.0,
            "reports": [
                _rep("SHOCKING!! Huge university building collapsed completely in University Hill, hundreds trapped under rubble and drowning, send rescue SOS NOW!!!", "unverified_social", 0.22, False, "14:14 UTC"),
            ],
        },
        "Z17": {
            "visual_type": "minor",
            "gt_damage_class": "Minor Damage",
            "gt_severity": 42.0,
            "reports": [
                _rep("South Link Bridge intact structurally, fallen tree branches blocking outer lane with moderate wind damage.", "traffic_police", 0.87, True, "14:09 UTC"),
                _rep("Single lane open for emergency vehicles, minor streetlamp outage.", "citizen_report", 0.63, False, "14:15 UTC"),
            ],
        },
        "Z18": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 8.0,
            "reports": [
                _rep("Greenbelt Terrace undamaged, clear dry roads, normal weather conditions and all residents accounted for.", "municipal_alert", 0.90, True, "14:10 UTC"),
                _rep("No damage observed, acting as staging area for relief trucks.", "volunteer_team", 0.78, False, "14:17 UTC"),
            ],
        },
    },
    "flash_flood": {
        "Z01": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 74.0,
            "reports": [
                _rep("Heavy runoff flooding Harbor North Pier approach roads, containers sitting in muddy water.", "port_control", 0.90, True, "08:12 UTC"),
                _rep("Storm drains overflowing; loading operations halted.", "citizen_report", 0.65, False, "08:16 UTC"),
            ],
        },
        "Z02": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 87.0,
            "reports": [
                _rep("Severe urban flooding in Backwater North, chest-deep water inside homes, families trapped requesting boats.", "official_ndrf", 0.94, True, "08:05 UTC"),
                _rep("Floodwater submerged ground-floor pharmacy and blocked main lane.", "volunteer_team", 0.80, False, "08:10 UTC"),
            ],
        },
        "Z03": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 81.0,
            "reports": [
                _rep("North Canal breached its concrete bank; muddy floodwater pouring into residential blocks.", "municipal_alert", 0.91, True, "08:04 UTC"),
                _rep("Residents evacuating to school upper floor, urgent drinking water needed.", "volunteer_team", 0.79, False, "08:11 UTC"),
            ],
        },
        "Z04": {
            "visual_type": "minor",
            "gt_damage_class": "Minor Damage",
            "gt_severity": 46.0,
            "reports": [
                _rep("Localized waterlogging around Civic Core roundabout with minor curb damage and slowed traffic.", "traffic_police", 0.85, True, "08:13 UTC"),
                _rep("Storm crews pumping water off main junction, no building damage.", "citizen_report", 0.66, False, "08:19 UTC"),
            ],
        },
        "Z05": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 14.0,
            "reports": [
                _rep("Tech Park North elevated and dry, roads intact and fully operational.", "facility_ops", 0.89, True, "08:14 UTC"),
                _rep("No flooding or damage on upper campus.", "citizen_report", 0.62, False, "08:20 UTC"),
            ],
        },
        "Z06": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 9.0,
            "reports": [
                _rep("East Ridge Heights completely dry and safe, serving as shelter staging zone.", "police_beat", 0.91, True, "08:11 UTC"),
                _rep("All clear, zero infrastructure damage reported.", "citizen_report", 0.60, False, "08:22 UTC"),
            ],
        },
        "Z07": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 85.0,
            "reports": [
                _rep("Medical SOS: Hospital Corridor ground-floor ER flooded with murky water, ambulance bay submerged.", "hospital_director", 0.96, True, "08:03 UTC"),
                _rep("Power outage risk to backup generators as floodwater rises near basement switchboard.", "utility_ops", 0.92, True, "08:08 UTC"),
            ],
        },
        # Cut-off hospital bridge
        "Z08": {
            "visual_type": "collapse",
            "gt_damage_class": "Structural Collapse",
            "gt_severity": 96.0,
            "reports": [
                _rep("CRITICAL: Central Bridge approach collapsed and washed away by flash flood torrent, hospital corridor completely cut off.", "official_ndrf", 0.98, True, "08:02 UTC"),
                _rep("Bridge abutment destroyed, urgent medical SOS ambulances unable to cross; people trapped on stranded bus.", "fire_rescue", 0.95, True, "08:06 UTC"),
                _rep("Water rushing over broken road deck, power poles downed.", "traffic_police", 0.93, True, "08:09 UTC"),
            ],
        },
        "Z09": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 79.0,
            "reports": [
                _rep("Railway Junction under 1.2m of muddy floodwater, passengers stranded on platforms awaiting rescue.", "rail_control", 0.92, True, "08:06 UTC"),
                _rep("Underpass submerged; electrical outage halted pumping station.", "municipal_alert", 0.87, True, "08:11 UTC"),
            ],
        },
        "Z10": {
            "visual_type": "minor",
            "gt_damage_class": "Minor Damage",
            "gt_severity": 49.0,
            "reports": [
                _rep("Partial drainage backup in Old Wharf District, fallen tree branches blocking alleyways.", "municipal_alert", 0.84, True, "08:12 UTC"),
                _rep("Moderate road damage along curb, crews placing barricades.", "volunteer_team", 0.74, False, "08:17 UTC"),
            ],
        },
        # Intentional Edge Case 3: CONFLICT_DETECTED (high-confidence intact tile vs high-confidence verified trapped SOS)
        "Z11": {
            "visual_type": "intact",
            "gt_damage_class": "Flooded",
            "gt_severity": 82.0,
            "reports": [
                _rep("URGENT RESCUE: Underground arcade and basement shops in Market Ward flooded chest-deep, 18 civilians trapped inside needing immediate extraction.", "fire_rescue", 0.95, True, "08:07 UTC"),
                _rep("Subsurface storm culvert burst beneath covered market roofs; medical SOS for injured shoppers with hypothermia.", "paramedic_unit", 0.93, True, "08:10 UTC"),
                _rep("Power outage in entire underground market hall despite dry exterior rooftops visible from satellite.", "official_ndrf", 0.91, True, "08:13 UTC"),
            ],
        },
        "Z12": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 16.0,
            "reports": [
                _rep("Suburb East unaffected by flood, dry asphalt streets and intact homes.", "police_beat", 0.88, True, "08:14 UTC"),
                _rep("Light rainfall passing through, drains flowing normally.", "citizen_report", 0.61, False, "08:21 UTC"),
            ],
        },
        "Z13": {
            "visual_type": "minor",
            "gt_damage_class": "Minor Damage",
            "gt_severity": 43.0,
            "reports": [
                _rep("Wind gusts snapped trees near Lighthouse Point; moderate puddles on seawall road.", "coast_guard", 0.86, True, "08:10 UTC"),
                _rep("No structural collapse; fishermen securing boats.", "citizen_report", 0.67, False, "08:15 UTC"),
            ],
        },
        "Z14": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 72.0,
            "reports": [
                _rep("Shipyard South flooded from storm surge backflow, water covering lower drydock yard.", "port_control", 0.90, True, "08:08 UTC"),
                _rep("Workers evacuated safely to upper deck office.", "volunteer_team", 0.77, False, "08:14 UTC"),
            ],
        },
        "Z15": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 90.0,
            "reports": [
                _rep("Catastrophic flooding in Low-Lying Flats, whole blocks submerged under muddy water with elderly residents trapped.", "official_ndrf", 0.96, True, "08:03 UTC"),
                _rep("Boat rescue teams requested immediately; power outage and zero mobile tower coverage.", "fire_rescue", 0.93, True, "08:07 UTC"),
            ],
        },
        "Z16": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 12.0,
            "reports": [
                _rep("University Hill dry and intact, serving as flood relief command center.", "facility_ops", 0.90, True, "08:12 UTC"),
                _rep("Clear dry roads around library and dormitories.", "citizen_report", 0.65, False, "08:18 UTC"),
            ],
        },
        "Z17": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 75.0,
            "reports": [
                _rep("South Link Bridge approach submerged in fast-moving floodwater, crossing closed to vehicles.", "traffic_police", 0.92, True, "08:06 UTC"),
                _rep("Muddy overflow creeping over south embankment.", "volunteer_team", 0.78, False, "08:13 UTC"),
            ],
        },
        "Z18": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 7.0,
            "reports": [
                _rep("Greenbelt Terrace clear and dry, intact buildings, zero emergency incidents.", "municipal_alert", 0.92, True, "08:11 UTC"),
                _rep("Normal terrain and stable power supply.", "citizen_report", 0.64, False, "08:20 UTC"),
            ],
        },
    },
    # 7 of 18 (39%) cloud-obscured tiles forcing dynamic shift to text reports
    "cloud_obscured_aftermath": {
        "Z01": {
            "visual_type": "cloud",
            "gt_damage_class": "Structural Collapse",
            "gt_severity": 91.0,
            "reports": [
                _rep("Harbor North Pier cranes collapsed onto berth 4, workers trapped under rubble awaiting rescue cranes.", "port_control", 0.95, True, "16:04 UTC"),
                _rep("Medical SOS confirmed by coast guard medic, multiple injured dock crew.", "coast_guard", 0.93, True, "16:09 UTC"),
            ],
        },
        "Z02": {
            "visual_type": "cloud",
            "gt_damage_class": "Flooded",
            "gt_severity": 80.0,
            "reports": [
                _rep("Severe flooding persists in Backwater North despite cloud cover blocking satellite pass; waist-deep water in houses.", "official_ndrf", 0.93, True, "16:06 UTC"),
                _rep("Displaced residents asking for dry shelter and water packets.", "volunteer_team", 0.80, False, "16:12 UTC"),
            ],
        },
        "Z03": {
            "visual_type": "minor",
            "gt_damage_class": "Minor Damage",
            "gt_severity": 46.0,
            "reports": [
                _rep("Moderate wind damage and fallen trees in North Canal Ward, crews clearing debris.", "municipal_alert", 0.85, True, "16:10 UTC"),
                _rep("Power outage on two residential lanes.", "citizen_report", 0.64, False, "16:15 UTC"),
            ],
        },
        "Z04": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 18.0,
            "reports": [
                _rep("Civic Core open and mostly intact, normal road traffic restored.", "police_beat", 0.89, True, "16:08 UTC"),
                _rep("No severe damage reported near main offices.", "citizen_report", 0.66, False, "16:17 UTC"),
            ],
        },
        "Z05": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 12.0,
            "reports": [
                _rep("Tech Park North undamaged and dry, all systems nominal.", "facility_ops", 0.91, True, "16:07 UTC"),
                _rep("Clear dry streets across campus.", "citizen_report", 0.63, False, "16:19 UTC"),
            ],
        },
        "Z06": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 8.0,
            "reports": [
                _rep("East Ridge Heights intact with zero injuries and steady power.", "municipal_alert", 0.90, True, "16:05 UTC"),
                _rep("All clear from ridge watch post.", "citizen_report", 0.62, False, "16:16 UTC"),
            ],
        },
        "Z07": {
            "visual_type": "cloud",
            "gt_damage_class": "Structural Collapse",
            "gt_severity": 93.0,
            "reports": [
                _rep("URGENT MEDICAL SOS: Hospital Corridor wing damaged and flooded, trapped patients need oxygen and emergency transfer.", "hospital_director", 0.97, True, "16:02 UTC"),
                _rep("Dense storm clouds blocking drone feed; ground triage confirms critical casualties.", "official_ndrf", 0.95, True, "16:06 UTC"),
            ],
        },
        "Z08": {
            "visual_type": "cloud",
            "gt_damage_class": "Structural Collapse",
            "gt_severity": 88.0,
            "reports": [
                _rep("Central Bridge span collapsed and road cut off, heavy structural debris blocking hospital access.", "traffic_police", 0.95, True, "16:03 UTC"),
                _rep("Rescue unit diverting via south bypass due to impassable bridge.", "fire_rescue", 0.92, True, "16:08 UTC"),
            ],
        },
        "Z09": {
            "visual_type": "cloud",
            "gt_damage_class": "Minor Damage",
            "gt_severity": 47.0,
            "reports": [
                _rep("Railway Junction experiencing localized power outage and fallen overhead wire, minor structural damage.", "rail_control", 0.88, True, "16:09 UTC"),
                _rep("No trapped passengers, repair crew inspecting tracks.", "citizen_report", 0.67, False, "16:14 UTC"),
            ],
        },
        "Z10": {
            "visual_type": "collapse",
            "gt_damage_class": "Structural Collapse",
            "gt_severity": 86.0,
            "reports": [
                _rep("Old Wharf District warehouse roof collapsed, debris blocking road with trapped residents needing rescue.", "fire_rescue", 0.93, True, "16:04 UTC"),
                _rep("Injured civilians pulled from outer wall, ambulance en route.", "volunteer_team", 0.82, False, "16:11 UTC"),
            ],
        },
        "Z11": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 20.0,
            "reports": [
                _rep("Market Ward clear and intact, minimal cleanup completed and shops reopening.", "municipal_alert", 0.87, True, "16:10 UTC"),
                _rep("Dry roads and normal conditions reported.", "citizen_report", 0.66, False, "16:18 UTC"),
            ],
        },
        "Z12": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 14.0,
            "reports": [
                _rep("Suburb East buildings undamaged, calm overcast skies.", "police_beat", 0.89, True, "16:08 UTC"),
                _rep("All clear, no flooding or outage.", "citizen_report", 0.63, False, "16:20 UTC"),
            ],
        },
        "Z13": {
            "visual_type": "cloud",
            "gt_damage_class": "Intact",
            "gt_severity": 18.0,
            "reports": [
                _rep("Lighthouse Point safe under thick cloud deck; seawall intact and dry roads clear.", "coast_guard", 0.89, True, "16:06 UTC"),
                _rep("No damage observed despite low visibility overhead.", "citizen_report", 0.65, False, "16:15 UTC"),
            ],
        },
        "Z14": {
            "visual_type": "flood",
            "gt_damage_class": "Flooded",
            "gt_severity": 74.0,
            "reports": [
                _rep("Shipyard South quay submerged under muddy surge water, cranes idle.", "port_control", 0.90, True, "16:05 UTC"),
                _rep("Power outage affecting pump shed.", "volunteer_team", 0.77, False, "16:13 UTC"),
            ],
        },
        "Z15": {
            "visual_type": "cloud",
            "gt_damage_class": "Flooded",
            "gt_severity": 84.0,
            "reports": [
                _rep("Low-Lying Flats severely flooded under heavy cloud cover, residents trapped on rooftops sending SOS.", "official_ndrf", 0.94, True, "16:04 UTC"),
                _rep("Chest-deep muddy water blocking rescue trucks, boats urgently needed.", "fire_rescue", 0.91, True, "16:09 UTC"),
            ],
        },
        "Z16": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 11.0,
            "reports": [
                _rep("University Hill completely clear and intact, serving as shelter point.", "facility_ops", 0.91, True, "16:09 UTC"),
                _rep("Zero damage and steady power supply.", "citizen_report", 0.64, False, "16:19 UTC"),
            ],
        },
        "Z17": {
            "visual_type": "minor",
            "gt_damage_class": "Minor Damage",
            "gt_severity": 44.0,
            "reports": [
                _rep("South Link Bridge open with minor fallen tree branches and debris along guardrails.", "traffic_police", 0.86, True, "16:07 UTC"),
                _rep("Moderate wind damage to nearby signage.", "citizen_report", 0.65, False, "16:16 UTC"),
            ],
        },
        "Z18": {
            "visual_type": "intact",
            "gt_damage_class": "Intact",
            "gt_severity": 6.0,
            "reports": [
                _rep("Greenbelt Terrace undamaged, clear roads and normal terrain.", "municipal_alert", 0.92, True, "16:10 UTC"),
                _rep("No crisis calls received.", "citizen_report", 0.60, False, "16:21 UTC"),
            ],
        },
    },
}


# ---------------------------------------------------------------------------
# Realistic synthetic satellite tile generator (pre + post)
# Supports dropping real xBD / RescueNet PNGs directly into data/tiles/
# ---------------------------------------------------------------------------

def _fbm_noise(size: int, seed: int, octaves: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    total_amp = 0.0
    for o in range(octaves):
        sigma = max(1.5, (size / (4.0 * (2 ** o))))
        n = rng.standard_normal((size, size)).astype(np.float32)
        n = gaussian_filter(n, sigma=sigma)
        n = (n - n.min()) / max(float(n.max() - n.min()), 1e-6)
        acc += amp * n
        total_amp += amp
        amp *= 0.52
    return acc / total_amp


def _render_base_neighborhood(size: int, seed: int) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """Render a crisp top-down aerial satellite tile with roads, greenery, trees, and buildings."""
    rng = np.random.default_rng(seed)
    # Lush terrain / park grass base
    noise = _fbm_noise(size, seed=seed + 101)
    r = (68 + noise * 32).astype(np.uint8)
    g = (104 + noise * 42).astype(np.uint8)
    b = (56 + noise * 24).astype(np.uint8)
    base = Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")
    draw = ImageDraw.Draw(base)

    # Asphalt road grid
    road_col = (72, 76, 82)
    lane_col = (182, 186, 178)
    road_positions_x = [int(size * 0.24), int(size * 0.62)]
    road_positions_y = [int(size * 0.30), int(size * 0.68)]
    rw = 18
    for rx in road_positions_x:
        draw.rectangle([rx - rw // 2, 0, rx + rw // 2, size], fill=road_col)
        for y in range(4, size, 16):
            draw.line([rx, y, rx, min(y + 7, size)], fill=lane_col, width=1)
    for ry in road_positions_y:
        draw.rectangle([0, ry - rw // 2, size, ry + rw // 2], fill=road_col)
        for x in range(4, size, 16):
            draw.line([x, ry, min(x + 7, size), ry], fill=lane_col, width=1)

    # Sidewalks & plots
    roof_palette = [
        (178, 176, 172),  # concrete flat
        (158, 102, 82),   # terracotta tile
        (118, 134, 152),  # slate metal
        (194, 184, 164),  # sandstone roof
        (98, 118, 136),   # blue-grey roof
    ]
    buildings: list[tuple[int, int, int, int]] = []
    block_xs = [(6, road_positions_x[0] - rw // 2 - 6), (road_positions_x[0] + rw // 2 + 6, road_positions_x[1] - rw // 2 - 6), (road_positions_x[1] + rw // 2 + 6, size - 6)]
    block_ys = [(6, road_positions_y[0] - rw // 2 - 6), (road_positions_y[0] + rw // 2 + 6, road_positions_y[1] - rw // 2 - 6), (road_positions_y[1] + rw // 2 + 6, size - 6)]

    for bx0, bx1 in block_xs:
        for by0, by1 in block_ys:
            if bx1 - bx0 < 28 or by1 - by0 < 28:
                continue
            # Courtyards / light concrete lot
            draw.rectangle([bx0, by0, bx1, by1], fill=(104, 124, 84))
            # Place 1-2 crisp buildings with shadows
            bw = int(rng.integers(max(18, (bx1 - bx0) // 2), max(22, bx1 - bx0 - 4)))
            bh = int(rng.integers(max(18, (by1 - by0) // 2), max(22, by1 - by0 - 4)))
            x0 = int(rng.integers(bx0 + 2, max(bx0 + 3, bx1 - bw - 2)))
            y0 = int(rng.integers(by0 + 2, max(by0 + 3, by1 - bh - 2)))
            x1, y1 = x0 + bw, y0 + bh
            # Drop shadow
            draw.rectangle([x0 + 4, y0 + 4, x1 + 4, y1 + 4], fill=(38, 48, 34))
            roof = roof_palette[int(rng.integers(0, len(roof_palette)))]
            draw.rectangle([x0, y0, x1, y1], fill=roof, outline=(70, 74, 78), width=1)
            # Subtle rooftop HVAC / skylight detail
            if bw > 20 and bh > 20:
                draw.rectangle([x0 + 4, y0 + 4, x0 + 10, y0 + 10], fill=(210, 212, 214))
                draw.line([x0 + 2, (y0 + y1) // 2, x1 - 2, (y0 + y1) // 2], fill=(max(roof[0] - 22, 0), max(roof[1] - 22, 0), max(roof[2] - 22, 0)), width=1)
            buildings.append((x0, y0, x1, y1))

    # Crisp trees along parks & avenues
    for _ in range(28):
        tx = int(rng.integers(6, size - 6))
        ty = int(rng.integers(6, size - 6))
        if any(abs(tx - rx) < 12 for rx in road_positions_x) or any(abs(ty - ry) < 12 for ry in road_positions_y):
            continue
        if any(x0 - 3 <= tx <= x1 + 3 and y0 - 3 <= ty <= y1 + 3 for x0, y0, x1, y1 in buildings):
            continue
        rad = int(rng.integers(4, 8))
        draw.ellipse([tx - rad + 2, ty - rad + 2, tx + rad + 2, ty + rad + 2], fill=(32, 46, 26))
        draw.ellipse([tx - rad, ty - rad, tx + rad, ty + rad], fill=(42 + int(rng.integers(0, 24)), 88 + int(rng.integers(0, 32)), 38))

    return base, buildings


def _apply_damage_effect(
    pre_img: Image.Image,
    buildings: list[tuple[int, int, int, int]],
    visual_type: str,
    seed: int,
) -> Image.Image:
    size = pre_img.size[0]
    rng = np.random.default_rng(seed + 500)

    if visual_type == "intact":
        # Tiny realistic illumination shift only
        arr = np.asarray(pre_img, dtype=np.float32)
        arr = np.clip(arr + rng.normal(0.0, 2.0, arr.shape), 0, 255).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    post = pre_img.copy()
    draw = ImageDraw.Draw(post)

    if visual_type == "collapse":
        # Severe building collapse, grey concrete rubble, jagged shattered roofs, dust plumes
        arr = np.asarray(post, dtype=np.float32)
        dust = _fbm_noise(size, seed=seed + 777)
        # Desaturate and shift terrain toward dusty ash/concrete rubble
        gray = np.mean(arr, axis=2, keepdims=True)
        arr = 0.35 * arr + 0.65 * gray
        arr[..., 0] = np.clip(arr[..., 0] * 0.96 + dust * 46, 0, 255)
        arr[..., 1] = np.clip(arr[..., 1] * 0.88 + dust * 36, 0, 255)
        arr[..., 2] = np.clip(arr[..., 2] * 0.80 + dust * 26, 0, 255)
        post = Image.fromarray(arr.astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(post)

        # Destroy roofs into jagged scattered rubble polygons & dark collapse cavities
        for x0, y0, x1, y1 in buildings:
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            bw, bh = x1 - x0, y1 - y0
            draw.rectangle([x0 - 6, y0 - 6, x1 + 6, y1 + 6], fill=(122, 114, 104))
            # Dark collapsed void
            draw.polygon([
                (x0 + 2, y0 + 4),
                (x1 - 3, y0 + 2),
                (x1 - 6, y1 - 3),
                (cx, cy + 2),
                (x0 + 4, y1 - 5),
            ], fill=(42, 38, 36))
            # Scatter concrete chunks & exposed rebar debris
            for _ in range(42):
                px = int(rng.integers(max(0, x0 - 10), min(size, x1 + 10)))
                py = int(rng.integers(max(0, y0 - 10), min(size, y1 + 10)))
                rw = int(rng.integers(2, 8))
                rh = int(rng.integers(2, 7))
                tone = int(rng.integers(78, 196))
                draw.rectangle([px, py, px + rw, py + rh], fill=(tone, max(tone - 8, 0), max(tone - 18, 0)))
            # Crack lines across road/block
            draw.line([cx - bw // 2, cy, cx + bw // 2 + 8, cy + 6], fill=(32, 30, 28), width=2)
        # Global rubble speckles
        for _ in range(220):
            px = int(rng.integers(0, size - 4))
            py = int(rng.integers(0, size - 4))
            c = int(rng.integers(60, 175))
            draw.polygon([(px, py), (px + int(rng.integers(2, 7)), py + 1), (px + 2, py + int(rng.integers(2, 6)))], fill=(c, c - 6, c - 14))
        return post

    if visual_type == "flood":
        # Severe urban flooding: murky brown/muddy water covering streets & yards
        arr = np.asarray(post, dtype=np.float32)
        n = _fbm_noise(size, seed=seed + 303)
        # Flood mask covers streets and low yards heavily while letting some roofs peek out
        mask = np.clip(0.58 + 0.42 * n, 0.0, 1.0)
        for x0, y0, x1, y1 in buildings:
            # Leave parts of some roofs partially visible above floodwater
            if rng.random() < 0.65:
                mask[y0 + 3 : max(y0 + 4, y1 - 3), x0 + 3 : max(x0 + 4, x1 - 3)] *= 0.25
        water_r = 98 + n * 48
        water_g = 86 + n * 40
        water_b = 58 + n * 28
        water = np.stack([water_r, water_g, water_b], axis=-1)
        blended = (1.0 - mask[..., np.newaxis]) * arr + mask[..., np.newaxis] * water
        post = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(post)
        # Subtle muddy current streaks across submerged streets
        for _ in range(36):
            y = int(rng.integers(4, size - 4))
            x = int(rng.integers(0, size - 35))
            w = int(rng.integers(14, 42))
            draw.line([x, y, x + w, y + int(rng.integers(-2, 3))], fill=(142, 128, 96), width=1)
        return post

    if visual_type == "minor":
        # Moderate wind damage: fallen trees across roads, scattered branches & blue repair tarps
        for _ in range(18):
            x = int(rng.integers(10, size - 10))
            y = int(rng.integers(10, size - 10))
            angle = float(rng.uniform(0, np.pi))
            length = int(rng.integers(14, 28))
            x2 = int(np.clip(x + np.cos(angle) * length, 0, size - 1))
            y2 = int(np.clip(y + np.sin(angle) * length, 0, size - 1))
            draw.line([x, y, x2, y2], fill=(64, 48, 30), width=3)
            draw.ellipse([x2 - 6, y2 - 6, x2 + 6, y2 + 6], fill=(56, 94, 42))
            draw.ellipse([x2 - 3, y2 - 3, x2 + 7, y2 + 5], fill=(72, 108, 48))
        # Blue tarps / patched partial roof damage
        for x0, y0, x1, y1 in buildings:
            if rng.random() < 0.72:
                tx = x0 + int((x1 - x0) * 0.25)
                ty = y0 + int((y1 - y0) * 0.25)
                draw.rectangle([tx, ty, min(x1 - 1, tx + 16), min(y1 - 1, ty + 14)], fill=(48, 112, 186))
                draw.rectangle([max(x0, tx - 6), max(y0, ty - 4), tx, ty + 5], fill=(92, 86, 78))
        return post

    if visual_type == "cloud":
        # Dense white cumulus clouds obscuring the satellite view completely
        n1 = _fbm_noise(size, seed=seed + 901, octaves=5)
        n2 = _fbm_noise(size, seed=seed + 902, octaves=4)
        cloud_alpha = np.clip(0.76 + 0.36 * n1 + 0.20 * n2 - 0.14, 0.62, 0.99)
        shade = 228 + (n1 * 27)
        cloud_rgb = np.stack([shade, shade, np.clip(shade + 3, 0, 255)], axis=-1)
        arr = np.asarray(post, dtype=np.float32)
        blended = (1.0 - cloud_alpha[..., np.newaxis]) * arr + cloud_alpha[..., np.newaxis] * cloud_rgb
        cloud_img = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
        return cloud_img.filter(ImageFilter.GaussianBlur(radius=1.8))

    return post


def _crop_from_template(
    template_path: Path,
    size: int,
    seed: int,
    crop_frac: float = 0.72,
    rotate_k: int = 0,
    brightness_jitter: float = 0.0,
) -> Image.Image:
    rng = np.random.default_rng(seed)
    with Image.open(template_path) as raw:
        img = raw.convert("RGB")
    w, h = img.size
    cw = max(64, int(w * crop_frac))
    ch = max(64, int(h * crop_frac))
    x0 = int(rng.integers(0, max(1, w - cw)))
    y0 = int(rng.integers(0, max(1, h - ch)))
    cropped = img.crop((x0, y0, x0 + cw, y0 + ch)).resize((size, size), Image.Resampling.LANCZOS)
    if rotate_k % 4:
        cropped = cropped.rotate(90 * (rotate_k % 4))
    if abs(brightness_jitter) > 1e-4:
        arr = np.asarray(cropped, dtype=np.float32) + brightness_jitter
        cropped = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    return cropped


def ensure_scenario_tiles(scenario_id: str, force: bool = False) -> dict[str, dict[str, str]]:
    """Ensure pre/post PNG tiles exist for all 18 zones in a scenario.

    If photorealistic aerial templates exist in ``data/tiles/templates/``,
    each zone receives a deterministic cropped/rotated nadir satellite pair.
    If custom real xBD/RescueNet PNG tiles are already placed at
    ``data/tiles/{scenario_id}_{zone_id}_pre.png`` and ``_post.png``,
    they are preserved untouched unless ``force=True``.
    """
    if scenario_id not in SCENARIO_DATA:
        raise ValueError(f"Unknown scenario_id: {scenario_id}")

    tiles_dir = Path(settings.TILES_DIR)
    tiles_dir.mkdir(parents=True, exist_ok=True)
    tmpl_dir = tiles_dir / "templates"
    has_templates = all(
        (tmpl_dir / f"{k}_aerial.png").exists()
        for k in ("intact", "collapse", "flood", "minor", "cloud")
    )
    paths: dict[str, dict[str, str]] = {}

    scenario_spec = SCENARIO_DATA[scenario_id]
    for idx, zone in enumerate(BASE_ZONES):
        zid = zone["zone_id"]
        pre_path = tiles_dir / f"{scenario_id}_{zid}_pre.png"
        post_path = tiles_dir / f"{scenario_id}_{zid}_post.png"

        if force or not pre_path.exists() or not post_path.exists():
            seed = (abs(hash(f"{scenario_id}_{zid}")) % 100000) + idx * 37
            vtype = scenario_spec[zid]["visual_type"]
            if has_templates:
                rot = idx % 4
                pre_img = _crop_from_template(
                    tmpl_dir / "intact_aerial.png",
                    size=256,
                    seed=seed,
                    crop_frac=0.76,
                    rotate_k=rot,
                    brightness_jitter=float((idx % 5) - 2) * 2.5,
                )
                if force or not pre_path.exists():
                    pre_img.save(pre_path, format="PNG")
                if force or not post_path.exists():
                    if vtype == "intact":
                        arr = np.asarray(pre_img, dtype=np.float32)
                        rng = np.random.default_rng(seed + 19)
                        arr = np.clip(arr + rng.normal(0.0, 2.0, arr.shape), 0, 255).astype(np.uint8)
                        post_img = Image.fromarray(arr, mode="RGB")
                    elif vtype == "cloud":
                        cloud_crop = _crop_from_template(
                            tmpl_dir / "cloud_aerial.png",
                            size=256,
                            seed=seed + 77,
                            crop_frac=0.80,
                            rotate_k=rot,
                        )
                        # Heavy realistic cloud deck over pre-disaster baseline (~88% opaque)
                        a = np.asarray(pre_img, dtype=np.float32)
                        c = np.asarray(cloud_crop, dtype=np.float32)
                        post_img = Image.fromarray(np.clip(0.10 * a + 0.90 * c, 0, 255).astype(np.uint8), mode="RGB")
                    else:
                        post_img = _crop_from_template(
                            tmpl_dir / f"{vtype}_aerial.png",
                            size=256,
                            seed=seed + 31,
                            crop_frac=0.76,
                            rotate_k=rot,
                            brightness_jitter=float((idx % 5) - 2) * 2.0,
                        )
                    post_img.save(post_path, format="PNG")
            else:
                pre_img, buildings = _render_base_neighborhood(256, seed=seed)
                if force or not pre_path.exists():
                    pre_img.save(pre_path, format="PNG")
                if force or not post_path.exists():
                    post_img = _apply_damage_effect(pre_img, buildings, vtype, seed=seed)
                    post_img.save(post_path, format="PNG")

        paths[zid] = {
            "pre_path": str(pre_path),
            "post_path": str(post_path),
            "pre_url": f"/static/tiles/{pre_path.name}",
            "post_url": f"/static/tiles/{post_path.name}",
        }

    return paths


def list_scenarios() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for sid, meta in SCENARIO_CATALOG.items():
        spec = SCENARIO_DATA[sid]
        cloud_zones = sum(1 for z in spec.values() if z["visual_type"] == "cloud")
        out.append(
            {
                **meta,
                "zone_count": len(BASE_ZONES),
                "cloud_tile_count": cloud_zones,
                "cloud_tile_pct": round(100.0 * cloud_zones / len(BASE_ZONES), 1),
            }
        )
    return out


def build_scenario_geojson(scenario_id: str, apply_overview_offset: bool = False) -> dict[str, Any]:
    """Return raw 18-zone GeoJSON FeatureCollection with reports, synthetic labels, and tile paths."""
    if scenario_id not in SCENARIO_DATA:
        raise ValueError(f"Unknown scenario_id: {scenario_id}")

    tile_map = ensure_scenario_tiles(scenario_id)
    spec = SCENARIO_DATA[scenario_id]
    lat_off, lng_off, prefix, sector_label = SCENARIO_OFFSETS.get(
        scenario_id, (0.0, 0.0, "Z", "Visakhapatnam Coast")
    )
    if not apply_overview_offset:
        lat_off, lng_off = 0.0, 0.0

    # Compute deterministic synthetic priority rank (1 = highest priority)
    sorted_gt = sorted(
        BASE_ZONES,
        key=lambda z: spec[z["zone_id"]]["gt_severity"],
        reverse=True,
    )
    gt_ranks = {z["zone_id"]: rank + 1 for rank, z in enumerate(sorted_gt)}

    features: list[dict[str, Any]] = []
    for idx, zone in enumerate(BASE_ZONES):
        zid = zone["zone_id"]
        zspec = spec[zid]
        geom, centroid = _zone_polygon(
            zone["row"],
            zone["col"],
            seed=1000 + idx * 17,
            lat_offset=lat_off,
            lng_offset=lng_off,
        )
        tinfo = tile_map[zid]
        features.append(
            {
                "type": "Feature",
                "id": zid,
                "geometry": geom,
                "properties": {
                    "zone_id": zid,
                    "base_zone_id": zid,
                    "overview_id": f"{prefix}_{zid}",
                    "sector_label": sector_label,
                    "scenario_id": scenario_id,
                    "name": zone["name"],
                    "zone_type": zone["zone_type"],
                    "centroid": centroid,
                    "population_density": zone["population_density"],
                    "hospital_proximity_km": zone["hospital_proximity_km"],
                    "critical_infra_count": zone["critical_infra_count"],
                    "visual_type_hint": zspec["visual_type"],
                    "reports": zspec["reports"],
                    "gt_damage_class": zspec["gt_damage_class"],
                    "gt_severity": zspec["gt_severity"],
                    "gt_priority_rank": gt_ranks[zid],
                    "is_verified_gt": False,
                    "reference_type": "synthetic_demo",
                    "pre_path": tinfo["pre_path"],
                    "post_path": tinfo["post_path"],
                    "pre_url": tinfo["pre_url"],
                    "post_url": tinfo["post_url"],
                },
            }
        )

    return {
        "type": "FeatureCollection",
        "scenario": SCENARIO_CATALOG[scenario_id],
        "features": features,
    }
