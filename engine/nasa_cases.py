CASES = {
    "pakistan_floods": ("Pakistan floods 2022", "Sindh, Pakistan", 26.5, 68.5, "2022-08-04", "2022-08-28", "Floods", "Landsat 8 and 9 · Regional flood extent", "devastating-floods-in-pakistan-150279"),
    "india_fani": ("India · Cyclone Fani 2019", "Bhubaneswar, India", 20.296, 85.825, "2019-04-30", "2019-05-05", "Cyclone", "VIIRS Black Marble · Nighttime lighting changes, not a direct measure of damage", "lights-out-after-cyclone-fani-145017"),
    "japan_hokkaido": ("Japan · Landslides 2018", "Abira, Japan", 42.73, 141.9, "2017-07-26", "2018-09-15", "Landslide", "Landsat 8 · Earthquake-triggered slides. Seasonal differences can affect change scores.", "landslides-in-hokkaido-92832"),
}
HISTORICAL = {key: data[0] for key, data in CASES.items()}


def source(key):
    return "https://science.nasa.gov/earth/earth-observatory/" + CASES[key][-1] + "/"
