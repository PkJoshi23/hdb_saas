"""
HDB resale price from what the user types: postal code, flat type, storey range, floor area, remaining lease, flat model.

Needs:   hdb_price_model.pkl in the same folder, and  pip install lightgbm==4.6.0 numpy
Try it:  python predict_price.py

    from predict_price import lookup_postal_code, predict_price
    lookup_postal_code("560131")
    predict_price("560131", "4 ROOM", "10 TO 12", floor_area_sqm=98, remaining_lease=50, flat_model="NEW GENERATION")

The model is already trained. Nothing is trained when a user searches; this only looks up the block and predicts.
"""
import math
import pickle
import re
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_MODEL_PATH = next(
    (p for p in (_HERE / "hdb_price_model.pkl", _HERE / "backend" / "app" / "data" / "model" / "hdb_price_model.pkl") if p.exists()),
    _HERE / "hdb_price_model.pkl",
)
with open(_MODEL_PATH, "rb") as f:
    MODEL = pickle.load(f)
BLOCKS = MODEL["blocks_by_postal_code"]
MAX_NEARBY_M = 500  # how far away a stand-in block may be when we don't know the postal code


def clean_flat_type(text):
    """Accepts "4 ROOM", "4-room", "4room", "Executive"..."""
    key = "".join(c for c in str(text).upper() if c.isalnum())
    for name in MODEL["categories"]["flat_type"]:
        if key == "".join(c for c in name if c.isalnum()):
            return name
    raise ValueError(f"Unknown flat type '{text}'. Choose from: {MODEL['categories']['flat_type']}")


def clean_number(name, value):
    """Turns "98", "$600,000" or 98.0 into a number. Empty means "not given"."""
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(str(value).replace(",", "").replace("$", ""))
    except ValueError:
        number = math.nan
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a number above 0, not '{value}'")
    return number


def clean_storey(text):
    """Accepts a range ("10 TO 12", "10-12") or one floor (11). Returns the range the way the data writes it."""
    match = re.fullmatch(r"(\d+)(?:\s*(?:TO|-)\s*(\d+))?", str(text).strip().upper())
    floors = [int(n) for n in match.groups() if n] if match else []
    if not floors or not 1 <= floors[0] <= floors[-1] <= 51 or floors[-1] - floors[0] > 4:
        raise ValueError(f"Unknown storey '{text}'. Use a range like '10 TO 12' or a floor number, up to 51.")
    start = (sum(floors) // len(floors) - 1) // 3 * 3 + 1
    return f"{start:02d} TO {start + 2:02d}"


def clean_lease(text):
    """Accepts years (61 or 61.5) or HDB's wording ("61 years 04 months"). Returns whole years, like the data."""
    match = re.fullmatch(r"(\d+)(?:\.\d+)?\s*(?:YEARS?)?\s*(?:\d+\s*MONTHS?)?", str(text).strip().upper())
    if not match or not 1 <= int(match[1]) <= 99:
        raise ValueError(f"Unknown remaining lease '{text}'. Use years, like 61, or '61 years 04 months'.")
    return int(match[1])


def distance_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(a))


def find_block(postal_code, flat_type, latitude, longitude):
    """The block's details, plus a warning if a nearby block had to stand in for it."""
    if postal_code in BLOCKS:
        block = BLOCKS[postal_code]
        if flat_type not in block["flats"]:
            raise ValueError(f"No {flat_type} has been sold at {block['address']}. Sold there: {list(block['flats'])}")
        return block, None
    if latitude in (None, "") or longitude in (None, ""):
        raise ValueError(f"Postal code {postal_code} is not in our sales data. Pass latitude and longitude from OneMap.")
    lat, lon = clean_number("latitude", latitude), clean_number("longitude", longitude)  # OneMap returns these as text
    if not (1.1 < lat < 1.5 and 103.5 < lon < 104.2):
        raise ValueError("latitude and longitude must be in Singapore. Check they aren't swapped.")
    metres, near = min(((distance_m(lat, lon, b["hdb_lat"], b["hdb_long"]), b)
                        for b in BLOCKS.values() if flat_type in b["flats"]), key=lambda pair: pair[0])
    if metres > MAX_NEARBY_M:
        raise ValueError(f"No {flat_type} HDB sales within {MAX_NEARBY_M} m of {postal_code}, so we can't price it.")
    return {**near, "hdb_lat": lat, "hdb_long": lon}, (
        f"Rough estimate: {postal_code} is not in our sales data, so details come from {near['address']}, {metres:.0f} m away.")


def lookup_postal_code(postal_code):
    """Step 1 of the form: what we know about a block, before the user picks a flat. None if we don't know it."""
    block = BLOCKS.get(str(postal_code).strip().zfill(6))
    if block is None:
        return None
    return {
        "address": block["address"], "town": block["town"],
        "latitude": block["hdb_lat"], "longitude": block["hdb_long"],
        "nearby": {name: block[name] for name in ("onemap_bus_count_100m", "onemap_bus_count_300m", "onemap_mrt_count_500m",
                                                  "onemap_mrt_count_1km", "overall_accessibility_score")},
        "remaining_lease_years": block["remaining_lease_years"],
        "flat_types": block["flats"],  # for the dropdown, each with its usual flat model and size
        "storey_ranges": [f"{n:02d} TO {n + 2:02d}" for n in range(1, block["top_storey"] + 1, 3)],  # highest sale so far
    }


def predict_price(postal_code, flat_type, storey, floor_area_sqm=None, remaining_lease=None, flat_model=None,
                  latitude=None, longitude=None, asking_price=None):
    """Fair resale price for one flat.

    What the user types
    postal_code          6 digits, e.g. "560131"
    flat_type            "3 ROOM", "4 ROOM", "5 ROOM", "EXECUTIVE", ...
    storey               a range like "10 TO 12", or a floor number like 11
    floor_area_sqm       size in square metres; if missing, the block's typical size is used
    remaining_lease      years left, e.g. 61 or "61 years 04 months"; if missing, the block's own lease is used
    flat_model           e.g. "MODEL A"; if missing, the block's most common one is used

    Extras
    latitude, longitude  from OneMap; only used if the postal code is not in our data
    asking_price         adds a verdict: "good deal", "fair" or "overpriced"
    """
    postal_code, flat_type, storey_range = str(postal_code).strip().zfill(6), clean_flat_type(flat_type), clean_storey(storey)
    floor_area_sqm, asking_price = clean_number("floor_area_sqm", floor_area_sqm), clean_number("asking_price", asking_price)
    if not re.fullmatch(r"[0-9]{6}", postal_code) or postal_code == "000000":
        raise ValueError("A postal code must be 6 digits")
    if floor_area_sqm and not 20 <= floor_area_sqm <= 400:
        raise ValueError("floor_area_sqm must be between 20 and 400. Is it in square feet? Divide by 10.76.")
    block, warning = find_block(postal_code, flat_type, latitude, longitude)
    warnings = [warning] if warning else []
    if not warning and int(storey_range[:2]) > block["top_storey"]:
        warnings.append(f"Check the storey: the highest sale we have in this block is around floor {block['top_storey']}.")

    typical = block["flats"][flat_type]
    flat_model = str(flat_model or typical["flat_model"]).upper().strip()
    if flat_model not in MODEL["categories"]["flat_model"]:
        raise ValueError(f"Unknown flat model '{flat_model}'. Choose from: {MODEL['categories']['flat_model']}")
    if flat_model not in typical["flat_models_sold"]:
        warnings.append(f"Check the flat model: only {typical['flat_models_sold']} have been sold here for this flat type.")
    area = float(floor_area_sqm or typical["typical_floor_area_sqm"])
    smallest, largest = MODEL["usual_size_sqm"][flat_type]
    if not smallest <= area <= largest and abs(area - typical["typical_floor_area_sqm"]) > 5:
        warnings.append(f"Check the floor area: {flat_type} flats are usually {smallest:.0f} to {largest:.0f} sqm.")
    lease = clean_lease(remaining_lease) if remaining_lease not in (None, "") else block["remaining_lease_years"]
    if not warning and abs(lease - block["remaining_lease_years"]) > 2:
        warnings.append(f"Check the remaining lease: this block should have about {block['remaining_lease_years']} years left.")

    # The model's 15 inputs. The date is the newest month in the data, so prices are at that month's level.
    year, month = map(int, MODEL["newest_month"].split("-"))
    values = {
        **block, "flat_type": flat_type, "flat_model": flat_model, "floor_area_sqm": area, "storey_range": storey_range,
        "remaining_lease_years": lease, "resale_month": (year - 2017) * 12 + month - 1, "resale_year": year,
    }
    # The model wants numbers in a fixed order; text becomes its position in the saved list
    row = [float(MODEL["categories"][name].index(values[name]) if name in MODEL["categories"] else values[name])
           for name in MODEL["features"]]
    price = math.exp(MODEL["model"].predict(np.array([row]))[0])  # the model learned the log of the price

    low, high = MODEL["price_range"].get(flat_type, MODEL["price_range"]["ALL"])
    result = {
        "price": round(price), "price_low": round(price * low), "price_high": round(price * high),
        "address": block["address"] if not warning else None, "town": block["town"], "flat_type": flat_type,
        "flat_model": flat_model, "floor_area_sqm": area, "storey_range": storey_range, "remaining_lease_years": lease,
        "warnings": warnings,
    }
    if asking_price is not None:
        result["verdict"] = ("good deal" if asking_price < result["price_low"]
                             else "overpriced" if asking_price > result["price_high"] else "fair")
    return result


if __name__ == "__main__":
    print(lookup_postal_code("560131"))
    print(predict_price("560131", "4 ROOM", "10 TO 12", floor_area_sqm=98, remaining_lease=50, flat_model="NEW GENERATION"))
