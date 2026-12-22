"""Canonical dropdown values for ML input fields. The frontend has no copy of
its own - it renders each field's options straight from FIELD_META in
app/orchestration/graph.py, which is built from the lists below, so this
module is the single source of truth.

TOWNS and FLAT_MODELS are the model's own category lists (app/ml/predictor.py
validates against them directly) - town is auto-derived live from the postal
code via OneMap's Planning Area Query, with a small override table for the
HDB towns that span several URA planning areas, but a user can still state it
themselves to override that. flat_model, unlike town, is always a required
user input - there's no live source for "which flat model is this unit".
"""

TOWNS = [
    "ANG MO KIO",
    "BEDOK",
    "BISHAN",
    "BUKIT BATOK",
    "BUKIT MERAH",
    "BUKIT PANJANG",
    "BUKIT TIMAH",
    "CENTRAL AREA",
    "CHOA CHU KANG",
    "CLEMENTI",
    "GEYLANG",
    "HOUGANG",
    "JURONG EAST",
    "JURONG WEST",
    "KALLANG/WHAMPOA",
    "MARINE PARADE",
    "PASIR RIS",
    "PUNGGOL",
    "QUEENSTOWN",
    "SEMBAWANG",
    "SENGKANG",
    "SERANGOON",
    "TAMPINES",
    "TOA PAYOH",
    "WOODLANDS",
    "YISHUN",
]

FLAT_MODELS = [
    "2-ROOM",
    "3GEN",
    "ADJOINED FLAT",
    "APARTMENT",
    "DBSS",
    "IMPROVED",
    "IMPROVED-MAISONETTE",
    "MAISONETTE",
    "MODEL A",
    "MODEL A-MAISONETTE",
    "MODEL A2",
    "MULTI GENERATION",
    "NEW GENERATION",
    "PREMIUM APARTMENT",
    "PREMIUM APARTMENT LOFT",
    "PREMIUM MAISONETTE",
    "SIMPLIFIED",
    "STANDARD",
    "TERRACE",
    "TYPE S1",
    "TYPE S2",
]

FLAT_TYPES = [
    "2 ROOM",
    "3 ROOM",
    "4 ROOM",
    "5 ROOM",
    "EXECUTIVE",
    "MULTI-GENERATION",
]

STOREY_RANGES = [
    "01 TO 03",
    "04 TO 06",
    "07 TO 09",
    "10 TO 12",
    "13 TO 15",
    "16 TO 18",
    "19 TO 21",
    "22 TO 24",
    "25 TO 27",
    "28 TO 30",
    "31 TO 33",
    "34 TO 36",
    "37 TO 39",
    "40 TO 42",
]
