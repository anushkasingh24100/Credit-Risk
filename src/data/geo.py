"""US state -> Census region and division. These become the factors in the
multi-factor copula (Level 6)."""

DIVISIONS = {
    "New England": ["CT", "ME", "MA", "NH", "RI", "VT"],
    "Mid-Atlantic": ["NJ", "NY", "PA"],
    "East North Central": ["IL", "IN", "MI", "OH", "WI"],
    "West North Central": ["IA", "KS", "MN", "MO", "NE", "ND", "SD"],
    "South Atlantic": ["DE", "DC", "FL", "GA", "MD", "NC", "SC", "VA", "WV"],
    "East South Central": ["AL", "KY", "MS", "TN"],
    "West South Central": ["AR", "LA", "OK", "TX"],
    "Mountain": ["AZ", "CO", "ID", "MT", "NV", "NM", "UT", "WY"],
    "Pacific": ["AK", "CA", "HI", "OR", "WA"],
}

REGION_OF_DIVISION = {
    "New England": "Northeast", "Mid-Atlantic": "Northeast",
    "East North Central": "Midwest", "West North Central": "Midwest",
    "South Atlantic": "South", "East South Central": "South", "West South Central": "South",
    "Mountain": "West", "Pacific": "West",
}

STATE_TO_DIVISION = {s: d for d, states in DIVISIONS.items() for s in states}
STATE_TO_REGION = {s: REGION_OF_DIVISION[d] for s, d in STATE_TO_DIVISION.items()}


def region(state: str) -> str:
    return STATE_TO_REGION.get(state, "Territory")      # PR, GU, VI


def division(state: str) -> str:
    return STATE_TO_DIVISION.get(state, "Territory")
