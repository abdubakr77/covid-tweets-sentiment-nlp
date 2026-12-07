"""Turn the free-text Location of a user into a country, using the GeoNames data in geonamescache.

"London, England" -> United Kingdom, "New York, NY" -> United States, "Lagos" -> Nigeria,
"Worldwide" / "she/her" / "Planet Earth" -> None (not a place).
"""
import re
import unicodedata

import geonamescache

from . import text_stats

NOT_GIVEN = "not given"
NOT_A_PLACE = "not a place"
COUNTRY_FOUND = "country found"

# Cities smaller than this are not used, so a short common word is not taken for a small town.
MIN_CITY_POPULATION = 100_000

_gc = geonamescache.GeonamesCache()
COUNTRY_NAMES = {iso: c["name"] for iso, c in _gc.get_countries().items()}
US_STATE_CODES = set(_gc.get_us_states())


def _key(text):
    """'São Paulo' -> 'sao paulo', 'U.S.A.' -> 'u s a'."""
    text = unicodedata.normalize("NFKD", text_stats.decode_broken(text))
    return " ".join(re.findall(r"[a-z]+", text.encode("ascii", "ignore").decode().lower()))


# Names people write that are not the country's GeoNames name, and regions that tell the country.
_ALIASES = {
    "US": ["usa", "us", "u s", "u s a", "america", "united states of america", "the united states", "nyc",
           "dc", "d c", "washington dc", "washington d c", "new york city", "la", "socal", "bay area"],
    "GB": ["uk", "u k", "england", "scotland", "wales", "northern ireland", "great britain", "britain"],
    "CA": ["ontario", "quebec", "british columbia", "alberta", "manitoba", "saskatchewan", "nova scotia"],
    "AU": ["nsw", "new south wales", "queensland", "western australia", "south australia", "tasmania"],
    "AE": ["uae", "dubai"],
}

PLACES = {}
for _iso, _city in sorted(((c["countrycode"], c) for c in _gc.get_cities().values()
                           if c["population"] >= MIN_CITY_POPULATION),
                          key=lambda pair: pair[1]["population"]):
    PLACES[_key(_city["name"])] = _iso          # sorted by population, so the biggest city with a name wins
# Countries, then US states ("Georgia" is the US state in this data), then the aliases.
REGIONS = {_key(name): iso for iso, name in COUNTRY_NAMES.items()}
REGIONS.update({_key(s["name"]): "US" for s in _gc.get_us_states().values()})
REGIONS.update({alias: iso for iso, aliases in _ALIASES.items() for alias in aliases})


def country_of(location):
    """Country name of a free-text location, or None when no country is found.

    The location is split on commas ("Toronto, Ontario"). Each part is first checked as a country,
    US state (name or 2-letter code), or region; the last part wins ("London, England"). Only when
    no part is one of those, each part is checked as a city of 100,000+ people.
    """
    if not isinstance(location, str):
        return None
    parts = [p.strip() for p in re.split(r"[,/|;]| - ", location) if p.strip()]
    for part in reversed(parts):
        if re.fullmatch(r"[A-Z]{2}", part) and part in US_STATE_CODES:
            return COUNTRY_NAMES["US"]
        if _key(part) in REGIONS:
            return COUNTRY_NAMES[REGIONS[_key(part)]]
    for part in parts:
        if _key(part) in PLACES:
            return COUNTRY_NAMES[PLACES[_key(part)]]
    return None


def location_group(location, country):
    """'not given' (empty), 'not a place' (text but no country found) or 'country found'."""
    if not isinstance(location, str) or not location.strip():
        return NOT_GIVEN
    return COUNTRY_FOUND if country else NOT_A_PLACE
