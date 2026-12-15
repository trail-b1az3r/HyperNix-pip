"""What a kilowatt-hour costs where this machine is.

The place comes from the system's time zone (``TZ``, ``/etc/localtime``,
``/etc/timezone``), which says the country and, in the United States and
Canada, the region, without asking the network where the machine is. The
price is then a household average for that place, approximate and as of
2026 (EIA's state averages, Eurostat's first half of 2026, national
regulators elsewhere). Tariffs differ a lot from one supplier and plan to
the next, so set your own:

* ``TVTOP_PRICE_PER_KWH=0.31`` and ``TVTOP_CURRENCY=USD`` (or ``--price``);
* or ``TVTOP_REGION=US-CA`` (``--region``) to pick another entry;
* or ``~/.hypernix/tvtop/price.json``: ``{"price_per_kwh": 0.31, "currency": "USD"}``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Price", "PRICES", "current_price", "local_timezone", "region_for_timezone", "symbol"]

#: Household price per kWh, in the local currency: (price, currency, place).
PRICES: dict[str, tuple[float, str, str]] = {
    # United States (EIA residential averages, 2026), by time zone where it narrows the state down
    "US": (0.18, "USD", "United States (average)"),
    "US-PACIFIC": (0.27, "USD", "US Pacific time (California, Washington, Oregon, Nevada)"),
    "US-CA": (0.30, "USD", "California"),
    "US-WA": (0.13, "USD", "Washington"),
    "US-OR": (0.15, "USD", "Oregon"),
    "US-MOUNTAIN": (0.15, "USD", "US Mountain time"),
    "US-AZ": (0.15, "USD", "Arizona"),
    "US-CENTRAL": (0.16, "USD", "US Central time"),
    "US-TX": (0.16, "USD", "Texas"),
    "US-EASTERN": (0.21, "USD", "US Eastern time"),
    "US-NY": (0.25, "USD", "New York"),
    "US-NEW-ENGLAND": (0.30, "USD", "New England"),
    "US-FL": (0.16, "USD", "Florida"),
    "US-AK": (0.25, "USD", "Alaska"),
    "US-HI": (0.42, "USD", "Hawaii"),
    "US-ND": (0.11, "USD", "North Dakota"),
    # Canada, by province where the time zone says
    "CA": (0.17, "CAD", "Canada (average)"),
    "CA-BC": (0.13, "CAD", "British Columbia"),
    "CA-AB": (0.20, "CAD", "Alberta"),
    "CA-SK": (0.20, "CAD", "Saskatchewan"),
    "CA-MB": (0.11, "CAD", "Manitoba"),
    "CA-ON": (0.14, "CAD", "Ontario and Quebec (Eastern time)"),
    "CA-QC": (0.08, "CAD", "Quebec"),
    "CA-ATLANTIC": (0.18, "CAD", "Atlantic Canada"),
    # Europe (Eurostat, households, first half of 2026; others from their regulators)
    "GB": (0.26, "GBP", "United Kingdom (Ofgem price cap)"),
    "IE": (0.39, "EUR", "Ireland"),
    "DE": (0.36, "EUR", "Germany"),
    "BE": (0.36, "EUR", "Belgium"),
    "DK": (2.60, "DKK", "Denmark"),
    "IT": (0.31, "EUR", "Italy"),
    "NL": (0.29, "EUR", "Netherlands"),
    "AT": (0.30, "EUR", "Austria"),
    "FR": (0.25, "EUR", "France"),
    "ES": (0.22, "EUR", "Spain"),
    "PT": (0.23, "EUR", "Portugal"),
    "FI": (0.21, "EUR", "Finland"),
    "SE": (2.20, "SEK", "Sweden"),
    "NO": (1.40, "NOK", "Norway"),
    "PL": (1.05, "PLN", "Poland"),
    "CZ": (6.50, "CZK", "Czechia"),
    "HU": (40.0, "HUF", "Hungary"),
    "GR": (0.22, "EUR", "Greece"),
    "CH": (0.32, "CHF", "Switzerland"),
    "EU": (0.28, "EUR", "European Union (average)"),
    # Elsewhere
    "AU": (0.33, "AUD", "Australia"),
    "NZ": (0.36, "NZD", "New Zealand"),
    "JP": (31.0, "JPY", "Japan"),
    "KR": (150.0, "KRW", "South Korea"),
    "CN": (0.56, "CNY", "China"),
    "IN": (8.0, "INR", "India"),
    "SG": (0.30, "SGD", "Singapore"),
    "HK": (1.40, "HKD", "Hong Kong"),
    "BR": (0.85, "BRL", "Brazil"),
    "MX": (1.20, "MXN", "Mexico"),
    "ZA": (3.40, "ZAR", "South Africa"),
}

#: Time zones that narrow a country down to a region of it.
_ZONES: dict[str, str] = {
    "America/Los_Angeles": "US-PACIFIC", "US/Pacific": "US-PACIFIC", "PST8PDT": "US-PACIFIC",
    "America/Denver": "US-MOUNTAIN", "America/Boise": "US-MOUNTAIN", "US/Mountain": "US-MOUNTAIN",
    "America/Phoenix": "US-AZ", "US/Arizona": "US-AZ",
    "America/Chicago": "US-CENTRAL", "US/Central": "US-CENTRAL",
    "America/New_York": "US-EASTERN", "US/Eastern": "US-EASTERN", "America/Detroit": "US-EASTERN",
    "America/Indiana/Indianapolis": "US-EASTERN", "America/Kentucky/Louisville": "US-EASTERN",
    "America/Anchorage": "US-AK", "America/Juneau": "US-AK", "US/Alaska": "US-AK",
    "Pacific/Honolulu": "US-HI", "US/Hawaii": "US-HI",
    "America/Vancouver": "CA-BC", "America/Edmonton": "CA-AB", "America/Regina": "CA-SK",
    "America/Winnipeg": "CA-MB", "America/Toronto": "CA-ON", "America/Montreal": "CA-QC",
    "America/Halifax": "CA-ATLANTIC", "America/St_Johns": "CA-ATLANTIC", "America/Moncton": "CA-ATLANTIC",
    "Europe/London": "GB", "Europe/Belfast": "GB", "Europe/Dublin": "IE",
}

_SYMBOLS = {"USD": "$", "CAD": "CA$", "AUD": "A$", "NZD": "NZ$", "SGD": "S$", "HKD": "HK$", "EUR": "€",
            "GBP": "£", "JPY": "¥", "CNY": "¥", "INR": "₹", "KRW": "₩", "BRL": "R$", "CHF": "CHF ",
            "ZAR": "R", "MXN": "MX$", "PLN": "zł ", "SEK": "kr ", "NOK": "kr ", "DKK": "kr ", "CZK": "Kč ",
            "HUF": "Ft "}


def symbol(currency: str) -> str:
    return _SYMBOLS.get(currency.upper(), f"{currency.upper()} " if currency else "")


@dataclass(frozen=True)
class Price:
    per_kwh: float | None
    currency: str
    region: str           # the table entry, or "" when set by hand
    place: str            # what it is, in words
    source: str           # "set", "file", "time zone", "region", "unknown"
    timezone: str = ""


def local_timezone() -> str:
    """The IANA time zone name this machine runs in, or ""."""
    tz = os.environ.get("TZ", "").lstrip(":")
    if tz and "/" in tz:
        return tz.split("zoneinfo/")[-1]
    try:
        target = os.readlink("/etc/localtime")
        if "zoneinfo/" in target:
            return target.split("zoneinfo/")[-1]
    except OSError:
        pass
    try:
        return Path("/etc/timezone").read_text(encoding="utf-8").strip()
    except OSError:
        pass
    if os.name == "nt":
        try:
            import time as _time

            return {"Pacific Standard Time": "America/Los_Angeles", "Mountain Standard Time": "America/Denver",
                    "Central Standard Time": "America/Chicago", "Eastern Standard Time": "America/New_York",
                    "GMT Standard Time": "Europe/London", "W. Europe Standard Time": "Europe/Berlin",
                    "Romance Standard Time": "Europe/Paris", "AUS Eastern Standard Time": "Australia/Sydney",
                    "Tokyo Standard Time": "Asia/Tokyo", "India Standard Time": "Asia/Kolkata",
                    }.get(_time.tzname[0], "")
        except Exception:  # noqa: BLE001
            return ""
    return ""


def _zone_countries() -> dict[str, str]:
    """tz name -> ISO country, from the system's zone.tab."""
    for base in ("/usr/share/zoneinfo", "/usr/lib/zoneinfo", "/usr/share/lib/zoneinfo"):
        for name in ("zone1970.tab", "zone.tab"):
            path = Path(base) / name
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            out: dict[str, str] = {}
            for line in lines:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) >= 3:
                    out.setdefault(parts[2], parts[0].split(",")[0])
            if out:
                return out
    # Windows has no zone.tab. The tzdata package carries one when it is
    # installed; otherwise the main zone of each priced country, so a
    # Windows machine in Berlin still gets Germany's price.
    try:
        from importlib import resources

        text = resources.files("tzdata").joinpath("zoneinfo/zone1970.tab").read_text(encoding="utf-8")
    except (ImportError, OSError, ValueError):
        text = ""
    out = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if not line.startswith("#") and len(parts) >= 3:
            out.setdefault(parts[2], parts[0].split(",")[0])
    return out or dict(_MAIN_ZONES)


#: Each priced or EU country's main zone, for systems without zone.tab.
_MAIN_ZONES = {
    "Europe/Vienna": "AT", "Europe/Brussels": "BE", "America/Sao_Paulo": "BR",
    "Europe/Zurich": "CH", "Asia/Shanghai": "CN", "Europe/Prague": "CZ",
    "Europe/Berlin": "DE", "Europe/Copenhagen": "DK", "Europe/Madrid": "ES",
    "Europe/Helsinki": "FI", "Europe/Paris": "FR", "Europe/London": "GB",
    "Europe/Athens": "GR", "Asia/Hong_Kong": "HK", "Europe/Budapest": "HU",
    "Europe/Dublin": "IE", "Asia/Kolkata": "IN", "Europe/Rome": "IT",
    "Asia/Tokyo": "JP", "Asia/Seoul": "KR", "America/Mexico_City": "MX",
    "Europe/Amsterdam": "NL", "Europe/Oslo": "NO", "Pacific/Auckland": "NZ",
    "Europe/Warsaw": "PL", "Europe/Lisbon": "PT", "Europe/Stockholm": "SE",
    "Asia/Singapore": "SG", "Africa/Johannesburg": "ZA", "Europe/Sofia": "BG",
    "Asia/Nicosia": "CY", "Europe/Tallinn": "EE", "Europe/Zagreb": "HR",
    "Europe/Vilnius": "LT", "Europe/Luxembourg": "LU", "Europe/Riga": "LV",
    "Europe/Malta": "MT", "Europe/Bucharest": "RO", "Europe/Ljubljana": "SI",
    "Europe/Bratislava": "SK",
}


_EU = {"AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT", "LV", "LT",
       "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE"}


def region_for_timezone(tz: str) -> str:
    """The PRICES entry for a time zone: a region, else its country, else ""."""
    if not tz:
        return ""
    if tz in _ZONES:
        return _ZONES[tz]
    country = _zone_countries().get(tz, "")
    if not country and tz.startswith(("Australia/",)):
        country = "AU"
    if country in PRICES:
        return country
    if country in _EU:
        return "EU"
    return ""


def _from_file() -> Price | None:
    path = Path(os.environ.get("TVTOP_PRICE_FILE") or Path.home() / ".hypernix" / "tvtop" / "price.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Price(float(data["price_per_kwh"]), str(data.get("currency", "USD")).upper(), "",
                     str(data.get("place", "set in " + path.name)), "file")
    except (OSError, ValueError, KeyError, TypeError):
        return None


def current_price(*, price: float | None = None, currency: str | None = None, region: str | None = None) -> Price:
    """The price to use: given, then the environment, then the file, then the time zone."""
    if price is None:
        try:
            price = float(os.environ["TVTOP_PRICE_PER_KWH"])
        except (KeyError, ValueError):
            price = None
    if price is not None and price >= 0:
        return Price(price, (currency or os.environ.get("TVTOP_CURRENCY") or "USD").upper(), "", "set by you", "set")
    if not region:
        found = _from_file()
        if found:
            return found
    region = (region or os.environ.get("TVTOP_REGION") or "").upper()
    tz = local_timezone()
    source = "region" if region else "time zone"
    region = region or region_for_timezone(tz)
    if region in PRICES:
        value, cur, place = PRICES[region]
        return Price(value, cur, region, place, source, tz)
    return Price(None, "", "", "unknown", "unknown", tz)
