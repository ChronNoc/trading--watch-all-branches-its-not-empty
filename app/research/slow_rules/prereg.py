"""The pre-registration's fixed numbers, and the check that its text was not changed.

Every constant here is written in ``docs/SLOW_RULES_PREREGISTRATION.md``; the test suite
fails if the file's hash differs from :data:`PINNED_SHA256`, and :func:`verify` refuses a
verdict at run time. Line endings are normalised first, so a Windows checkout that turns
``\\n`` into ``\\r\\n`` does not count as a change.
"""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

PREREGISTRATION_PATH = Path(__file__).resolve().parents[3] / "docs" / "SLOW_RULES_PREREGISTRATION.md"
PINNED_SHA256 = "31ff18a317e180ba0c42b7868308b1ad03e372bb048bfea8fd328edea3e3599d"

RULES = ("R1", "R1b", "R1t", "R2", "M1", "M2")
FAMILY_SIZE = len(RULES)

SYMBOLS = {"NQ": "NQ.v.0", "ES": "ES.v.0"}
DATA_START = date(2010, 6, 6)
HOLDOUT_DATES = frozenset({date(2026, 11, 4), date(2026, 11, 5), date(2026, 11, 6)})
FORWARD_FROM = date(2026, 11, 17)
MAX_SESSION_GAP_DAYS = 4

COST_POINTS = {"NQ": 1.12, "ES": 0.748}     # one round trip, index points
COST_PRICE_SESSIONS = 250                   # "today's price level" = median close of these

R1T_HISTORY = 250
R1T_PERCENTILE = 70.0
M1_HISTORY = 20
M1_MULTIPLE = 2.0
M2_HISTORY = 14
R2_TARGET_R = 10.0

PERIODS = (
    ("P1", date(2010, 6, 6), date(2013, 12, 31)),
    ("P2", date(2014, 1, 1), date(2017, 12, 31)),
    ("P3", date(2018, 1, 1), date(2021, 12, 31)),
    ("P4", date(2022, 1, 1), date(9999, 12, 31)),
)
AFTER = date(2018, 1, 1)
MIN_SESSIONS_EACH_SIDE = 1500
MIN_TRADE_DAYS_AFTER = 100
T_MIN = 2.5
ALPHA = 0.05
MIN_PERIODS_POSITIVE = 3
ES_T_MIN = 1.0
NULL_DRAWS = 20_000
NULL_PERCENTILE = 95.0
SEED = 20261116
FORWARD_MIN_MINUTES = 370


class PreregistrationChanged(RuntimeError):
    """The pre-registration text differs from the version the code was frozen against."""


def prereg_sha256(path: Path = PREREGISTRATION_PATH) -> str:
    """SHA-256 of the pre-registration with ``\\r\\n`` normalised to ``\\n``."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify(path: Path = PREREGISTRATION_PATH) -> str:
    """Return the hash, or raise if the file is missing or was edited."""
    if not path.is_file():
        raise PreregistrationChanged(f"The pre-registration {path} is missing; no verdict without it.")
    digest = prereg_sha256(path)
    if digest != PINNED_SHA256:
        raise PreregistrationChanged(
            "The pre-registration was edited after it was frozen. A change must be a dated amendment "
            "at the bottom of the file, with the pinned hash updated in the same commit.")
    return digest
