"""Daily U.S. market factors from Kenneth French's data library (Section 5 of the paper).

The series is the CRSP value-weighted market excess return since 1926, which exchange
price feeds do not cover, so it is read from the library that the paper uses.
"""

import io
import zipfile
from pathlib import Path

import pandas as pd
import requests

from src import config

COLUMNS = {"Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml", "RF": "rf"}


class DataLoadError(RuntimeError):
    """The factor file could not be downloaded or does not have the expected format."""


def _download_archive(cache_dir: Path) -> bytes:
    path = cache_dir / "F-F_Research_Data_Factors_daily_CSV.zip"
    if path.exists():
        return path.read_bytes()
    try:
        response = requests.get(config.FRENCH_DAILY_URL, timeout=config.DOWNLOAD_TIMEOUT_SECONDS)
        response.raise_for_status()
    except requests.RequestException as error:
        raise DataLoadError(f"Download of the French factor file failed: {error}") from error
    if not response.content.startswith(b"PK"):
        raise DataLoadError("The French data library did not return a zip archive")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return response.content


def parse_french_daily(text: str) -> pd.DataFrame:
    """Parse the daily three-factor CSV (percent returns) into a date-indexed table."""
    lines = text.splitlines()
    header = next((i for i, line in enumerate(lines) if line.startswith(",Mkt-RF")), None)
    if header is None:
        raise DataLoadError("Header row ',Mkt-RF,...' not found in the factor file")
    rows = [line.split(",") for line in lines[header + 1:] if line[:8].isdigit()]
    if not rows:
        raise DataLoadError("The factor file has no daily rows")
    names = [name.strip() for name in lines[header].split(",")[1:]]
    if names != list(COLUMNS):
        raise DataLoadError(f"Unexpected factor columns: {names}")
    table = pd.DataFrame(
        [[float(value) for value in row[1:]] for row in rows],
        columns=list(COLUMNS.values()),
        index=pd.DatetimeIndex(pd.to_datetime([row[0] for row in rows], format="%Y%m%d"), name="date"),
    )
    if not table.index.is_monotonic_increasing or table.index.has_duplicates:
        raise DataLoadError("Factor file dates are not strictly increasing")
    # -99.99 and -999 are the library's missing-value codes.
    if table.isin([-99.99, -999.0]).any().any():
        raise DataLoadError("The factor file contains missing-value codes")
    return table


def load_french_daily(cache_dir: str = config.DATA_CACHE_DIR) -> pd.DataFrame:
    """Download (once) and parse the full daily factor history."""
    archive = _download_archive(Path(cache_dir))
    with zipfile.ZipFile(io.BytesIO(archive)) as handle:
        text = handle.read(handle.namelist()[0]).decode("latin-1")
    return parse_french_daily(text)


def load_market_excess_returns(
    start: str = config.SAMPLE_START,
    end: str = config.SAMPLE_END,
    cache_dir: str = config.DATA_CACHE_DIR,
) -> pd.Series:
    """Daily Mkt-RF in percent between ``start`` and ``end`` (both inclusive)."""
    returns = load_french_daily(cache_dir)["mkt_rf"].loc[start:end]
    if returns.empty:
        raise DataLoadError(f"No observations between {start} and {end}")
    return returns
