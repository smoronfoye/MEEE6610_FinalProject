"""Minimal reader for the TokaMark / FAIR-MAST per-shot zarr stores.

The TokaMark benchmark data is served as one consolidated zarr (v2) store per shot at
``https://s3.echo.stfc.ac.uk/mast/tokamark/v1/<shot>.zarr``. It is read over plain HTTPS with
``requests`` and every chunk that is touched is cached on local disk (data/cache/), so only the
arrays used by this project are downloaded. Uses the open-source ``zarr`` and ``requests``
packages.
"""

from __future__ import annotations

import os
import time
from collections.abc import MutableMapping
from pathlib import Path

import numpy as np
import requests
import zarr

BASE_URL = "https://s3.echo.stfc.ac.uk/mast/tokamark/v1"
DEFAULT_CACHE = Path(os.environ.get("IPCTRL_CACHE", Path(__file__).resolve().parents[3] / "data" / "cache"))

# Signals used by this project, as (zarr group, array name).
SIGNALS = {
    # plasma current and its programmed reference
    "ip": ("summary", "ip"),
    "ip_ref": ("pulse_schedule", "i_plasma"),
    # coil currents / voltages (pf_active time base, ~4 kHz)
    "sol_current": ("pf_active", "solenoid_current"),
    "coil_current": ("pf_active", "coil_current"),
    "coil_voltage": ("pf_active", "coil_voltage"),
    # magnetics (flux loops give the loop voltage via -dpsi/dt)
    "flux_loop": ("magnetics", "flux_loop_flux"),
    # heating / fuelling
    "power_nbi": ("summary", "power_nbi"),
    "ne_line": ("summary", "line_average_n_e"),
    # slow equilibrium quantities (EFIT, ~200 Hz)
    "li": ("equilibrium", "li"),
    "minor_radius": ("equilibrium", "minor_radius"),
    "magnetic_axis_r": ("equilibrium", "magnetic_axis_r"),
    "elongation": ("equilibrium", "elongation"),
    "vloop_efit": ("equilibrium", "vloop_dynamic"),
}


_session = requests.Session()


class CachedHTTPStore(MutableMapping):
    """Read-only zarr store: HTTP GET with an on-disk cache of every key.

    Input : base URL of one shot's zarr store and a local cache directory.
    Behaviour (pseudo-code for store[key]):
        if cache_dir/key exists: return its bytes
        else: GET url/key (retry with back-off); 403/404 -> KeyError; 200 -> save and return
    """

    def __init__(self, url: str, cache_dir: Path, retries: int = 4):
        """Input: zarr store URL, local cache directory, number of HTTP retries."""
        self.url = url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.retries = retries

    def _cache_path(self, key: str) -> Path:
        """Local file path for one zarr key (chunk or metadata file)."""
        return self.cache_dir / key

    def __getitem__(self, key: str) -> bytes:
        """Return the bytes of one zarr key: read the cache if present, else GET url/key (retry with backoff), save atomically, return. 403/404 -> KeyError."""
        path = self._cache_path(key)
        if path.exists():
            return path.read_bytes()
        for attempt in range(self.retries):
            try:
                r = _session.get(f"{self.url}/{key}", timeout=60)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code in (403, 404):
                raise KeyError(key)
            if r.status_code == 200:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(path.suffix + ".tmp")
                tmp.write_bytes(r.content)
                tmp.replace(path)
                return r.content
            time.sleep(2 ** attempt)
        raise OSError(f"failed to fetch {self.url}/{key}")

    def __contains__(self, key) -> bool:  # avoid a network round trip per probe
        """True if the key exists (fetches it, so a later read hits the cache)."""
        try:
            self[key]
            return True
        except KeyError:
            return False

    def __setitem__(self, key, value):
        """Read-only store: writing is refused."""
        raise PermissionError("read-only store")

    def __delitem__(self, key):
        """Read-only store: deleting is refused."""
        raise PermissionError("read-only store")

    def __iter__(self):
        """Listing an HTTP store is not supported (not needed by zarr reads)."""
        raise NotImplementedError

    def __len__(self):
        """Not supported for an HTTP store."""
        raise NotImplementedError


def open_shot(shot: int, cache_dir: Path = DEFAULT_CACHE) -> zarr.Group:
    """Open the consolidated zarr store of one shot.  Input: shot number.  Output: zarr group."""
    store = CachedHTTPStore(f"{BASE_URL}/{shot}.zarr", Path(cache_dir) / f"{shot}.zarr")
    return zarr.open_consolidated(store, mode="r")


def _time_for(group: zarr.Group, grp: str, name: str) -> np.ndarray:
    """Time axis of array grp/name (the dimension whose name starts with 'time')."""
    dims = group[f"{grp}/{name}"].attrs.get("_ARRAY_DIMENSIONS", [])
    tdim = next((d for d in dims if d.startswith("time")), "time")
    return np.asarray(group[f"{grp}/{tdim}"][:], dtype=float)


def load_signal(group: zarr.Group, key: str):
    """Read one signal.

    Input : zarr group of a shot, project key (see SIGNALS) or 'group/name'.
    Output: (time (T,), values (T,) or (T, n_channels), channel names or None).
    Pseudo-code: read the array and its time axis; read channel labels if present;
                 transpose 2-D arrays so time is always the first axis.
    """
    grp, name = SIGNALS.get(key, tuple(key.split("/", 1)))
    arr = group[f"{grp}/{name}"]
    values = np.asarray(arr[:], dtype=float)
    t = _time_for(group, grp, name)
    dims = arr.attrs.get("_ARRAY_DIMENSIONS", [])
    channels = None
    if values.ndim == 2:
        cdim = dims[0] if dims else None
        if cdim and f"{grp}/{cdim}" in group:
            channels = [str(c) for c in group[f"{grp}/{cdim}"][:]]
        if values.shape[1] == t.size and values.shape[0] != t.size:
            values = values.T  # always return (time, channel)
    return t, values, channels


def load_shot(shot: int, keys=None, cache_dir: Path = DEFAULT_CACHE) -> dict:
    """Load the project signals of one shot (downloading and caching as needed).

    Input : shot number, optional list of SIGNALS keys.
    Output: dict key -> (time, values, channels), or None for a signal missing in that shot.
    """
    g = open_shot(shot, cache_dir)
    keys = list(SIGNALS) if keys is None else keys
    out = {"shot": shot}
    for k in keys:
        try:
            out[k] = load_signal(g, k)
        except KeyError:
            out[k] = None
    return out
