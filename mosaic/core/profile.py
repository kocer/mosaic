"""Equipment, site and storage settings, persisted as JSON in the user config directory."""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from pathlib import Path


def config_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return Path(base) / "mosaic"


def default_storage_root() -> str:
    pictures = Path(os.path.expanduser("~")) / "Pictures"
    return str((pictures if pictures.is_dir() else Path(os.path.expanduser("~"))) / "mosaic")


@dataclass
class Profile:
    name: str = "default"
    # optics: 0 = unknown (plate solving then runs blind)
    focal_length_mm: float = 0.0
    aperture_mm: float = 0.0
    telescope: str = ""
    # camera
    pixel_um: float = 2.4
    # site / observer
    observer: str = ""
    site_lat_deg: float | None = None
    site_lon_deg: float | None = None      # east positive
    site_elev_m: float | None = None
    # storage
    storage_root: str = field(default_factory=default_storage_root)
    name_template: str = "{target}_{type}_{exposure}_g{gain}_{seq:04d}"
    night_rollover_hour: int = 12         # local hour where one observing night ends

    def pixel_scale_arcsec(self, binning=1):
        """Image scale in arcsec/pixel, or None if the focal length is unknown."""
        if self.focal_length_mm <= 0:
            return None
        return 206.264806 * self.pixel_um * binning / self.focal_length_mm

    def validate(self):
        if self.focal_length_mm < 0 or self.aperture_mm < 0:
            raise ValueError("focal length and aperture must be >= 0")
        if self.site_lat_deg is not None and not -90 <= self.site_lat_deg <= 90:
            raise ValueError("site latitude must be within -90..90")
        if self.site_lon_deg is not None and not -180 <= self.site_lon_deg <= 180:
            raise ValueError("site longitude must be within -180..180")
        if not 0 <= self.night_rollover_hour <= 23:
            raise ValueError("night rollover hour must be 0..23")
        try:
            self.name_template.format(target="t", type="LIGHT", exposure="1s", gain=0, offset=0,
                                      bits=16, bin=1, seq=1, date="2000-01-01", time="000000")
        except (KeyError, IndexError, ValueError) as e:
            raise ValueError(f"bad file-name template: {e}") from None
        return self

    # persistence
    @classmethod
    def load(cls, path: Path | None = None) -> "Profile":
        path = path or config_dir() / "profile.json"
        try:
            raw = json.loads(Path(path).read_text())
        except FileNotFoundError:
            return cls()
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in known}).validate()

    def save(self, path: Path | None = None):
        path = Path(path or config_dir() / "profile.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(dataclasses.asdict(self), indent=2))
        tmp.replace(path)
