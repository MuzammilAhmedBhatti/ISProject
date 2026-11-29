"""StegoKit - the attack side: hide AES-256-GCM encrypted files inside images."""

from .api import (CapacityError, ExtractionError, HideResult, RevealResult, capacity_bytes,
                  hide, hide_in_carrier, reveal, reveal_from_carrier)
from .methods import METHODS

__all__ = ["CapacityError", "ExtractionError", "HideResult", "RevealResult", "METHODS",
           "capacity_bytes", "hide", "hide_in_carrier", "reveal", "reveal_from_carrier"]
