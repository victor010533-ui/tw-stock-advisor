from .base import Strategy
from .inst_follow import InstitutionalFollow
from .breakout import VolumeBreakout

STRATEGIES = {
    "inst_follow": InstitutionalFollow,
    "breakout": VolumeBreakout,
}

__all__ = ["Strategy", "InstitutionalFollow", "VolumeBreakout", "STRATEGIES"]
