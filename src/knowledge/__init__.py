"""Knowledge base for STRIDE threats and countermeasures."""

from .loader import load_countermeasures, load_threats

__all__ = ["load_threats", "load_countermeasures"]
