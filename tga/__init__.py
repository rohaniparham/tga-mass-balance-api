"""Scientific processing package for the TGA mass-balance API."""

from .parser import ParsedTGA, parse_trios_txt

__all__ = ["ParsedTGA", "parse_trios_txt"]
