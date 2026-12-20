"""Compatibility import: both datasets use the same sparse Random-SDP baseline."""

from .random_search import random_search as extended_random_search

__all__ = ["extended_random_search"]
