"""Verified sparse storage for deterministic tampered volumes."""

from medtamper.delta.format import DeltaError
from medtamper.delta.reader import DeltaCache, DeltaSample

__all__ = ["DeltaCache", "DeltaError", "DeltaSample"]
