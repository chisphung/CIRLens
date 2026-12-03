"""Dataset loaders. Built-in loaders are imported on demand by the registry."""
from .base import CIRDataset, Partition, Query

__all__ = ["CIRDataset", "Partition", "Query"]
