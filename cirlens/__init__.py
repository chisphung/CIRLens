"""CIRLens: debug composed image retrieval models and datasets in the browser.

The public API is small:

* :class:`cirlens.CIRDataset`, :class:`cirlens.Query`, :class:`cirlens.Partition`
  and :func:`cirlens.register_dataset` describe a dataset;
* :class:`cirlens.CIRModel` and :func:`cirlens.register_model` describe a model;
* :func:`cirlens.run` computes a results bundle that ``cirlens serve`` shows.

Importing this package does not import torch, so saved bundles can be browsed
without the model dependencies installed.
"""

__version__ = "0.1.0"

from .data.base import CIRDataset, Partition, Query  # noqa: E402
from .registry import register_dataset, register_model  # noqa: E402
from .models.base import CIRModel  # noqa: E402


def run(*args, **kwargs):
    """Compute a results bundle. See :func:`cirlens.analysis.runner.run`."""
    from .analysis.runner import run as _run

    return _run(*args, **kwargs)


__all__ = [
    "__version__",
    "CIRDataset",
    "CIRModel",
    "Partition",
    "Query",
    "register_dataset",
    "register_model",
    "run",
]
