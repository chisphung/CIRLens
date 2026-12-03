"""Name -> class registries for datasets and models, plus plugin loading.

Built-in models are registered lazily (by import path) so that importing
cirlens never imports torch. Custom datasets and models register themselves
with the decorators below; ``--plugin`` imports the module that defines them.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Callable, Dict, Iterable, Type

_DATASETS: Dict[str, type] = {}
_MODELS: Dict[str, type] = {}

# name -> "module:attribute", imported on first use.
_BUILTIN_DATASETS = {
    "fashioniq": "cirlens.data.fashioniq:FashionIQ",
    "cirr": "cirlens.data.cirr:CIRR",
    "circo": "cirlens.data.circo:CIRCO",
    "jsonl": "cirlens.data.jsonl:JSONLDataset",
}
_BUILTIN_MODELS = {
    "clip_sum": "cirlens.models.clip_sum:CLIPSum",
    "clip4cir": "cirlens.models.clip4cir:CLIP4Cir",
}


def register_dataset(name: str) -> Callable[[type], type]:
    """Class decorator that makes a :class:`CIRDataset` subclass available by name."""

    def deco(cls: type) -> type:
        cls.name = name
        _DATASETS[name] = cls
        return cls

    return deco


def register_model(name: str) -> Callable[[type], type]:
    """Class decorator that makes a :class:`CIRModel` subclass available by name."""

    def deco(cls: type) -> type:
        cls.name = name
        _MODELS[name] = cls
        return cls

    return deco


def _import_attr(spec: str):
    module, attr = spec.split(":")
    return getattr(importlib.import_module(module), attr)


def get_dataset(name: str) -> Type:
    if name not in _DATASETS and name in _BUILTIN_DATASETS:
        _import_attr(_BUILTIN_DATASETS[name])
    if name not in _DATASETS:
        raise KeyError(f"unknown dataset {name!r}; known: {sorted(dataset_names())}")
    return _DATASETS[name]


def get_model(name: str) -> Type:
    if name not in _MODELS and name in _BUILTIN_MODELS:
        _import_attr(_BUILTIN_MODELS[name])
    if name not in _MODELS:
        raise KeyError(
            f"unknown model {name!r}; known: {sorted(model_names())}. "
            "Custom models are loaded with --plugin path/to/module.py"
        )
    return _MODELS[name]


def dataset_names() -> Iterable[str]:
    return set(_DATASETS) | set(_BUILTIN_DATASETS)


def model_names() -> Iterable[str]:
    return set(_MODELS) | set(_BUILTIN_MODELS)


def load_plugin(spec: str) -> None:
    """Import a plugin given as a module name (``my_pkg.models``) or a ``.py`` path."""
    path = Path(spec)
    if spec.endswith(".py") or path.is_file():
        path = path.expanduser().resolve()
        mod_name = f"cirlens_plugin_{abs(hash(str(path)))}"
        loaded = sys.modules.get(mod_name)
        if loaded is not None:
            return
        module_spec = importlib.util.spec_from_file_location(mod_name, path)
        if module_spec is None or module_spec.loader is None:
            raise ImportError(f"cannot import plugin {spec}")
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[mod_name] = module
        module_spec.loader.exec_module(module)
    else:
        importlib.import_module(spec)


def load_plugins(specs: Iterable[str]) -> None:
    for spec in specs or ():
        load_plugin(spec)
