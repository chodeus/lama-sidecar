"""Reads the tensors of a TorchScript archive without torch, and without running its code.

The archive is a zip: data.pkl holds the module tree, data/<key> the raw values its tensors view.
"""

from __future__ import annotations

import pickle
import zipfile
from collections import OrderedDict

import numpy as np

_DTYPES = {"FloatStorage": "<f4", "LongStorage": "<i8"}


class _Module:
    """Stands in for every TorchScript class; unpickling only sets its attributes."""


def _tensor(
    values: np.ndarray, offset: int, size: tuple[int, ...], stride: tuple[int, ...], *_
) -> np.ndarray:
    step = values.itemsize
    # numpy refuses a view that leaves the buffer.
    return np.ndarray(size, values.dtype, values, offset * step, [s * step for s in stride])


class _TreeUnpickler(pickle.Unpickler):
    """Builds the module tree. A name that a tree of tensors does not need is refused."""

    def __init__(self, archive: zipfile.ZipFile, root: str) -> None:
        super().__init__(archive.open(f"{root}/data.pkl"))
        self._archive = archive
        self._root = root

    def find_class(self, module: str, name: str) -> object:
        if module.split(".", 1)[0] == "__torch__":
            return _Module
        if module == "torch" and name in _DTYPES:
            return _DTYPES[name]
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _tensor
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        raise pickle.UnpicklingError(f"unsupported name in the model file: {module}.{name}")

    def persistent_load(self, pid: tuple) -> np.ndarray:
        _, dtype, key, _, _ = pid
        # bytearray: torch.from_numpy wants memory that it may write to.
        return np.frombuffer(
            bytearray(self._archive.read(f"{self._root}/data/{key}")), dtype
        )


def _collect(module: _Module, prefix: str, tensors: dict[str, np.ndarray]) -> None:
    for name, value in vars(module).items():
        if isinstance(value, _Module):
            _collect(value, f"{prefix}{name}.", tensors)
        elif isinstance(value, np.ndarray):
            tensors[prefix + name] = value


def read_tensors(path: str) -> dict[str, np.ndarray]:
    """Every tensor of the network in the archive, by its state_dict name (generator.model.34.bias)."""
    with zipfile.ZipFile(path) as archive:
        root = archive.namelist()[0].split("/", 1)[0]
        tree = _TreeUnpickler(archive, root).load()
    if not isinstance(tree, _Module):
        raise pickle.UnpicklingError(f"{path} is not a TorchScript export")
    tensors: dict[str, np.ndarray] = {}
    # Some exports wrap the network, which is then the wrapper's "model".
    _collect(getattr(tree, "model", tree), "", tensors)
    return tensors
