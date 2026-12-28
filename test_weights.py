"""Unit tests for weights.py; they need numpy only: python test_weights.py"""

import io
import os
import pickle
import tempfile
import unittest
import zipfile
from collections import OrderedDict

import numpy as np

from weights import read_tensors


class Net:
    """Pickled below under the name that TorchScript gives a module."""


class Wrapper(Net):
    """The same, for a module of a script's own."""


class FloatStorage:
    pass


class LongStorage:
    pass


def _rebuild_tensor_v2(*args):
    raise NotImplementedError("only pickled by name")


NAMES = {
    b"Net": b"__torch__.net",
    b"Wrapper": b"__torch__",
    b"FloatStorage": b"torch",
    b"LongStorage": b"torch",
    b"_rebuild_tensor_v2": b"torch._utils",
}


class Tensor:
    """Pickles as torch writes a tensor: a view of ``values``, which data/<key> holds."""

    def __init__(self, values, size, stride, offset=0):
        self.values, self.view = values, (offset, size, stride)

    def __reduce__(self):
        return _rebuild_tensor_v2, (self.values, *self.view, False, OrderedDict())


class _Pickler(pickle.Pickler):
    def __init__(self, archive, *args):
        super().__init__(*args)
        self.archive, self.count = archive, 0

    def persistent_id(self, obj):
        if not isinstance(obj, np.ndarray):
            return None
        key, self.count = str(self.count), self.count + 1
        self.archive.writestr(f"net/data/{key}", obj.tobytes())
        storage = FloatStorage if obj.dtype == np.float32 else LongStorage
        return "storage", storage, key, "cpu", obj.size


def module(kind=Net, **attributes):
    net = kind()
    vars(net).update(attributes)
    return net


class ReadTensors(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "net.pt")

    def read(self, tree):
        """What read_tensors makes of ``tree``, written the way torch.jit.save lays it out."""
        with zipfile.ZipFile(self.path, "w") as archive:
            body = io.BytesIO()
            _Pickler(archive, body, 2).dump(tree)
            data = body.getvalue()
            for name, home in NAMES.items():
                own = b"c" + __name__.encode() + b"\n" + name + b"\n"
                data = data.replace(own, b"c" + home + b"\n" + name + b"\n")
            archive.writestr("net/data.pkl", data)
        return read_tensors(self.path)

    def test_names_shapes_and_values(self):
        weight = np.arange(8, dtype=np.float32)
        tensors = self.read(
            module(
                training=False,
                body=module(
                    head=module(weight=Tensor(weight, (2, 3), (3, 1), offset=2), bias=None)
                ),
                steps=Tensor(np.array([7]), (), ()),
            )
        )
        self.assertEqual(sorted(tensors), ["body.head.weight", "steps"])
        self.assertEqual(tensors["body.head.weight"].tolist(), [[2, 3, 4], [5, 6, 7]])
        # torch.from_numpy warns about read-only memory.
        self.assertTrue(tensors["body.head.weight"].flags.writeable)
        self.assertEqual(tensors["steps"].shape, ())
        self.assertEqual(int(tensors["steps"]), 7)

    def test_a_wrapped_network_gives_the_same_names(self):
        head = module(weight=Tensor(np.ones(1, dtype=np.float32), (1,), (1,)))
        tensors = self.read(module(Wrapper, model=module(head=head)))
        self.assertEqual(list(tensors), ["head.weight"])

    def test_refuses_a_function_and_does_not_run_it(self):
        marker = self.path + ".ran"

        class Payload:
            def __reduce__(self):
                return os.mkdir, (marker,)

        with self.assertRaisesRegex(pickle.UnpicklingError, "mkdir"):
            self.read(module(weight=Payload()))
        self.assertFalse(os.path.exists(marker))

    def test_follows_the_strides(self):
        values = np.arange(6, dtype=np.float32)
        tensors = self.read(module(weight=Tensor(values, (3, 2), (1, 3))))
        self.assertEqual(tensors["weight"].tolist(), [[0, 3], [1, 4], [2, 5]])

    def test_refuses_a_tensor_that_leaves_its_data(self):
        values = np.arange(6, dtype=np.float32)
        with self.assertRaises(ValueError):
            self.read(module(weight=Tensor(values, (3, 2), (2, 1), offset=1)))

    def test_says_when_a_file_is_not_torchscript(self):
        weight = Tensor(np.ones(1, dtype=np.float32), (1,), (1,))
        with self.assertRaisesRegex(pickle.UnpicklingError, "not a TorchScript export"):
            self.read(OrderedDict(weight=weight))


if __name__ == "__main__":
    unittest.main()
