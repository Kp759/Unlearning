"""Load the original local torch score caches without a PyTorch dependency."""
import collections
import io
import pickle
import zipfile

import numpy as np


def tensor(arr, offset, size, stride, *_):
    return np.ndarray(shape=size, dtype=arr.dtype, buffer=arr, offset=offset*arr.itemsize,
                      strides=tuple(s*arr.itemsize for s in stride))


class Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return tensor
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if module == "torch":
            return {"BoolStorage": np.bool_, "FloatStorage": np.float32,
                    "LongStorage": np.int64, "HalfStorage": np.float16}[name]
        raise ValueError((module, name))

    def persistent_load(self, key):
        kind, dtype, name, _, length = key
        if kind != "storage":
            raise ValueError(kind)
        return np.frombuffer(self.archive.read(self.prefix+"data/"+name), dtype=dtype, count=length)


def readpt(path):
    with zipfile.ZipFile(path) as archive:
        entry = next(k for k in archive.namelist() if k.endswith("/data.pkl"))
        reader = Reader(io.BytesIO(archive.read(entry)))
        reader.archive = archive
        reader.prefix = entry.removesuffix("data.pkl")
        return reader.load()
