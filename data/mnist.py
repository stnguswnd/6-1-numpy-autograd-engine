"""Read official MNIST gzip/IDX files directly, without dataset loaders."""
from pathlib import Path
import gzip
import hashlib
import struct
import urllib.request

import numpy as np

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
         "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")


def _payload(path):
    try:
        with gzip.open(path, "rb") as source:
            return source.read()
    except (OSError, EOFError) as exc:
        raise ValueError(f"Invalid gzip IDX: {path}") from exc


def read_images(path):
    payload = _payload(path)
    if len(payload) < 16:
        raise ValueError("Truncated image header")
    magic, count, rows, columns = struct.unpack(">IIII", payload[:16])
    if magic != 2051 or count == 0 or (rows, columns) != (28, 28):
        raise ValueError("Expected magic 2051, positive count, 28x28 images")
    if len(payload) != 16 + count * rows * columns:
        raise ValueError("Image byte count does not match header")
    return np.frombuffer(payload, dtype=np.uint8, offset=16).reshape(count, rows, columns)


def read_labels(path):
    payload = _payload(path)
    if len(payload) < 8:
        raise ValueError("Truncated label header")
    magic, count = struct.unpack(">II", payload[:8])
    if magic != 2049 or count == 0 or len(payload) != 8 + count:
        raise ValueError("Expected magic 2049 and exact positive label count")
    labels = np.frombuffer(payload, dtype=np.uint8, offset=8)
    if np.any(labels > 9):
        raise ValueError("Labels must be digits 0 through 9")
    return labels


def download_mnist(root="data/raw"):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        destination = root / filename
        if destination.exists():
            continue
        temporary = destination.with_suffix(destination.suffix + ".part")
        request = urllib.request.Request(BASE_URL + filename, headers={"User-Agent": "NumPy-MNIST/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        (read_images if "images" in filename else read_labels)(temporary)
        temporary.replace(destination)
    return root


def source_manifest(root="data/raw"):
    return [{"filename": name, "url": BASE_URL + name,
             "bytes": (Path(root) / name).stat().st_size,
             "sha256": hashlib.sha256((Path(root) / name).read_bytes()).hexdigest()}
            for name in FILES]


def load_mnist(root="data/raw", download=False):
    root = download_mnist(root) if download else Path(root)
    missing = [name for name in FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing IDX files {missing}; use --download or provide --data-dir")
    train_images, test_images = read_images(root / FILES[0]), read_images(root / FILES[2])
    train_labels, test_labels = read_labels(root / FILES[1]), read_labels(root / FILES[3])
    if len(train_images) != len(train_labels) or len(test_images) != len(test_labels):
        raise ValueError("Image/label counts differ")
    if len(train_images) != 60000 or len(test_images) != 10000:
        raise ValueError("Expected official split: 60000 training and 10000 test examples")
    return (train_images.reshape(-1, 784).astype(np.float64) / 255.0, train_labels,
            test_images.reshape(-1, 784).astype(np.float64) / 255.0, test_labels)


def batches(x, y, batch_size=128, shuffle=False, rng=None):
    if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if len(x) != len(y):
        raise ValueError("Batch image/label counts differ")
    indices = np.arange(len(x))
    if shuffle:
        (rng if rng is not None else np.random.default_rng()).shuffle(indices)
    for start in range(0, len(x), batch_size):
        selection = indices[start:start + batch_size]
        yield x[selection], y[selection]
