"""Local gzip/IDX fixtures; these do not substitute for official MNIST training."""
import gzip
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np

from data.mnist import read_images, read_labels, load_mnist, batches


class IDXTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def fixture(self, header, body, name="fixture.gz"):
        path = self.root / name
        with gzip.open(path, "wb") as file:
            file.write(header + body)
        return path

    def test_image_big_endian_shape_values(self):
        pixels = np.arange(2*28*28, dtype=np.uint8)
        p = self.fixture(struct.pack(">IIII", 2051, 2, 28, 28), pixels.tobytes())
        result = read_images(p)
        self.assertEqual(result.shape, (2, 28, 28))
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result.ravel(), pixels)

    def test_labels_big_endian(self):
        p = self.fixture(struct.pack(">II", 2049, 4), bytes([0, 9, 3, 5]))
        np.testing.assert_array_equal(read_labels(p), [0, 9, 3, 5])

    def test_image_wrong_magic(self):
        p = self.fixture(struct.pack(">IIII", 2049, 1, 28, 28), bytes(784))
        with self.assertRaises(ValueError):
            read_images(p)

    def test_image_wrong_dimensions(self):
        p = self.fixture(struct.pack(">IIII", 2051, 1, 14, 56), bytes(784))
        with self.assertRaises(ValueError):
            read_images(p)

    def test_image_count_mismatch_and_extra_bytes(self):
        for nbytes in (783, 785):
            with self.subTest(bytes=nbytes):
                p = self.fixture(struct.pack(">IIII", 2051, 1, 28, 28), bytes(nbytes))
                with self.assertRaises(ValueError):
                    read_images(p)

    def test_image_short_header(self):
        p = self.fixture(b"\x00\x01", b"")
        with self.assertRaises(ValueError):
            read_images(p)

    def test_label_wrong_magic(self):
        p = self.fixture(struct.pack(">II", 2051, 2), bytes([0, 1]))
        with self.assertRaises(ValueError):
            read_labels(p)

    def test_label_count_mismatch(self):
        p = self.fixture(struct.pack(">II", 2049, 3), bytes([0, 1]))
        with self.assertRaises(ValueError):
            read_labels(p)

    def test_label_range(self):
        p = self.fixture(struct.pack(">II", 2049, 2), bytes([0, 10]))
        with self.assertRaises(ValueError):
            read_labels(p)

    def test_missing_data_does_not_silently_download(self):
        with self.assertRaises((FileNotFoundError, ValueError)):
            load_mnist(self.root, download=False)

    def test_official_split_count_is_enforced(self):
        for prefix in ("train", "t10k"):
            self.fixture(struct.pack(">IIII", 2051, 2, 28, 28), bytes(2*784), prefix+"-images-idx3-ubyte.gz")
            self.fixture(struct.pack(">II", 2049, 2), bytes([0, 1]), prefix+"-labels-idx1-ubyte.gz")
        with self.assertRaises(ValueError):
            load_mnist(self.root, download=False)


class BatchTests(unittest.TestCase):
    def test_tail_batch_and_order(self):
        x, y = np.arange(14).reshape(7, 2), np.arange(7)
        parts = list(batches(x, y, batch_size=3))
        self.assertEqual([len(a) for a, b in parts], [3, 3, 1])
        np.testing.assert_array_equal(np.concatenate([a for a, b in parts]), x)
        np.testing.assert_array_equal(np.concatenate([b for a, b in parts]), y)

    def test_shuffle_keeps_pairs_and_reproducibility(self):
        x, y = np.arange(60).reshape(30, 2), np.arange(30)
        a = list(batches(x, y, 8, shuffle=True, rng=np.random.default_rng(42)))
        b = list(batches(x, y, 8, shuffle=True, rng=np.random.default_rng(42)))
        ya, yb = np.concatenate([z for _, z in a]), np.concatenate([z for _, z in b])
        np.testing.assert_array_equal(ya, yb)
        self.assertFalse(np.array_equal(ya, y))
        np.testing.assert_array_equal(np.sort(ya), y)
        for bx, by in a:
            np.testing.assert_array_equal(bx[:, 0], by * 2)
        np.testing.assert_array_equal(y, np.arange(30))

    def test_invalid_batch_size_and_length(self):
        with self.assertRaises(ValueError):
            list(batches(np.ones((4, 2)), np.zeros(4), 0))
        with self.assertRaises(ValueError):
            list(batches(np.ones((4, 2)), np.zeros(3), 2))


if __name__ == "__main__":
    unittest.main()
