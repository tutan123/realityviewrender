"""Bounded binary PCD reader for XYZ returns in Turing's Japan driving samples."""

import struct
from pathlib import Path

import numpy as np
from numba import njit


@njit(cache=True)
def decompress_lzf(src, length):
    dst = np.empty(length, np.uint8)
    i = j = 0
    while i < len(src):
        ctrl = int(src[i])
        i += 1
        if ctrl < 32:
            n = ctrl + 1
            if i + n > len(src) or j + n > length:
                raise ValueError("Bad PCD literal")
            for k in range(n):
                dst[j + k] = src[i + k]
            i += n
        else:
            n = ctrl >> 5
            if n == 7:
                if i >= len(src):
                    raise ValueError("Truncated PCD match length")
                n += int(src[i])
                i += 1
            if i >= len(src):
                raise ValueError("Truncated PCD distance")
            distance = ((ctrl & 31) << 8) + int(src[i]) + 1
            i += 1
            n += 2
            if distance > j or j + n > length:
                raise ValueError("Bad PCD match")
            for k in range(n):
                dst[j + k] = dst[j + k - distance]
        j += n
    if j != length:
        raise ValueError("Truncated PCD payload")
    return dst


def load_xyz(path):
    with Path(path).open("rb") as f:
        header = {}
        for _ in range(32):
            row = f.readline(1024).decode("ascii").strip().split()
            if not row or row[0].startswith("#"):
                continue
            header[row[0]] = row[1:]
            if row[0] == "DATA":
                break
        n = int(header["POINTS"][0])
        fields = header["FIELDS"]
        sizes = list(map(int, header["SIZE"]))
        if (
            fields[:3] != ["x", "y", "z"]
            or sizes[:3] != [4] * 3
            or header["TYPE"][:3] != ["F"] * 3
            or len(sizes) != len(fields)
            or header.get("COUNT", ["1"] * len(fields)) != ["1"] * len(fields)
            or not 0 < n <= 2000000
            or not all(0 < s <= 8 for s in sizes)
            or sum(sizes) > 64
        ):
            raise ValueError("Expected binary PCD with float32 XYZ")
        size = n * sum(sizes)
        if header["DATA"] == ["binary_compressed"]:
            compressed, expanded = struct.unpack("<II", f.read(8))
            if expanded != size or not 0 < compressed <= size * 2:
                raise ValueError("Unexpected PCD size")
            payload = f.read(compressed)
            if len(payload) != compressed:
                raise ValueError("Truncated compressed PCD")
            data = decompress_lzf(np.frombuffer(payload, np.uint8), size)
            xyz = np.frombuffer(data, "<f4", 3 * n).reshape(3, n).T
        elif header["DATA"] == ["binary"]:
            xyz = np.ndarray(
                (n, 3), "<f4", buffer=f.read(size), strides=(sum(sizes), 4)
            )
        else:
            raise ValueError("Unsupported PCD encoding")
    return xyz[np.isfinite(xyz).all(1) & (np.abs(xyz).max(1) > 0.01)]
