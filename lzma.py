"""
Compatibility shim for environments where CPython was built without _lzma.

This project does not rely on lzma functionality directly, but torchvision
imports `lzma` at module import time. Providing this lightweight module allows
the rest of the ML stack to run.
"""


class LZMAError(Exception):
    pass


FORMAT_AUTO = 0
FORMAT_XZ = 1
FORMAT_ALONE = 2
FORMAT_RAW = 3
CHECK_NONE = 0
CHECK_CRC32 = 1
CHECK_CRC64 = 4
CHECK_SHA256 = 10


def compress(data, *args, **kwargs):
    raise LZMAError("lzma compression is unavailable in this Python build.")


def decompress(data, *args, **kwargs):
    raise LZMAError("lzma decompression is unavailable in this Python build.")


class LZMAFile:
    def __init__(self, *args, **kwargs):
        raise LZMAError("LZMAFile is unavailable in this Python build.")


def open(*args, **kwargs):
    raise LZMAError("lzma.open is unavailable in this Python build.")
