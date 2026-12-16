"""Parallel lossless RGB/RGBA PNG, one independently compressed strip per worker."""
import os
from concurrent.futures import ThreadPoolExecutor
from struct import pack
import zlib

import numpy as np
from PIL.PngImagePlugin import putchunk


def save_png(file, pixels, metadata=None, *, workers=4, filter_id=1, strategy=zlib.Z_RLE):
    h,w,c = pixels.shape
    if pixels.dtype != np.uint8 or c not in (3,4) or not h or not w or filter_id not in (1,2):
        raise ValueError("Expected nonempty RGB or RGBA bytes and a PNG Sub or Up filter")
    raw = np.empty((h, w*c+1), np.uint8)
    raw[:,0] = filter_id
    dest = raw[:,1:].reshape(h,w,c)
    if filter_id == 1:
        dest[:,0] = pixels[:,0]
        np.subtract(pixels[:,1:], pixels[:,:-1], out=dest[:,1:])
    else:
        dest[0] = pixels[0]
        np.subtract(pixels[1:], pixels[:-1], out=dest[1:])

    threads = min(workers, os.cpu_count() or 1, h)
    parts = np.array_split(raw, threads)

    # A sync flush ends on a byte boundary. Only the final strip sets BFINAL.
    # The outer zlib stream uses one checksum over all filtered scanlines.
    def compress(index):
        compressor = zlib.compressobj(1, wbits=-15, strategy=strategy)
        end = zlib.Z_FINISH if index+1 == threads else zlib.Z_SYNC_FLUSH
        return compressor.compress(parts[index])+compressor.flush(end)

    file.write(b"\x89PNG\r\n\x1a\n")
    putchunk(file,b"IHDR",pack(">IIBBBBB",w,h,8,2 if c==3 else 6,0,0,0))
    if metadata:
        for key, data, *_ in metadata.chunks:
            if key in (b"tEXt", b"iTXt", b"zTXt"):
                putchunk(file, key, data)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        chunks = pool.map(compress, range(threads))
        checksum = zlib.adler32(raw)
        putchunk(file, b"IDAT", b"\x78\x01")
        for compressed in chunks:
            putchunk(file,b"IDAT",compressed)
    putchunk(file,b"IDAT",pack(">I",checksum))
    putchunk(file,b"IEND",b"")
