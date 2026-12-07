"""Deterministic CZI reader: single-threaded, finest subblock per pixel wins."""
import czifile
import imagecodecs
import numpy as np


def _decode(raw, compression, dtype, stored_shape):
    """Decoded subblock values reshaped to stored_shape."""
    n = int(np.prod(stored_shape))
    if compression == 0:
        data = np.frombuffer(raw, dtype=dtype)
    elif compression == 4:
        data = np.asarray(imagecodecs.jxr_decode(raw)).reshape(-1)
    elif compression == 2:
        data = np.frombuffer(imagecodecs.lzw_decode(raw), dtype=dtype)
    elif compression == 1:
        data = np.frombuffer(imagecodecs.jpeg_decode(raw), dtype=dtype)
    else:
        raise ValueError(f"unsupported CZI compression code {compression}")
    if data.size < n:
        raise ValueError(f"decoded {data.size} values, need {n} for shape {stored_shape}")
    return data[:n].reshape(stored_shape)


def read_czi(path):
    """(C, Y, X) array in the file dtype; pixels outside every subblock are 0."""
    with czifile.CziFile(path) as czi:
        shape5 = czi.shape
        start = czi.start
        n_ch, H, W = shape5[1], shape5[2], shape5[3]
        entries = []
        for e in czi.filtered_subblock_directory:
            dims = {d.dimension: d for d in e.dimension_entries}
            seg = e.data_segment()
            entries.append((dims["C"].start, dims["Y"].start, dims["X"].start,
                            e.shape[2], e.shape[3], e.stored_shape[2], e.stored_shape[3],
                            seg.data_offset, seg.data_size, e.dtype, e.compression))
        dtype = entries[0][9]

    tiles = []
    with open(path, "rb") as f:
        for c0, y0, x0, ly, lx, sy, sx, off, size, edtype, comp in entries:
            f.seek(off)
            dec = _decode(f.read(size), comp, np.dtype(edtype), (sy, sx))
            fy, fx = ly / sy, lx / sx
            if abs(fy - round(fy)) < 1e-6 and abs(fx - round(fx)) < 1e-6 and (round(fy), round(fx)) != (1, 1):
                dec = np.repeat(np.repeat(dec, int(round(fy)), axis=0), int(round(fx)), axis=1)
            elif (fy, fx) != (1, 1):
                raise ValueError(f"non-integer zoom factor ({fy}, {fx}) not supported")
            tiles.append((max(ly / sy, lx / sx), c0, y0 - start[2], x0 - start[3], dec))

    canvas = np.zeros((n_ch, H, W), dtype=dtype)
    for res, c0, ys, xs, dec in sorted(tiles, key=lambda t: -t[0]):
        ys0, ye0 = max(ys, 0), min(ys + dec.shape[0], H)
        xs0, xe0 = max(xs, 0), min(xs + dec.shape[1], W)
        if ye0 <= ys0 or xe0 <= xs0:
            continue
        canvas[c0, ys0:ye0, xs0:xe0] = dec[ys0 - ys:ye0 - ys, xs0 - xs:xe0 - xs]
    return canvas