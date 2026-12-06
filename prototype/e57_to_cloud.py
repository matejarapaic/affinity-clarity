"""Read an E57 scan in chunks and voxel-downsample it to a small .npz the prototype can work with.

Some scanners write colour values up to 65535 while declaring an 8-bit range in the header, which
makes pye57's normal readers fail (ErrorValueNotRepresentable). This reader asks libE57 for
16-bit colour buffers directly and scales to 8 bit afterwards.

Usage: python e57_to_cloud.py INPUT.e57 OUTPUT.npz [voxel_size_m=0.05]
Output arrays: xyz (float32, shifted by `origin`), rgb (uint8), origin (float64, 3).
"""
import sys
import numpy as np
import pye57
from pye57 import libe57

CHUNK = 5_000_000


def _buf(e, name, arr):
    return libe57.SourceDestBuffer(e.image_file, name, arr, len(arr), True, True)


def voxel_unique(xyz, voxel):
    key = np.floor(xyz / voxel).astype(np.int64)
    key -= key.min(axis=0)
    dims = key.max(axis=0) + 1
    flat = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    _, idx = np.unique(flat, return_index=True)
    return idx


def main(src, dst, voxel=0.05):
    e = pye57.E57(src)
    header = e.get_header(0)
    total = header.point_count
    print("points in file:", total, flush=True)

    x = np.empty(CHUNK, np.float64)
    y = np.empty(CHUNK, np.float64)
    z = np.empty(CHUNK, np.float64)
    r = np.empty(CHUNK, np.uint16)
    g = np.empty(CHUNK, np.uint16)
    b = np.empty(CHUNK, np.uint16)
    bufs = libe57.VectorSourceDestBuffer()
    for name, arr in (("cartesianX", x), ("cartesianY", y), ("cartesianZ", z),
                      ("colorRed", r), ("colorGreen", g), ("colorBlue", b)):
        bufs.append(_buf(e, name, arr))
    reader = header.points.reader(bufs)

    xyz_parts, rgb_parts = [], []
    origin = None
    done = 0
    while True:
        n = reader.read()
        if n == 0:
            break
        pts = np.stack([x[:n], y[:n], z[:n]], axis=1)
        ok = np.isfinite(pts).all(axis=1)
        col = np.stack([r[:n], g[:n], b[:n]], axis=1)[ok]
        pts = pts[ok]
        if origin is None:
            origin = np.median(pts, axis=0)
        pts = pts - origin
        idx = voxel_unique(pts, voxel)
        xyz_parts.append(pts[idx].astype(np.float32))
        rgb_parts.append(col[idx])
        done += n
        print(f"  read {done}/{total}  kept {sum(len(p) for p in xyz_parts)}", flush=True)
    reader.close()

    xyz = np.concatenate(xyz_parts)
    col = np.concatenate(rgb_parts)
    del xyz_parts, rgb_parts
    # final global dedupe across chunk borders
    idx = voxel_unique(xyz.astype(np.float64), voxel)
    xyz, col = xyz[idx], col[idx]
    cmax = int(col.max())
    rgb = (col >> 8).astype(np.uint8) if cmax > 255 else col.astype(np.uint8)
    print("colour max in file:", cmax, "(treated as %s)" % ("16-bit" if cmax > 255 else "8-bit"), flush=True)
    print("after voxel %.3f m: %d points" % (voxel, len(xyz)), flush=True)
    print("extent (m):", xyz.max(0) - xyz.min(0), flush=True)
    np.savez_compressed(dst, xyz=xyz, rgb=rgb, origin=origin)
    print("saved", dst, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.05)
