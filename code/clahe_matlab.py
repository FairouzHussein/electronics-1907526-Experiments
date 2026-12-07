"""Python re-implementation of MATLAB adapthisteq (CLAHE) for uint8 grayscale images.

Follows the published algorithm of MATLAB's adapthisteq (Image Processing Toolbox):
  - image padded symmetrically so that it divides into NumTiles tiles of even size;
  - per-tile 256-bin histogram, clipped at
        clip = ceil(N/bins) + round(ClipLimit * (N - ceil(N/bins)))   (N = pixels per tile)
    with the excess redistributed as in MATLAB's clipHistogram;
  - per-tile mapping to a 'uniform', 'rayleigh' (alpha = 0.4) or 'exponential' distribution;
  - bilinear interpolation between the four neighbouring tile mappings (half tiles at borders).
Default call matching the archived scripts:
    clahe_matlab(I, clip_limit=0.02, distribution='rayleigh')      # 8 x 8 tiles
"""
import numpy as np


def _clip_histogram(h, clip, nbins):
    h = h.astype(np.int64).copy()
    total_excess = int(np.maximum(h - clip, 0).sum())
    avg_inc = total_excess // nbins
    upper = clip - avg_inc
    for k in range(nbins):
        if h[k] > clip:
            h[k] = clip
        elif h[k] > upper:
            total_excess -= clip - h[k]
            h[k] = clip
        else:
            total_excess -= avg_inc
            h[k] += avg_inc
    k = 0
    while total_excess != 0:
        step = max(nbins // total_excess, 1)
        for m in range(k, nbins, step):
            if h[m] < clip:
                h[m] += 1
                total_excess -= 1
                if total_excess == 0:
                    break
        k += 1
        if k >= nbins:
            k = 0
    return h


def _mapping(h, npix, distribution, alpha):
    cs = np.cumsum(h).astype(np.float64)
    if distribution == "uniform":
        m = np.minimum(cs / npix, 1.0)
    elif distribution == "rayleigh":
        hconst = 2 * alpha ** 2
        vmax = 1 - np.exp(-1 / hconst)
        val = vmax * (cs / npix)
        val[val >= 1] = 1 - np.finfo(float).eps
        m = np.minimum(np.sqrt(-hconst * np.log(1 - val)), 1.0)
    elif distribution == "exponential":
        vmax = 1 - np.exp(-alpha)
        val = vmax * cs / npix
        val[val >= 1] = 1 - np.finfo(float).eps
        m = np.minimum(-1 / alpha * np.log(1 - val), 1.0)
    else:
        raise ValueError(distribution)
    # grayxform: LUT in [0,1] applied to uint8 -> round to uint8 (MATLAB rounds half away from zero)
    return np.floor(m * 255 + 0.5).astype(np.float64)


def clahe_matlab(I, clip_limit=0.01, num_tiles=(8, 8), nbins=256, distribution="uniform", alpha=0.4):
    I = np.asarray(I)
    assert I.dtype == np.uint8 and I.ndim == 2, "uint8 grayscale image expected"
    H, W = I.shape
    pads, tdim = [], []
    for d, n in zip((H, W), num_tiles):
        if d % n == 0:
            t, pad = d // n, 0
        else:
            t = d // n + 1
            pad = t * n - d
        if t % 2 == 1:
            t += 1
            pad += n
        pads.append((pad // 2, pad - pad // 2))
        tdim.append(t)
    P = np.pad(I, pads, mode="symmetric")
    th, tw = tdim
    npix = th * tw
    min_clip = int(np.ceil(npix / nbins))
    clip = min_clip + int(np.floor(clip_limit * (npix - min_clip) + 0.5))

    ny, nx = num_tiles
    maps = np.empty((ny, nx, 256))
    for r in range(ny):
        for c in range(nx):
            tile = P[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
            h = np.bincount(tile.ravel(), minlength=256)
            if nbins != 256:
                raise NotImplementedError("only 256 bins")
            h = _clip_histogram(h, clip, nbins)
            maps[r, c] = _mapping(h, npix, distribution, alpha)

    out = np.empty(P.shape, dtype=np.float64)
    row0 = 0
    for k in range(ny + 1):
        if k == 0:
            nr, mr = th // 2, (0, 0)
        elif k == ny:
            nr, mr = th // 2, (ny - 1, ny - 1)
        else:
            nr, mr = th, (k - 1, k)
        col0 = 0
        for l in range(nx + 1):
            if l == 0:
                nc, mc = tw // 2, (0, 0)
            elif l == nx:
                nc, mc = tw // 2, (nx - 1, nx - 1)
            else:
                nc, mc = tw, (l - 1, l)
            px = P[row0:row0 + nr, col0:col0 + nc]
            ul, ur = maps[mr[0], mc[0]][px], maps[mr[0], mc[1]][px]
            bl, br = maps[mr[1], mc[0]][px], maps[mr[1], mc[1]][px]
            rw = np.arange(nr)[:, None]; rrw = np.arange(nr, 0, -1)[:, None]
            cw = np.arange(nc)[None, :]; crw = np.arange(nc, 0, -1)[None, :]
            out[row0:row0 + nr, col0:col0 + nc] = (rrw * (crw * ul + cw * ur) + rw * (crw * bl + cw * br)) / (nr * nc)
            col0 += nc
        row0 += nr
    out = np.floor(out + 0.5)   # assignment into uint8 rounds half away from zero
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out[pads[0][0]:pads[0][0] + H, pads[1][0]:pads[1][0] + W]
