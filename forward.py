"""Build the reference's coefficient planes by forward-transforming Adobe's DNG.

fwd_stx and fwd_wavelet are the exact inverses of henef._stx and henef._wavelet. The
transfer curve is not invertible (65536 inputs, 16384 outputs), so ref_planes picks the
smallest preimage of each raw value: its planes are close to the camera's, not equal.
"""
import numpy as np
import henef as H


def fwd_1d(x):
    """Forward 5/3 along axis 0 -> (L, H), the inverse of henef._synth."""
    L = x[0::2].astype(np.int64)
    Hh = x[1::2].astype(np.int64)
    ceil, floor = len(L), len(Hh)
    if not floor:
        return L, Hh
    nxt = L[1:] if ceil > floor else np.concatenate([L[1:], L[-1:]])
    Hh = Hh - ((L[:floor] + nxt) >> 1)
    Hm1 = np.concatenate([Hh[:1], Hh[:ceil - 1]])
    Hk = Hh if ceil == floor else np.concatenate([Hh, Hh[-1:]])
    return L + ((Hm1 + Hk + 2) >> 2), Hh


def fwd_wavelet(pl, widths):
    """Frame-wide vertical then horizontal forward 5/3 on one component plane.

    `widths` is the component's Layout.low_widths entry; the result uses the plane
    layout of FORMAT.md §14.
    """
    out = np.empty(pl.shape, dtype=np.int64)
    lo, hi = fwd_1d(pl)                         # vertical first: synthesis does it last
    out[1::2] = np.concatenate(fwd_1d(hi.T)).T  # one level: [LH | HH]
    cur, highs = lo.T, []
    for _ in widths[1:]:                        # finest level first
        cur, hh = fwd_1d(cur)
        highs.append(hh)
    out[0::2] = np.concatenate([cur] + highs[::-1]).T
    return out


def fwd_stx(Y, R, D, B):
    Y = Y.copy(); R = R.copy(); D = D.copy(); B = B.copy()
    # undo step 4
    R -= (H._shift(Y, 0, -1) + Y + H._shift(D, -1, 0) + D) >> 2
    B -= (D + H._shift(D, 0, 1) + Y + H._shift(Y, 1, 0)) >> 2
    # undo step 3
    Y += (R + H._shift(R, 0, 1) + H._shift(B, -1, 0) + B) >> 3
    D += (H._shift(B, 0, -1) + B + R + H._shift(R, 1, 0)) >> 3
    # undo step 2
    D -= (H._shift(Y, 0, -1) + Y + H._shift(H._shift(Y, 0, -1), 1, 0) + H._shift(Y, 1, 0)) >> 2
    # undo step 1
    Y += (H._shift(D, -1, 0) + H._shift(H._shift(D, -1, 0), 0, 1) + D + H._shift(D, 0, 1)) >> 3
    return Y, R, D, B


def ref_planes(mosaic, hp):
    """Coefficient planes (components 0..3, `<< Fq` domain) for a reference mosaic.

    `mosaic` is the RGGB array or the path of its .npy file; `hp` is the henef.Header
    of the NEF it came from.
    """
    a = (np.load(mosaic) if isinstance(mosaic, str) else np.asarray(mosaic)).astype(np.int64)
    lay = H.Layout(hp)
    vv = np.arange(-32768, 32768, dtype=np.int64)
    rr = H.curve(vv, *hp.curve).astype(np.int64)
    inv = vv[np.minimum(np.searchsorted(rr, np.arange(16384)), len(vv) - 1)]
    v = inv[a]                                  # mosaic in the << Fq domain
    planes = fwd_stx(v[0::2, 1::2], v[0::2, 0::2], v[1::2, 0::2], v[1::2, 1::2])
    return [p if w is None else fwd_wavelet(p, w) for p, w in zip(planes, lay.low_widths)]
