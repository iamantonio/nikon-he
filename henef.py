"""Decoder for Nikon HE / HE* compressed NEF (JPEG XS + intoPIX TicoRAW deviations).

Implements FORMAT.md stage by stage. Output is the 2W x 2H RGGB mosaic
(uint16), bit-exact with Adobe DNG Converter on the reference frames.
"""
from __future__ import annotations

import struct
import numpy as np

# ---------------------------------------------------------------- container

_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
_INT_FMT = {1: "B", 3: "H", 4: "I", 13: "I"}


def _ifd(b, e, off):
    """Entries of the IFD at `off`: tag -> (type, count, offset of the value field)."""
    if off + 2 > len(b):
        raise ValueError("IFD outside the file")
    n = struct.unpack_from(e + "H", b, off)[0]
    if off + 2 + 12 * n > len(b):
        raise ValueError("IFD outside the file")
    d = {}
    for i in range(n):
        t, ty, cnt = struct.unpack_from(e + "HHI", b, off + 2 + 12 * i)
        d[t] = (ty, cnt, off + 2 + 12 * i + 8)
    return d


def _val(b, e, ty, cnt, vo):
    """Raw bytes of an entry's value (inline, or behind its offset)."""
    if ty not in _TYPE_SIZE:
        raise ValueError("unknown TIFF type %d" % ty)
    sz = _TYPE_SIZE[ty] * cnt
    if sz > 4:
        vo = struct.unpack_from(e + "I", b, vo)[0]
    v = b[vo:vo + sz]
    if len(v) != sz:
        raise ValueError("TIFF value outside the file")
    return v


def _ints(b, e, ent):
    """Values of a BYTE / SHORT / LONG entry, read at the entry's own type."""
    ty, cnt, vo = ent
    if ty not in _INT_FMT:
        raise ValueError("TIFF type %d is not an integer" % ty)
    return struct.unpack("%s%d%s" % (e, cnt, _INT_FMT[ty]), _val(b, e, ty, cnt, vo))


class Nef:
    """Just enough TIFF to find the codestream and the maker-note parameters."""

    def __init__(self, path):
        with open(path, "rb") as f:
            self.b = f.read()
        b = self.b
        if b[:2] not in (b"II", b"MM") or len(b) < 8:
            raise ValueError("not a TIFF")
        self.e = "<" if b[:2] == b"II" else ">"
        off = struct.unpack_from(self.e + "I", b, 4)[0]
        d0 = _ifd(b, self.e, off)
        self.make = self._str(d0[271]) if 271 in d0 else ""
        self.model = self._str(d0[272]) if 272 in d0 else ""
        self.orientation = _ints(b, self.e, d0[274])[0] if 274 in d0 else 1
        self.raw = None
        self.width = self.height = 0
        self.mn = {}                                    # MakerNote tag -> (type, count, bytes)
        self.mn_e = "<"
        stack, seen = [off], set()
        while stack:                                    # walk SubIFDs and the EXIF IFD
            o = stack.pop()
            if o in seen:
                continue
            seen.add(o)
            try:
                d = _ifd(b, self.e, o)
                if 330 in d:
                    stack.extend(_ints(b, self.e, d[330]))
                if 34665 in d:                          # the MakerNote lives in the EXIF IFD
                    stack.extend(_ints(b, self.e, d[34665]))
                if 37500 in d and not self.mn:
                    self._makernote(_val(b, self.e, *d[37500]))
                if all(t in d for t in (254, 256, 257, 262, 273, 279)):
                    if (_ints(b, self.e, d[254])[0] == 0
                            and _ints(b, self.e, d[262])[0] == 32803):
                        w = _ints(b, self.e, d[256])[0]
                        if self.raw is None or w > self.width:      # several: take the widest
                            self.raw, self.width = d, w
                            self.height = _ints(b, self.e, d[257])[0]
            except (ValueError, struct.error):
                continue
        if self.raw is None:
            raise ValueError("no CFA strip (not a HE/HE* frame?)")
        self.strip = _ints(b, self.e, self.raw[273])[0]
        self.count = _ints(b, self.e, self.raw[279])[0]
        self.cfa = _val(b, self.e, *self.raw[33422]) if 33422 in self.raw else b"\0\1\1\2"
        if b[self.strip:self.strip + 4] != b"\xff\x10\xff\x50":
            raise ValueError("strip is not a TicoRAW codestream (not a HE/HE* frame?)")
        if self.strip + self.count > len(b):
            raise ValueError("strip runs past the end of the file")

    def _str(self, ent):
        return _val(self.b, self.e, *ent).split(b"\0")[0].decode("latin-1")

    def _makernote(self, mn):
        """Nikon type 3: "Nikon\\0", 4 version bytes, then a TIFF with its own offsets."""
        if mn[:6] != b"Nikon\0":
            return
        inner = mn[10:]
        if inner[:2] not in (b"II", b"MM") or len(inner) < 8:
            return
        e = "<" if inner[:2] == b"II" else ">"
        try:
            d = _ifd(inner, e, struct.unpack_from(e + "I", inner, 4)[0])
        except ValueError:
            return
        self.mn_e = e
        for t in (0x51, 0x3D, 0xC, 0x45):
            if t in d:
                try:
                    self.mn[t] = (d[t][0], d[t][1], _val(inner, e, *d[t]))
                except (ValueError, struct.error):
                    pass

    def _mn(self, tag, fmt):
        """`fmt` unpacked from the start of a maker-note value, or None."""
        c = self.mn.get(tag)
        if c is None or len(c[2]) < struct.calcsize(fmt):
            return None
        return struct.unpack_from(self.mn_e + fmt, c[2], 0)

    @property
    def mode(self):
        """Compression code: 13 = HE, 14 = HE*, 3 = lossless compressed."""
        c = self.mn.get(0x51)
        return struct.unpack_from("<H", c[2], 10)[0] if c and len(c[2]) >= 12 else None

    @property
    def codestream(self):
        return self.b[self.strip:self.strip + self.count]

    @property
    def black(self):
        c = self._mn(0x3D, "4H")
        return list(c) if c else [0, 0, 0, 0]

    @property
    def wb(self):
        """Red and blue multipliers as (num, den, num, den)."""
        return self._mn(0xC, "4I")

    @property
    def crop(self):
        """Recommended crop (x, y, width, height) inside the raw frame."""
        return self._mn(0x45, "4H")


# ---------------------------------------------------------------- header

class Header:
    def __init__(self, cs):
        self.cs = cs
        if cs[:2] != b"\xff\x10":
            raise ValueError("no SOC")
        p = 2
        seg = {}
        for name, code in (("CAP", 0xFF50), ("PIH", 0xFF12), ("CDT", 0xFF13), ("WGT", 0xFF14)):
            if len(cs) < p + 4 or struct.unpack_from(">H", cs, p)[0] != code:
                raise ValueError("no " + name)
            ln = struct.unpack_from(">H", cs, p + 2)[0]
            if ln < 2 or p + 2 + ln > len(cs):
                raise ValueError("bad %s length" % name)
            seg[name] = cs[p + 4:p + 2 + ln]
            p += 2 + ln
        self.main_end = p
        if not seg["CAP"].startswith(b"CONTACT_INTOPIX_"):
            raise ValueError("not a TicoRAW CAP")
        p = seg["PIH"]
        if len(p) < 24:
            raise ValueError("PIH too short")
        (self.Lcod, self.Ppih, self.Plev, self.Wf, self.Hf, self.Cw, self.Hsl,
         self.Nc, self.Ng, self.Ss, self.Bw) = struct.unpack_from(">IHHHHHHBBBB", p, 0)
        self.Fq, self.Br = p[20] >> 4, p[20] & 15
        self.Fslc, self.Ppoc, self.Cpih = p[21] >> 7, (p[21] >> 4) & 7, p[21] & 15
        self.NLx, self.NLy = p[22] >> 4, p[22] & 15
        self.Qpih, self.Fs, self.Rm = (p[23] >> 4) & 3, (p[23] >> 2) & 3, p[23] & 3
        self.vendor = p[24:37]
        cdt = seg["CDT"]
        per = len(cdt) // self.Nc if self.Nc and len(cdt) % self.Nc == 0 else 0
        self.cdt = [cdt[i:i + per] for i in range(0, len(cdt), per)] if per in (2, 3) else []
        wgt = seg["WGT"]
        self.wgt = list(zip(wgt[0::2], wgt[1::2]))
        self.check()

    def check(self):
        if self.Nc != 4 or len(self.cdt) != 4:
            raise ValueError("Nc != 4")
        if self.Cpih != 0 or self.Ppoc != 1 or self.Cw != 0:
            raise ValueError("profile: Cpih/Ppoc/Cw")
        if self.Ng != 4 or self.Ss == 0 or self.Fs != 1:
            raise ValueError("profile: Ng/Ss/Fs")
        if self.Fq > 8 or self.Bw > 20 or not 1 <= self.Br <= 8:
            raise ValueError("profile: Fq/Bw/Br")
        if self.Qpih > 1 or self.Rm > 1:
            raise ValueError("profile: Qpih/Rm")
        if self.Wf % 2 or self.Hf % 4 or self.Wf < 16 or self.Hf < 4:
            raise ValueError("profile: geometry")
        if self.Hsl == 0 or self.NLy != 1:
            raise ValueError("profile: Hsl/NLy")
        if len(self.vendor) < 12:
            raise ValueError("profile: short vendor extension")
        self.levels = []                                # (NLx, NLy) per component
        for cd in self.cdt:
            if cd[1] != 0x11:
                raise ValueError("profile: subsampling")
            # The CDT trailer byte holds this component's levels (0x00 = no wavelet);
            # only an entry without a trailer falls back to the PIH values.
            nlx, nly = (cd[2] >> 4, cd[2] & 15) if len(cd) > 2 else (self.NLx, self.NLy)
            if nly > 1 or (nly == 0 and nlx != 0) or nlx > 8 or nlx < nly:
                raise ValueError("profile: decomposition")
            self.levels.append((nlx, nly))
        nbands = sum(nlx + 3 if nly else 1 for nlx, nly in self.levels)
        if len(self.wgt) != nbands:
            raise ValueError("WGT count %d != %d bands" % (len(self.wgt), nbands))
        if len(self.cs) < self.Wf * self.Hf // 16:
            raise ValueError("codestream too short")

    @property
    def curve(self):
        t = self.vendor
        B = ((t[3] & 0x0F) << 8) | t[4]
        A = ((t[7] & 0x03) << 16) | (t[8] << 8) | t[9]
        C = (t[10] << 8) | t[11]
        return B, A, C


# ---------------------------------------------------------------- band model

class Band:
    __slots__ = ("comp", "w", "groups", "sgroups", "line", "off")

    def __init__(self, hp, comp, w, line, off):
        self.comp, self.w, self.line, self.off = comp, w, line, off
        self.groups = (w + hp.Ng - 1) // hp.Ng
        self.sgroups = (self.groups + hp.Ss - 1) // hp.Ss


class Layout:
    """Band, packet and WGT tables of one codestream (FORMAT.md §7-§10)."""

    def __init__(self, hp):
        W = self.W = hp.Wf // 2
        self.H = hp.Hf // 2
        self.bands = []         # component-major: the order of the precinct-header D bits
        self.low_widths = []    # per component: [LL, coarsest high, ..., finest high], or None
        for c, (nlx, nly) in enumerate(hp.levels):
            if not nly:                                 # no wavelet: one band, two lines
                self.bands.append(Band(hp, c, W, None, 0))
                self.low_widths.append(None)
                continue
            highs, w = [], W
            for _ in range(nlx):                        # high = w / 2, low = w - w / 2
                highs.append(w // 2)
                w -= w // 2
            widths = [w] + highs[::-1]
            off = 0
            for bw in widths:                           # the vertical-low line
                self.bands.append(Band(hp, c, bw, 0, off))
                off += bw
            self.bands.append(Band(hp, c, W - W // 2, 1, 0))        # the vertical-high line
            self.bands.append(Band(hp, c, W // 2, 1, W - W // 2))
            self.low_widths.append(widths)
        # Ppoc = 1: for each vertical half, one packet per component.
        self.packets = [(h, [i for i, bd in enumerate(self.bands)
                             if bd.comp == c and bd.line in (h, None)])
                        for h in (0, 1) for c in range(hp.Nc)]
        # WGT entries follow the order in which bands first appear in the packets.
        order = []
        for _, idx in self.packets:
            order += [i for i in idx if i not in order]
        self.G = np.zeros(len(self.bands), dtype=np.int64)
        self.P = np.zeros(len(self.bands), dtype=np.int64)
        for (g, p), i in zip(hp.wgt, order):
            self.G[i], self.P[i] = g, p
        self.prec_hdr = 5 + (2 * len(self.bands) + 7) // 8          # 12 bytes for 25 bands
        self.nprec = self.H // 2

    def precinct(self, hdr):
        """Parse a precinct header: (Lprc, D per band, GTLI per band)."""
        v = int.from_bytes(hdr, "big")
        nb = len(self.bands)
        tail = 8 * (self.prec_hdr - 5)
        lprc, Q, R = v >> (tail + 16), (v >> (tail + 8)) & 255, (v >> tail) & 255
        D = [(v >> (tail - 2 * (i + 1))) & 3 for i in range(nb)]
        gp = self.G + (self.P < R)
        gtli = np.where(Q < gp, 0, np.minimum(Q - gp, 15))
        return lprc, D, [int(x) for x in gtli]


def frame_slices(cs, hp, lay):
    """Walk SLHs and precinct headers; return [[(hdr_off, data_off, Lprc)]] per slice."""
    out = []
    p = hp.main_end
    for y in range(-(-lay.nprec // hp.Hsl)):
        if cs[p:p + 2] != b"\xff\x20" or p + 6 > len(cs):
            raise ValueError("expected SLH at %d, got %s" % (p, cs[p:p + 2].hex()))
        ln, idx = struct.unpack_from(">HH", cs, p + 2)
        if ln < 4 or idx != y:
            raise ValueError("SLH length %d, index %d (expected %d)" % (ln, idx, y))
        p += 2 + ln
        prec = []
        for _ in range(min(hp.Hsl, lay.nprec - y * hp.Hsl)):
            lprc = int.from_bytes(cs[p:p + 3], "big")
            if p + lay.prec_hdr + lprc > len(cs):
                raise ValueError("truncated codestream")
            prec.append((p, p + lay.prec_hdr, lprc))
            p += lay.prec_hdr + lprc
        out.append(prec)
    if cs[p:p + 2] != b"\xff\x11":
        raise ValueError("expected EOC at %d, got %s" % (p, cs[p:p + 2].hex()))
    return out


# ---------------------------------------------------------------- synthesis

def _synth(L, H, n):
    """1-D reversible 5/3 synthesis along axis 0; L has ceil(n/2) rows, H floor(n/2)."""
    ceil, floor = L.shape[0], H.shape[0]
    if not floor:
        return L.astype(np.int64)
    Hm1 = np.concatenate([H[:1], H[:ceil - 1]])         # H[k-1], with H[-1] = H[0]
    Hk = H if ceil == floor else np.concatenate([H, H[-1:]])        # H[len] = H[len-1]
    out = np.empty((n,) + L.shape[1:], dtype=np.int64)
    ev = L - ((Hm1 + Hk + 2) >> 2)
    nxt = ev[1:] if ceil > floor else np.concatenate([ev[1:], ev[-1:]])
    out[0::2] = ev
    out[1::2] = H + ((ev[:floor] + nxt) >> 1)
    return out


def _wavelet(pl, widths):
    """Horizontal then frame-wide vertical inverse 5/3 on one component plane.

    `widths` are the bands of the vertical-low line, [LL, coarsest high, ..., finest high].
    """
    H, W = pl.shape
    lo = pl[0::2].T                                     # columns first, so axis 0 is x
    cur, off = lo[:widths[0]], widths[0]
    for bw in widths[1:]:
        cur = _synth(cur, lo[off:off + bw], cur.shape[0] + bw)
        off += bw
    hi = pl[1::2].T
    hi = _synth(hi[:W - W // 2], hi[W - W // 2:], W)
    return _synth(cur.T, hi.T, H)                       # no restart at slice boundaries


def _shift(a, dy, dx):
    """a[y + dy][x + dx] for a one-step shift, clamping at the plane edges."""
    if dy < 0:
        return np.vstack([a[:1], a[:-1]])
    if dy > 0:
        return np.vstack([a[1:], a[-1:]])
    if dx < 0:
        return np.hstack([a[:, :1], a[:, :-1]])
    if dx > 0:
        return np.hstack([a[:, 1:], a[:, -1:]])
    return a


def _stx(Y, R, D, B):
    """Inverse Star-Tetrix (FORMAT.md §16), in place, with edge clamping."""
    Y -= (_shift(D, -1, 0) + _shift(_shift(D, -1, 0), 0, 1) + D + _shift(D, 0, 1)) >> 3
    D += (_shift(Y, 0, -1) + Y + _shift(_shift(Y, 0, -1), 1, 0) + _shift(Y, 1, 0)) >> 2
    dy = (R + _shift(R, 0, 1) + _shift(B, -1, 0) + B) >> 3
    dd = (_shift(B, 0, -1) + B + R + _shift(R, 1, 0)) >> 3
    Y -= dy
    D -= dd
    dr = (_shift(Y, 0, -1) + Y + _shift(D, -1, 0) + D) >> 2
    db = (D + _shift(D, 0, 1) + Y + _shift(Y, 1, 0)) >> 2
    R += dr
    B += db


def curve(v, B, A, C):
    i = np.clip(v + 32768, 0, 65535)
    d = i - C
    q = np.where(d < 0, -(d * d), (((d * A + 32768) >> 16) ** 2))
    return np.clip(B + ((q + 163840) >> 18), 0, 16383).astype(np.uint16)


# ---------------------------------------------------------------- decode

def decode_packet(u8, pos, end, hp, lay, packet, Ds, gtlis, refs, planes, row0):
    """Decode one packet at `pos` into the component planes; return the next offset.

    `refs` maps a band index to (GCLIs, GTLI) of its previous line in this slice.
    """
    h, idx = packet
    if pos + 7 > end:
        raise ValueError("packet header overruns the precinct")
    v = int.from_bytes(u8[pos:pos + 7].tobytes(), "big")
    Dr, Ldat, Lcnt, Lsgn = v >> 55, (v >> 35) & 0xFFFFF, (v >> 15) & 0xFFFFF, v & 0x7FFF
    pos += 7
    # ---- significance: one bit per significance group, 1 = insignificant
    sig = {}
    if not Dr:
        coded = [i for i in idx if Ds[i] & 2]
        nbytes = (sum(lay.bands[i].sgroups for i in coded) + 7) // 8
        if pos + nbytes > end:
            raise ValueError("significance sub-packet overruns the precinct")
        bits = np.unpackbits(u8[pos:pos + nbytes])
        k = 0
        for i in coded:
            n = lay.bands[i].sgroups
            sig[i] = np.repeat(bits[k:k + n] == 0, hp.Ss)[:lay.bands[i].groups]
            k += n
        pos += nbytes
    if pos + Lcnt + Ldat + Lsgn > end:
        raise ValueError("sub-packets overrun the precinct")
    # ---- GCLI
    bits = np.unpackbits(u8[pos:pos + Lcnt])
    gcli = {}
    if Dr:                                              # raw: Br bits per group, absolute
        k = 0
        weights = 1 << np.arange(hp.Br - 1, -1, -1)
        for i in idx:
            n = lay.bands[i].groups * hp.Br
            if k + n > len(bits):
                raise ValueError("GCLI sub-packet overrun")
            gcli[i] = bits[k:k + n].reshape(-1, hp.Br).astype(np.int64) @ weights
            k += n
    else:                                               # unary codes end at each 0 bit
        zeros = np.flatnonzero(bits == 0)
        k = 0
        for i in idx:
            bd, gtli = lay.bands[i], gtlis[i]
            s = sig.get(i)                              # None: every group is coded
            n = bd.groups if s is None else int(s.sum())
            if k + n > len(zeros):
                raise ValueError("GCLI sub-packet overrun")
            ends = zeros[k:k + n]
            x = np.diff(ends, prepend=zeros[k - 1] if k else -1) - 1
            k += n
            if n and x.max() > 64:
                raise ValueError("unary too long")
            ref = refs.get(i) if Ds[i] & 1 else None
            if ref is None:                             # zero prediction (also at a slice start)
                g = np.full(bd.groups, gtli, dtype=np.int64)
                g[s if s is not None else slice(None)] += x
            else:                                       # vertical prediction
                top, gtli_top = ref
                m_top = np.maximum(top, max(gtli_top, gtli))
                g = np.full(bd.groups, gtli, dtype=np.int64) if hp.Rm == 1 else m_top.copy()
                m = m_top if s is None else m_top[s]
                thr = m - gtli
                delta = np.where(x > 2 * thr, x - thr, np.where(x & 1, -((x + 1) >> 1), x >> 1))
                g[s if s is not None else slice(None)] = m + delta
            gcli[i] = g
    for i in idx:
        if len(gcli[i]) and gcli[i].max() > hp.Bw:
            raise ValueError("GCLI %d > Bw" % gcli[i].max())
    pos += Lcnt
    # ---- data: per group, GCLI - GTLI nibbles, most significant bit plane first
    d = u8[pos:pos + Ldat]
    nib = np.empty(2 * Ldat, dtype=np.int64)
    nib[0::2], nib[1::2] = d >> 4, d & 15
    mags = {}
    k = 0
    for i in idx:
        bd, gtli = lay.bands[i], gtlis[i]
        n = np.maximum(gcli[i] - gtli, 0)               # groups at or below GTLI are zero
        if bd.groups and n.max() > 15:
            raise ValueError("more than 15 bit planes")
        tot = int(n.sum())
        if k + tot > len(nib):
            raise ValueError("data sub-packet overrun")
        seg = nib[k:k + tot]
        k += tot
        grp = np.repeat(np.arange(bd.groups), n)        # group of each nibble
        plane = n[grp] - 1 - (np.arange(tot) - (np.cumsum(n) - n)[grp])
        m = np.empty((bd.groups, 4), dtype=np.int64)
        for j in range(4):                              # bit 3 of a nibble is coefficient 0
            m[:, j] = np.bincount(grp, ((seg >> (3 - j)) & 1) << plane, bd.groups)
        cur = m.ravel() << gtli
        if gtli:                                        # uniform dequantisation (§13)
            s = (n + 1).repeat(4)
            r = np.zeros_like(cur)
            while cur.any():
                r += cur
                cur = cur >> s
            cur = r
        mags[i] = cur
    pos += Ldat
    # ---- sign: one bit per non-zero coefficient, including those past the band end
    bits = np.unpackbits(u8[pos:pos + Lsgn])
    k = 0
    for i in idx:
        bd, vals = lay.bands[i], mags[i]
        nz = np.flatnonzero(vals)
        if k + len(nz) > len(bits):
            raise ValueError("sign sub-packet overrun")
        neg = nz[bits[k:k + len(nz)] == 1]
        vals[neg] = -vals[neg]
        k += len(nz)
        row = row0 + (h if bd.line is None else bd.line)
        planes[bd.comp][row, bd.off:bd.off + bd.w] = vals[:bd.w] << hp.Fq
        refs[i] = (gcli[i], gtlis[i])
    return pos + Lsgn


def decode_planes(cs, hp, lay, progress=None):
    """Entropy-decode the codestream into the four `<< Fq` coefficient planes (§9-§14)."""
    u8 = np.frombuffer(cs, dtype=np.uint8)
    planes = [np.zeros((lay.H, lay.W), dtype=np.int64) for _ in range(hp.Nc)]
    sl = frame_slices(cs, hp, lay)
    for si, precs in enumerate(sl):
        refs = {}                                       # GCLI prediction resets per slice
        for pi, (hoff, doff, lprc) in enumerate(precs):
            _, Ds, gtlis = lay.precinct(cs[hoff:doff])
            pos = doff
            for packet in lay.packets:
                pos = decode_packet(u8, pos, doff + lprc, hp, lay, packet, Ds, gtlis, refs,
                                    planes, 2 * (si * hp.Hsl + pi))
        if progress:
            progress(si, len(sl))
    return planes


def reconstruct(planes, hp, lay):
    """Coefficient planes -> RGGB mosaic: wavelet, Star-Tetrix, curve (§15-§18)."""
    planes = [pl.copy() if w is None else _wavelet(pl, w) for pl, w in zip(planes, lay.low_widths)]
    _stx(planes[0], planes[1], planes[2], planes[3])
    B, A, C = hp.curve
    out = np.empty((lay.H * 2, lay.W * 2), dtype=np.uint16)
    out[0::2, 0::2] = curve(planes[1], B, A, C)
    out[0::2, 1::2] = curve(planes[0], B, A, C)
    out[1::2, 0::2] = curve(planes[2], B, A, C)
    out[1::2, 1::2] = curve(planes[3], B, A, C)
    return out


def decode(path, progress=None):
    nef = Nef(path)
    cs = nef.codestream
    hp = Header(cs)
    if (hp.Wf, hp.Hf) != (nef.width, nef.height):
        raise ValueError("PIH %dx%d != IFD %dx%d" % (hp.Wf, hp.Hf, nef.width, nef.height))
    lay = Layout(hp)
    return reconstruct(decode_planes(cs, hp, lay, progress), hp, lay), nef, hp


if __name__ == "__main__":
    import sys, time
    if len(sys.argv) < 2:
        sys.exit("usage: henef.py <file.NEF> [out.npy]")
    t = time.time()
    img, nef, hp = decode(sys.argv[1], progress=lambda i, n: print("slice %d/%d" % (i + 1, n), end="\r"))
    print("\n%dx%d in %.1fs  curve=%s" % (img.shape[1], img.shape[0], time.time() - t, hp.curve))
    np.save(sys.argv[2] if len(sys.argv) > 2 else "out.npy", img)
