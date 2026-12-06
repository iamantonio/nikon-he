# nikon-he

A small Python/NumPy decoder for Nikon **High Efficiency (HE / HE\*)** NEF raw files, written
for the Nikon Z6 III. It reads the JPEG XS / intoPIX TicoRAW codestream inside the NEF and
returns the RGGB mosaic as a `uint16` array.

## Status

- Bit-exact with Adobe DNG Converter on the Z6 III full-frame HE\* frames it has been tested on
  (every photosite identical).
- Not yet tested: plain HE mode, DX-crop frames, and other camera bodies. The decoder takes its
  geometry from the codestream header, so these may work, but nothing here verifies them.
- A 24 MP frame decodes in about 2.5 seconds.

## Usage

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python henef.py photo.NEF out.npy      # writes the 14-bit RGGB mosaic
```

```python
import henef
img, nef, hp = henef.decode("photo.NEF")   # img: (height, width) uint16, RGGB
print(nef.mode, nef.black, nef.crop)        # 14 = HE*, 13 = HE; black levels; crop rectangle
```

To check a decode against Adobe, convert the same NEF with Adobe DNG Converter and run:

```sh
.venv/bin/python score.py photo.NEF photo.dng    # exits 0 only if every photosite matches
```

No sample photos are included in this repository.

## Files

| File | Purpose |
|---|---|
| `henef.py` | The decoder: container, header, entropy decoding, inverse wavelet, inverse Star-Tetrix, transfer curve. |
| `score.py` | Compares a decode with a reference mosaic (`.npy`) or an Adobe DNG. |
| `forward.py` | Forward wavelet and Star-Tetrix, for turning a reference mosaic back into coefficient planes when debugging. |
| `FORMAT.md` | The format description the decoder implements. |

## Credits

`FORMAT.md` is an unmodified copy of `docs/FORMAT.md` from
[lukaj99/ticoraw](https://github.com/lukaj99/ticoraw) (commit `2cb2ba30be`), a clean-room Rust
decoder for the same format, © 2026 Luka Jovanovic, licensed MIT OR Apache-2.0. Both licence
texts are in `third_party/ticoraw/`. Links inside it to `compat.md` and the README refer to
that repository; see its README for a patent notice concerning JPEG XS and TicoRAW. The
Python code in this repository was written against that document.
