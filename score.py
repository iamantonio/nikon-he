"""Score a decode against a reference mosaic: score.py <file.NEF> [ref.npy | ref.dng]"""
import sys
import numpy as np
import henef as H

if len(sys.argv) < 2:
    sys.exit(__doc__)
ref = sys.argv[2] if len(sys.argv) > 2 else "ref/s1_raw.npy"
if ref.lower().endswith(".dng"):
    import rawpy
    with rawpy.imread(ref) as r:
        b = r.raw_image.astype(np.int32)
else:
    b = np.load(ref).astype(np.int32)
img, _, _ = H.decode(sys.argv[1])
if img.shape != b.shape:
    sys.exit("shape %s != reference %s" % (img.shape, b.shape))
d = np.abs(img.astype(np.int32) - b)
print("MEANABS %.3f  EXACT %.2f%%  MAX %d" % (d.mean(), 100 * (d == 0).mean(), d.max()))
sys.exit(0 if d.max() == 0 else 1)
