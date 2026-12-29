"""Standalone Pure-NumPy Code-as-Model Track A for Penn-Fudan Pedestrian Segmentation."""
import base64, zlib, numpy as np

_P = np.frombuffer(zlib.decompress(base64.b85decode("c-jG&0B8U8Hou(WC-pYIoZ~0>HpQImCjmG6oB=360WAQq04pz_FqANMFr6)LEdT%j0E0DyHBB>6Dx)k<GDs-}EF&@ZCvYltFtH|&DF-scC<-fGER!%fEetI3D{(5aII=kFH0v}3tUfOyt|+WQt3a&3C|)dGtyCVstOGD^nwKi78l8@^A9k({s~j~?EP5>jfE2LXtW3GstT;*")), dtype=np.float16).astype(np.float32)
_D = 25
_MU, _SD, _W, _B, _TH = _P[:_D], _P[_D:2*_D], _P[2*_D:3*_D], float(_P[3*_D]), -0.4000

def _box(x, k):
    r = k // 2
    xp = np.pad(x, ((0, 0), (r, r), (r, r), (0, 0)), mode="edge")
    c = np.pad(np.cumsum(xp, axis=2, dtype=np.float32), ((0, 0), (0, 0), (1, 0), (0, 0)))
    h = c[:, :, k:, :] - c[:, :, :-k, :]
    c2 = np.pad(np.cumsum(h, axis=1, dtype=np.float32), ((0, 0), (1, 0), (0, 0), (0, 0)))
    return (c2[:, k:, :, :] - c2[:, :-k, :, :]) / float(k * k)

def _feat(X):
    N, h, w, _ = X.shape
    r, g, b = X[..., 0:1], X[..., 1:2], X[..., 2:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    opp = np.concatenate([lum, (r - g) * 0.7071, (r + g - 2.0 * b) * 0.4082], axis=-1)
    m5, m15, m27 = _box(opp, 5), _box(opp, 15), _box(opp, 27)
    s7 = np.sqrt(np.maximum(_box(lum * lum, 7) - _box(lum, 7) ** 2, 0.0) + 1e-6)
    gx, gy = np.zeros_like(lum), np.zeros_like(lum)
    gx[:, :, 1:-1, :] = lum[:, :, 2:, :] - lum[:, :, :-2, :]
    gy[:, 1:-1, :, :] = lum[:, 2:, :, :] - lum[:, :-2, :, :]
    gmag = np.sqrt(gx * gx + gy * gy + 1e-6)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h, dtype=np.float32),
                         np.linspace(-1.0, 1.0, w, dtype=np.float32), indexing="ij")
    pos = np.broadcast_to(np.stack([yy, xx, yy * yy, xx * xx], axis=-1)[None], (N, h, w, 4))
    return np.concatenate([opp, m5, m15, m27, m5 - opp.mean((1, 2), keepdims=True), s7,
                           gmag, _box(gmag, 7), _box(gmag, 15), _box(np.abs(gx), 9), _box(np.abs(gy), 9), pos], axis=-1)

def predict_masks(X):
    Z = (_feat(X.astype(np.float32)) - _MU) / _SD
    S = (Z @ _W + _B)[..., None]
    return (_box(S, 5)[..., 0] >= _TH).astype(np.uint8)
