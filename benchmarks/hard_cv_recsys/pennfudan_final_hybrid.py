"""Standalone Pure-NumPy Code-as-Model Final Hybrid for Penn-Fudan Pedestrian Segmentation.
Architecture: Opponent-Color + Border-Saliency + Zero-Byte 5x5 Random Conv + Multi-Scale Zero-Byte RFF-700
              -> 2-Stage Spatial Context Cascade (RFF-240) + 4-bit Nibble Weights + Horizontal-Flip TTA.
"""
import base64, zlib, numpy as np

_RAW = zlib.decompress(base64.b85decode("c-oy$J!n%=6i$a!5I0*za5Bkz_a=GGd#~@NEh3uc-q$FICHI_{U{Onwn+OiJP5K88k+v=l4lU{sQFIfB+D={UAnG8Bql2O-qF6ytLIoG!3v_UC@Z%iL`Of+H?z!#sX6u9APCsgW)PJR)w7%(G1HW5c<XD#xS`8&qx6KuE#=K=*G(tWW*aB<Xm+f_D!wH3&_Otj){V8qJC|RcOwAW;m?$KV5=kzWOlQ3=4`y@uM=x_B6B4gcjou2F;jo(Y2vU4<?j9A<HM10zOs9mGG?8jtx;!JYc95VJKe<UX3YlCZpTh5mA-nwJ%vza+&v<((FVwcD&)%1Cih^5Imxez@|Qgn<Si6zMj-PF&K<=D1%fV_$*(oGX~!lw2?`@0o%5!<m1pPxuxjqltuY=5!1b<~{ddys1OZCRhJ&(>G#O)6yUc=T#+&Eu8c93Gc0crLn)VhI|<j)!KhJXz#*0O3tVYpUc~Tqtb;B>&m(F5ZapY77djJSzk?TqtNYUe%an0|QH}+9O0Za~{>WCo6lgAs5jZ$tlS5nc~QZh*mLEMg;T(2FX#N5`dlX?G$=`fa{NaK_K)MUKRyMH{iT83nG93|HO_^VW;@1{GIZG4g!H<;Mcm(fOlT|PryGI{%zYKLp{#T2wj<O<XFb5RfgxTV|88}+RqoIDK!YbjWy57gd2?IfoDNVQB?>L1*+h9Dj#*Tc3Qd(=oKQ5tnP?nrJ?{z6<*K_vqD2YR9^zDdRWi|xJoir5ja;s7=)5=MAl)v?n;hMMx5@3y!2!-n=2n~!^9t>ZvQj"))
_DH, _D2, _DR1, _DR2 = 55, 17, 700, 240
_ST = np.frombuffer(_RAW[:288], dtype=np.float16).astype(np.float32)
_MU1, _SD1 = _ST[:_DH], _ST[_DH:2*_DH]
_MU2, _SD2 = _ST[2*_DH:2*_DH+_D2], _ST[2*_DH+_D2:]
_U1 = np.frombuffer(_RAW[288:666], dtype=np.uint8)
_W1 = np.stack([_U1 >> 4, _U1 & 15], axis=1).ravel()[:_DR1 + _DH].astype(np.float32) * 3.33516767e-02 + -1.61297366e-01
_U2 = np.frombuffer(_RAW[666:], dtype=np.uint8)
_W2 = np.stack([_U2 >> 4, _U2 & 15], axis=1).ravel()[:_DR2 + _D2].astype(np.float32) * 2.05718562e-02 + -9.74371657e-02
_B1, _B2, _TH = -1.10550845e+00, -9.16858613e-01, -0.3000

_RNG_C = np.random.default_rng(2027)
_K5 = _RNG_C.standard_normal((25, 12)).astype(np.float32)
_K5 -= _K5.mean(0, keepdims=True); _K5 /= (np.linalg.norm(_K5, axis=0, keepdims=True) + 1e-6)

_RNG1 = np.random.default_rng(7777)
_R1 = _RNG1.standard_normal((_DH, _DR1)).astype(np.float32) * np.concatenate([
    np.full(250, 0.12, np.float32), np.full(250, 0.25, np.float32), np.full(200, 0.45, np.float32)
])[None, :]
_O1 = _RNG1.uniform(0.0, 2.0 * np.pi, size=(_DR1,)).astype(np.float32)

_RNG2 = np.random.default_rng(8888)
_R2 = _RNG2.standard_normal((_D2, _DR2)).astype(np.float32) * 0.35
_O2 = _RNG2.uniform(0.0, 2.0 * np.pi, size=(_DR2,)).astype(np.float32)

def _box(x, k):
    r = k // 2
    xp = np.pad(x, ((0, 0), (r, r), (r, r), (0, 0)), mode="edge")
    c = np.pad(np.cumsum(xp, axis=2, dtype=np.float32), ((0, 0), (0, 0), (1, 0), (0, 0)))
    h = c[:, :, k:, :] - c[:, :, :-k, :]
    c2 = np.pad(np.cumsum(h, axis=1, dtype=np.float32), ((0, 0), (1, 0), (0, 0), (0, 0)))
    return (c2[:, k:, :, :] - c2[:, :-k, :, :]) / float(k * k)

def _feat1(X):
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
    base = np.concatenate([opp, m5, m15, m27, m5 - opp.mean((1, 2), keepdims=True), s7,
                           gmag, _box(gmag, 7), _box(gmag, 15), _box(np.abs(gx), 9), _box(np.abs(gy), 9), pos], axis=-1)
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1e-5)
    border = np.concatenate([X[:, :4, :, :].reshape(N, -1, 3), X[:, :, :4, :].reshape(N, -1, 3),
                             X[:, :, -4:, :].reshape(N, -1, 3)], axis=1).mean(1)[:, None, None, :]
    bg_d = np.sqrt(np.sum((_box(X, 5) - border) ** 2, axis=-1, keepdims=True) + 1e-6)
    col_d = np.broadcast_to(lum.mean(1, keepdims=True) - lum.mean((1, 2), keepdims=True), (N, h, w, 1))
    col_s = np.broadcast_to(sat.mean(1, keepdims=True), (N, h, w, 1))
    lp = np.pad(lum[..., 0], ((0, 0), (2, 2), (2, 2)), mode="edge")
    conv = np.lib.stride_tricks.sliding_window_view(lp, (5, 5), axis=(1, 2)).reshape(N, h, w, 25) @ _K5
    return np.concatenate([base, sat, _box(sat, 9), bg_d, _box(bg_d, 15), col_d, col_s,
                           _box(np.maximum(conv, 0.0), 7), _box(np.maximum(-conv, 0.0), 7)], axis=-1).astype(np.float32)

def _score_one(X):
    N, h, w, _ = X.shape
    F1 = _feat1(X)
    S1 = np.empty((N, h, w, 1), dtype=np.float32)
    for i in range(N):
        z = ((F1[i] - _MU1) / _SD1).reshape(-1, _DH)
        S1[i, ..., 0] = (np.concatenate([np.cos(z @ _R1 + _O1), z], axis=1) @ _W1 + _B1).reshape(h, w)
    P1 = 1.0 / (1.0 + np.exp(-np.clip(S1 * 2.5, -10.0, 10.0)))
    p3, p7, p15, p27 = _box(P1, 3), _box(P1, 7), _box(P1, 15), _box(P1, 27)
    col_p = np.broadcast_to(P1.mean(1, keepdims=True), P1.shape)
    row_p = np.broadcast_to(P1.mean(2, keepdims=True), P1.shape)
    up = np.roll(p3, 4, axis=1); up[:, :4] = p3[:, :4]
    dn = np.roll(p3, -4, axis=1); dn[:, -4:] = p3[:, -4:]
    lf = np.roll(p3, 4, axis=2); lf[:, :, :4] = p3[:, :, :4]
    rt = np.roll(p3, -4, axis=2); rt[:, :, -4:] = p3[:, :, -4:]
    F2 = np.concatenate([P1, p3, p7, p15, p27, col_p, row_p, up, dn, lf, rt, P1 * p7, p3 * col_p, F1[..., -4:]], axis=-1)
    out = np.empty((N, h, w, 1), dtype=np.float32)
    for i in range(N):
        z2 = ((F2[i] - _MU2) / _SD2).reshape(-1, _D2)
        out[i, ..., 0] = (np.concatenate([np.cos(z2 @ _R2 + _O2), z2], axis=1) @ _W2 + _B2).reshape(h, w)
    return _box(out, 3)[..., 0]

def predict_masks(X):
    Xf = X.astype(np.float32)
    s = 0.5 * (_score_one(Xf) + _score_one(Xf[:, :, ::-1, :])[:, :, ::-1])
    return (s >= _TH).astype(np.uint8)
