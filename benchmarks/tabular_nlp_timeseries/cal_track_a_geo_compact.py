"""California Housing Track A: Ultra-Compact Geo-Anchor Coastal Distance Symbolic Regressor (Pure NumPy)."""
import base64, zlib
import numpy as np

STRATEGY_NAME = "CalHousing Track-A: Geo-Anchor Coastal Distance Symbolic Linear (int8)"
_N = 30
_BIAS = 2.07189
_ANCH = np.array([[-122.42,37.77],[-121.89,37.34],[-118.24,34.05],[-117.16,32.72],[-121.49,38.58],[-119.70,34.42]], np.float32)
_RAW = zlib.decompress(base64.b85decode("c-jG&0B8Ss*K|-QPoYN!NBl*@Lli!%Oi@41GG{&9H|jz_LeW4OLrOy+K_f6JFDo=HE!!+NDik*oH6bt}FU|@BKt@1KN(DOSInz0tKfE=CO<gloE1EKIICen4KXpJbL2y92J;F1=G7~i<GC?sxF7r2XH(fOeHEtt$CGq$JFM(2a(bn|`BKR`h9q{}54gL)J`vU>}1pNWDS~y+".encode("ascii")))
_MU = np.frombuffer(_RAW[:_N*2], np.float16).astype(np.float32)
_SD = np.frombuffer(_RAW[_N*2:_N*4], np.float16).astype(np.float32)
_SC = float(np.frombuffer(_RAW[_N*4:_N*4+2], np.float16)[0])
_W = np.frombuffer(_RAW[_N*4+2:], np.int8).astype(np.float32) * _SC

def _feats(X):
    lon, lat, age, rooms, beds, pop, hh, inc, oc = [X[:, i] for i in range(9)]
    dists = np.sqrt(((lon[:,None]-_ANCH[None,:,0])*0.8)**2 + (lat[:,None]-_ANCH[None,:,1])**2)
    oc_oh = np.stack([(oc == k).astype(np.float32) for k in range(5)], axis=1)
    return np.column_stack([lon, lat, age, np.log1p(rooms), np.log1p(pop), np.log1p(hh), inc, np.log1p(inc), inc*inc,
        np.log1p(rooms/np.maximum(hh,1.0)), beds/np.maximum(rooms,1.0), np.log1p(pop/np.maximum(hh,1.0)),
        np.min(dists, axis=1), dists, np.exp(-dists/0.5), oc_oh]).astype(np.float32)

def predict_batch(X):
    return np.clip(((_feats(X) - _MU) / _SD) @ _W + _BIAS, 0.15, 5.05)
