"""Fashion-MNIST Track A: Ultra-Compact Spatial+Spectral 4-bit Nibble Classifier (919B weight payload)."""
import base64, zlib
import numpy as np

STRATEGY_NAME = "FMNIST Track-A: Ultra-Compact Pool7+FFT2D 4-bit Nibble"
_N = 85
_BLOB = "c-kdVTS!z<6#b|$p&&_vehO#qW8M$%xihyQi8LG0`tUJxqX&d~&uG!hnRCun1I?K^ccu@`az?|VNYo0-g381Xi7X_EB(ett1)2&K2z^vPb;dSqHthA-uy$VlP1{EBO@0ElIjgo;n&!Pf<!`>N{s5S=Er=6Rhi{!yrTBeL&!nvheDQZH<4UgoySLi~<$7gMxvO;het2`8x51o$jdIz)2zI-hg$nN?*dxCNr@W%IdZ!`JyZ<=a9PRdINp%%EMs1s{Ny~kAz5S6DSgM5@{;Q+b>aolTB7c}`v&)t<Vi$j$yJgO|0kJ}u;a-{r^GactYg+mR%;1pcx#h2INh**_<d>ic^tmfs*TD+d2R=w2!G@y0?khk9(^8PJ=cQurHBc!{Ns9Caq^0+s42XkgU;+$)-`+vTr=lZZ23!E6MFp-|=dvf?xyv?d57@fA3yu;?T8QzR`KQidt0ry|I=RoLBKxR#Q5fI>_ucf$>K2yy1@4V`%4D@3-~nI5<(SJ%dE6G^p{b86<?r#u9LGJd95Z2vS*1~iz;RVob<bjg^pBN^i3|!E2trISqlBX`V!>3%w|^*Erv@KWtuY#gdPX}KPf&<!QaFsGbSxe#?-}XPdv1hU8#UF4AiXgW);o_<6^957AxLxXkV~|$-Z*|%OV%ZIif~-_^+&I&I9+!#Mj*m1&}c!;lu!*tl9XbsHb$v`Xegi?!KQQrCQu`AZ^nodU2Q%W8#8=VO$JY#50?!0rmzkhQkZerDHLiQk<|dL+kuz#l!l{`^e|K-5L1FC=T6TLye)38ZG$PbAr3J@<X}R}=*b=pk#}oL*Dt9tN^}~ch$ONJL4%RlM7TFiQ{@S4AjALzQ)q;v7*ma~3>a?Un2spPI%2{UB*8$UWkaM)9gY(=SBo%ym@<Rx3z&kTB>Ep^4GCKtS%cNPko*Hu$U}1"

def _u():
    r = zlib.decompress(base64.b85decode(_BLOB.encode("ascii")))
    o1, o2, o3 = _N*2, _N*4, _N*4+20
    mu = np.frombuffer(r[:o1], np.float16).astype(np.float32)
    sd = np.frombuffer(r[o1:o2], np.float16).astype(np.float32)
    sc = np.frombuffer(r[o2:o3], np.float16).astype(np.float32)
    u = np.frombuffer(r[o3:], np.uint8)
    wq = (np.stack([u>>4, u&15], 1).reshape(-1)[:_N*10].reshape(_N, 10).astype(np.float32) - 7.0)
    return mu, sd, wq * sc[None, :]

_MU, _SD, _W = _u()

def predict_batch(X: np.ndarray) -> np.ndarray:
    n = len(X)
    p7 = X.reshape(n, 7, 4, 7, 4).mean(axis=(2, 4)).reshape(n, 49)
    sp = np.abs(np.fft.rfft2(X)[:, :6, :6]).reshape(n, 36).astype(np.float32)
    sp /= np.linalg.norm(sp, axis=1, keepdims=True) + 1e-5
    Z = (np.concatenate([p7, sp], axis=1) - _MU) / _SD
    return np.argmax(Z @ _W, axis=1)
