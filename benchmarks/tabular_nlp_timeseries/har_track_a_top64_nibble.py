"""UCI HAR Track A: Ultra-Compact Top-64 Discriminative Sensor Channels + 4-bit Nibble Ridge (Pure NumPy)."""
import base64, zlib
import numpy as np

STRATEGY_NAME = "UCI-HAR Track-A: Top-64 Sensor Channels 4-bit Nibble Ridge"
_RAW = zlib.decompress(base64.b85decode("c-lS8ze@sP90%af_q0+oYAb@MhCnJrp&{@ukRXDzQ?evX-_xO@^xpTbsnE`%p+P;Rt-)Fw5}O(-FrqPtrsxMze?SC5bW`xm&kC)Q2NRftAD`%y1}Oz67!<5gH`(Bo`p8Lc>c$Y=;Snv|<CogeL=O$qJD%a9SA0_(54eRLKlDY6W-%ho;R7#-&^*cLz#?@~2sX(fT~L(Tq&V577~LS_EBQ0N)_BYx^;XxF9aD*D`Cua_mQPJjId`5;%SJ_)ixHNp3z0BtLAg*()fpQrh^d*Ug^<Rh$$`9Zn_+d^tZ?y9Fn-W1D5{Y>E2;)R>CIY7yUNjZF~~O*mQ^^n6b(Ju)GXn*LzN3TYnB?Ds>m8l^ar<Uu0*-4m$j69yg%(o6im%(Eo_ekMwhrD0+HO6%r8}u*ZCiPHFnG".encode("ascii")))
_IDX = np.frombuffer(_RAW[:128], np.uint16).astype(np.int32)
_SC = np.frombuffer(_RAW[128:140], np.float16).astype(np.float32)
_U = np.frombuffer(_RAW[140:], np.uint8)
_W = (np.stack([_U>>4, _U&15], 1).reshape(64, 6).astype(np.float32) - 7.0) * _SC[None, :]

def predict_batch(X):
    return np.argmax(X[:, _IDX] @ _W, axis=1)
