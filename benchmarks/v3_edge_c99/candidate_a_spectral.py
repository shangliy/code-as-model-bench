"""Track A (ml_synth_compact): Pure-NumPy Raw 9x128 IMU DSP + Closed-Form Ridge (int8)."""
import base64
import zlib
import numpy as np

STRATEGY_NAME = "track_a_numpy_spectral_ridge"
_D = 237
_BLOB = (
    "c-jq<d2mw&0><B&>%H7f(o#xWdY57kUYggmv`r7Nv<t$Df+7R!$gU%bx~@9z?jT5I0EHD@1zlwrm2p`Gma3dW-pfm25u~;P%28T+"
    "q)FPQxnA<_?Z4lA^Ud%3X1=cXZoY%;RUc@1cSZLL?hA$MDr%~KSDW83M04~s?W8o+kCf3@;Vbmz`PNbSzJ7X?{*?}U?|Ao6Z=U+#"
    "hvzPIQ`;}@EnnG_`|TSi|8{!#^!e`(lifXqC!Q(!v|^Ln?fkI%@#+oa?z)cJ9SvB`nng!yef7H*xA`{uR`@njk5K?Uev1F$`UM|_"
    "cpaq?zpHm;?*Zl@Q|w=LZWpzlcKMh1-g#&hy^DUHzUckTyNcRJU!_md-_R4@|Im;4UhzHcJ4WrK+UOm=uYHGn2YolFk9}WM?XLQJ"
    ")n6;OR@tg7)lwB-b*Z|)%3Hn1ecH{q=ht6z1NH0O``jP8v)v!Lv)rW&$<#7MzJ2roUl~)!xR@-apUz^!l!gXr+H3Wa)Fh>&A^HNf"
    "+S^BMasOQShl+%MyZ=dlyL)HR^A(*{Ty^L>;kdtY^T{tx^c?#<&wb*`L(L}({r_MxnI`WC-W>WZKj`1dTwxxgV*V>Wf?3O~rYfjq"
    "blkU;d4YL}DWwK|1xyL^D)S;`r&iJnm?~x~<6$mR3z<)t9)@DFednp$zQfEp<}!1NIYMt|vU*qdF7I9BXPD3Y1-%=3*Ytknf0eQH"
    "Zho}#(VRzH+u^Qjo!dQ6c#eDI_Ed9v<*@4vxw`IQatpbc>~VcaF0AV%zan3BMO|0OXX~2DUF6&3w)(Fd9&R{I?kCHZYul`?Yunhx"
    "?=P-y{?3zbe9-i#6=NOq+BSO*wV!Q&yzyAWm(6<{n_8Y}`Lvm;zt()m^%J?J&P8^UZ<1T;-)|^s_;xmN;i?7Bvf6KJuM%o!t8>6L"
    "O1?~boIes}%RYCVC)d{%lWWNp<Yw1<<U@4><ojff>*}ojL|qg49Jz`7#PtzbS$CEElKj2vFP$%U)pWhv#dWrKz14ZS>#45u%dpPz"
    "WnV9Swqs9+V_8YZ#f~LQ-5rm0Y+PFMa9~L*d6w+1TT3>Qe<oYV)8vji|7`PR<U;ZjvbAmvSw%igR*)Z)Ep?xh8^}ts+w+vC$J6D0"
    "!#(Ui?%C{NJmJNw8~3?h^E7+REk&MxH&=MNT1GrMt;d`_&NI%r#1F(7Vy|<z^EIcX7I)S-<(f@IfOwtgCjLlF*Q_J%5?6>_1YJ{3"
    "oFra%E+t5!lPD&>AzpUAO&lT?5PN1F2b}9>_5H+7;wG`*DG;9#JBWkMO|{|LCZ|Yz@7(Wvs&=&Ypz|l<EvNHbdE=U{jK-;`y78ay"
    "ENaBsnj1%*?Tw0f)xBKHxXD*eyL&T|?)&S<+%v=mHwP-1f@E0KQ|8hDn!b+%ecZiUMJE#m-F;jK6y(`(uMjj%IM}HaXiPLkrw92q"
    "4U9rJE)Cc+Er0<u_1{{cDVXnKe=Cq<8od?s)})L@e7GQ?gy$L*jV$AQSPAwoyv_=Wl+yB`2A)cpWW9(OSpWwUV<v;6d<@WI_L~WI"
    "ns<oy8$r(AKfupYjm3h3K{ph`U^T*HNVZ8mG;z~D{Oe3I-tZNKCTvjTt{O0n7|QabKt8cGM;<v9EpNzgvWwU2^WE{EO_q82@<1kD"
    "w7^^(0=UEs6qROXHZCu*AvvhcUI7q=u~j<JWY+WiclX5DVXG0YjLqW&6u^%DVt3}>E_e{o{cKpo4o~t4KzO7oIJ%%*D3D~GP7_T>"
    "53}G9$f}HpA^w{Ol~f8~$>oYHqf3miqz2-8Kve5As8&MZL`oUe8`KlfZ5|v7f%i(&kqRYj<299HxHA`)W}+AhnP(<y^rEClkVc$h"
    "lf2$BXs<TOS%)fhi<<Dj<)ph>94?&~3+4Rs-)*ToS&L0a&c%;b8q3cFk67pH2dDbx%#p`~{^b8+Iuu7_ECr~KpFgXxqq%n`5Gjz3"
    "0(|t2J;+KmXw0}(L_?D^0S!D8hYTx};P6OarA?~MD-+ZT3JUV|nMAHPbc-##H3g+H9@{#aVY)Xba~J_^>42i7k!S)0qoxSVfiR%a"
    "aDbdv^Qp7|ai9v;gOZ|(n18}->KP-B;Q_5OJ&`$~lOI?kvs4<`z{%Pu$jJhLPJt;N(W#AAOa!%}r8G0pHv+YmP7cJDUeYCUWVKP?"
    "3sn{|AC&ShC3Cb=F=8Imarm%#B6AuOGOHn3O7eV8g)KWvNX*gyW>X;RTzeJ}b3~_XC7h6@O-soKNXUleSR9HR;UbCrh-kFK2p>)3"
    "W1|^GH=Z$SBGO3K1M{GE{x%k2B^H+MWroyov(3cw8R~wAqSiR(WC(~>rKqH&gdzaq5TSrhMnHrESd7>GOBI`)Nk44_RD8%`Lor1^"
    "SDB^K#Z$Eg>FBjY1WczOBgCpD1yNAc5E<vi*mVKETx`Cnb7ZAY$fmhR@ARRjY<;!_4#gX+xyWR2oabUm#g@RLKvYU70tDk~6?QE+"
    "bUTqT9<H83G_f)EE?|o2;PJZ};l8MpDMcw;jLqOf3WP;$)<I0gjd5n{6cD%LfnoehPBd`Ak(_iMCu}tVy0T<aogH*c;3G2pD;i7^"
    "lPX>qPll3`AOe7b11TOxgQ~PS4dW~?pjJ^m`I4zvM8lz60g>UkiIkiM*f5S=n*huhFvvdHY%~I>CLR-1f&&5s2}nC^4oxBh;#Q6&"
    "z{%+-goP8K)%oRv@rj9$0Wk>2g9DIOYZXO1D#o#C9I*f(2SXqTfd^3)`amm6Su-3LL2wyT@Kjc|A{kL6EQx9vQ+VWT8k3ZqIcXk3"
    "ls-**9-yGIr36SWVu4XEjzuOVGtR(c;go2SCEZj~z?DdH_G$)>V<Rer7e#;t1Qw7{NRjz*5jF@()_{R&dt5Pskw5}9K|IPPQ7$U6"
    "JeUgWW~n3;-&S5EPYYTefy^AL7H|~;h|@6zlGMCL7Sfyw)yD5@wfXUgInOj7PFr|b)>>6CpTw<z#Vo)k7Q;CnhB4*;21R~u"
)


def _unpack():
    buf = zlib.decompress(base64.b85decode(_BLOB))
    p = 0
    mu = np.frombuffer(buf, "<f2", _D, p).astype(np.float32); p += _D * 2
    inv_s = np.frombuffer(buf, "<f2", _D, p).astype(np.float32); p += _D * 2
    b = np.frombuffer(buf, "<f4", 6, p).copy(); p += 24
    sc = np.frombuffer(buf, "<f4", 6, p).copy(); p += 24
    wq = np.frombuffer(buf, np.int8, 6 * _D, p).reshape(6, _D).astype(np.float32)
    return mu, inv_s, b, wq * sc[:, None]


_MU, _INVS, _B, _W = _unpack()


def _extract_dsp(X):
    X32 = np.asarray(X, dtype=np.float32)
    b_acc, b_gyr, t_acc = X32[:, 0:3, :], X32[:, 3:6, :], X32[:, 6:9, :]
    grav = t_acc - b_acc
    ch = np.concatenate([
        X32,
        np.sqrt(np.sum(b_acc * b_acc, axis=1, keepdims=True) + 1e-12),
        np.sqrt(np.sum(b_gyr * b_gyr, axis=1, keepdims=True) + 1e-12),
        np.sqrt(np.sum(t_acc * t_acc, axis=1, keepdims=True) + 1e-12),
    ], axis=1)
    mu = ch.mean(axis=2)
    c = ch - mu[:, :, None]
    var = np.mean(c * c, axis=2)
    sd = np.sqrt(var + 1e-12)
    rms = np.sqrt(np.mean(ch * ch, axis=2) + 1e-12)
    mn = ch.min(axis=2)
    mx = ch.max(axis=2)
    sma = np.mean(np.abs(ch), axis=2)
    energy = np.mean(ch * ch, axis=2)
    mad = np.mean(np.abs(c), axis=2)
    iqr = np.percentile(ch, 75, axis=2) - np.percentile(ch, 25, axis=2)
    zcr = np.mean((c[:, :, :-1] * c[:, :, 1:]) < -1e-12, axis=2)
    ar1 = np.mean(c[:, :, :-1] * c[:, :, 1:], axis=2) / (var + 1e-6)
    diff = ch[:, :, 1:] - ch[:, :, :-1]
    j_rms = np.sqrt(np.mean(diff * diff, axis=2) + 1e-12)
    j_max = np.max(np.abs(diff), axis=2)
    feats = [
        mu, np.log(sd + 1e-4), np.log(rms + 1e-4), mn, mx,
        np.log(sma + 1e-4), np.log(energy + 1e-4), np.log(iqr + 1e-4),
        np.log(mad + 1e-4), zcr, ar1, np.log(j_rms + 1e-4), np.log(j_max + 1e-4),
    ]
    g_mu = grav.mean(axis=2)
    g_sd = np.sqrt(np.mean((grav - g_mu[:, :, None]) ** 2, axis=2) + 1e-12)
    g_norm = np.sqrt(np.sum(g_mu * g_mu, axis=1, keepdims=True) + 1e-12)
    feats.extend([
        g_mu, np.log(g_sd + 1e-4), g_mu / g_norm,
        np.arctan2(g_mu[:, 1:2], g_mu[:, 0:1]),
        np.arctan2(g_mu[:, 2:3], g_mu[:, 0:1]),
        np.arctan2(g_mu[:, 2:3], g_mu[:, 1:2]),
    ])
    for grp in (b_acc, b_gyr, t_acc):
        for i, j in ((0, 1), (1, 2), (0, 2)):
            a = grp[:, i] - grp[:, i].mean(axis=1, keepdims=True)
            b = grp[:, j] - grp[:, j].mean(axis=1, keepdims=True)
            r = np.sum(a * b, axis=1, keepdims=True) / (
                np.sqrt(np.sum(a * a, axis=1, keepdims=True) * np.sum(b * b, axis=1, keepdims=True)) + 1e-6
            )
            feats.append(r)
    spec = (np.abs(np.fft.rfft(c, axis=2)) ** 2) / 128.0
    for lo, hi in ((1, 3), (3, 7), (7, 15), (15, 32), (32, 65)):
        feats.append(np.log(np.sum(spec[:, :, lo:hi], axis=2) + 1e-4))
    return np.concatenate(feats, axis=1).astype(np.float32)


def predict_batch(X_raw):
    F = _extract_dsp(X_raw)
    Z = (F - _MU) * _INVS
    return np.argmax(Z @ _W.T + _B, axis=1).astype(np.int64)
