"""Track B: High-Accuracy Pure-NumPy Deskewed Micro-HOG + Spectral + Zero-Byte-Seed RFF Classifier.

Zero PyTorch / sklearn / SGD. Entire feature extractor + closed-form Ridge weights packed inline via
5-bit column quantization + zlib/base85 (7560B weight payload).
"""

import base64
import zlib
import numpy as np

STRATEGY_NAME = "Track-B: Deskewed Micro-HOG + Spectral + Zero-Byte-Seed RFF (Closed-Form Ridge)"

_N_FEAT = 245
_D_RFF = 800
_GAMMA = 0.055
_SEED = 2026
_BLOB = "c-keI3yfuVUB~~=^SCq9?Y7Id-OeuioaeoFW_PFC0#ztMfocF-0mDmqDX|eFD6beI(va{-2nt3a5+ewK218P4izpVbDK9B6HGo2D8mlQS+3w7}=bZn`&u`jv+u1w!ob&(xe&65s@jw5iUVZR~C!V`*PJevqdi9y5AFp1w^Y!bWzjM>-&Vkjder5XZ3wK}l%NI5#cU<}9!#~^l_;qi*{+0{hn11`3=U(|o)4$qL*I#$x&gr+VX&3KXvpZ`yoH_sHGq+#y5%sQvcb<84^M8(B-n?HOwg0>P(~WzVUvlO8<OAnUuJ1nSiyPlN_k;Cbed*Zmj6ZVqefrjuSFPN5#cK|~Wc$NgA3bsO&;uJEK6}&Z=glK4&)ojtHUHM0JoAdv|GMziW4BK49l!j@Gmrht^h=u$9lQOSr)=LnJ$+<)@WhFGkAFtpd*V}@KiK@?p|JAK>1Q?`ebO%;``Glc6FZmxX!%p?uROlG@WzeTpFK1E?%_{v+<NxylLxN8@#q)F?>zpr#hvB<-g@oo+m@EsK701Jr~h~8zLTGuzJBX{S06q2$m;V>7WHdK*0*ome%X=lEnhzQ=ka4lU$p%G$z7Z7*i}m>SAPA(y1%3TjZ@Fs+CB2J1AhI@(}&MIeE7D_g~^|vyxko>@%&@2z3ffnpPs*Y<Jmj+Y}xJW$FJCV+w`IFE$7~`{haY{ZH~`<XCt0_=j875&E!Qp|1`aS>z?U{&c65T&n6FVetiAHxyk0K$yaXp^o1Xsed+e+r}vESJO7jIw{G9Q{mJRu$7j#pz5VU24^Ce^xpw@8$qOduCy$L6#;@A=kIBuGZu2)cUb_CuwYQ94KE8SLOY3i5v#a+XJn-bFuOFJ+vhmgB;|CsF{^s~;=kGfIcjxXLzx&wdP8~e^nw@hyuiLqQ`_bd?IQ4tyUcK{%ott;gpL^fw_Z<Jg+4t>yc<1oWKc4-i(+fxMn0)#CUFUvs?pfm-kKcC1;*;O7`Ml|EXC_BJd-=78e)058o420&`LS0{zP|m5&G#R_WBj|@PZ?iz#ebgu;y4~Zb>+F$jm@_l)h7;b)zgKwmE$iMe{Jj7=JO8y{ze(U?L@hHwDH!pKRj~f%Jp0Cn*8ypXPkNQ)-b+x<)IU&rlZNRQx7iBSATTo<mDe-IW&2Ir(d`6^U2xq%875B{?zzQtDiXf$jK`=FJF1xp+`3Va(iKV-|;^k-?jac@na`maq8IQ(<>i1eBjgzCqG=jeffsXh3yvro6oKO>hy-`>5~sGZ*G2n<;4g8;N<f3=E=XGymb0olfR!_ccwYLJNeG|=*kt#lZ~a7_NvvZZ(qG~@}!fGF5k8J?8!4W{^Z1a$2U%&zV@@jcI9iQ|7`gS<G<MY#HQPRXmao5>Enl|X6vbwOVgF<H^(=Pm#2?zHrwx++_QCh?6>coylnc^$<Edbr~fed^!Vz{4^0n^|90}K@zVI`(;rX1KmMD|+s1coynX!D@q?T9uirktdHkHscWpedeti8yn-6aM^~Rm+v$b2+);I27|H_(QJG}aom45AkwO?4<ULCC*JoDXa-g9+-&4p`Uc*Goe)sgw~g(DxkR+}Lyl}wZCl#EHyD3xO@#cHix(Mj17l*@gp`rx8=-ehHSsQJjMK^0w`DLNbLgD&&jIBiDl<7!AH<>aj?HmXqfskBC=r20ypX0!|0sZ_YT;j_BLY=W=69fC>0m(I0Ko@+DX7n(=dEK8AREB<x4n3Swas^n-F2JMHWwe=<@z8kGJS(~7Ex+(0)WVVo%GpX<ue(<cs*yuaw8xy*c1{Z?0%E!b7UbA`DTps79@j%oz+qp@N%B3>BrZk2}&n!FD!Dv1%Nqe3<vbuz1qSB?JBqf{P&FgMpm-3G?TAMVd2suYK)3EMtHUw3Vg4ElYz}`I74ACUb{&K1{OU<@K)vzoTXjjq3Rl}_K(pzg{V{One<TBEMi@2&)?9unu^UajX$hczWnk}_M$9+|$GF@>cXBM9v8%n*&lq$AX1*LVUb)mErR~foy(|k}>o%oH9k$bv24JKDQIyLH(jg&b@-D{Us_K{mjYjw<{Bn=*vp<dvm(8yjd<ZP483A`AU`D2Tl<zy;)%GOnGQb+qz;e)1R8)}n=T!+E9#X*}gRB>=aa9P*R4P`JEVB}bm@z$19T&D(b>lAGQAb}r4ooZ#34u$HBQmph``HCIKK}9{NJWI6CRzBN0D65C;RafVZzcCwZg+kfvbF7T)E_!f1bH?{WWS4Zw@|PqvlW*6?INztN`<k_J0idF2RK@t32Ufc6rBQNSU_qKn+pJ?#iqchRlq-U9J=Bd#{19z+^9U?#1p*WRh}HvfDwyV4pk|q!RAsj?i-w=6g5X#k7^rJXg3(4rAXIlgFVfh@7p0l1PpZ?4X3o8Mpmx-bFIg@rDK)N!1YFfC-%)gS0Qf4VEzx*ZT1Eh9uplP|CQlg`voqFobqI>J(2-WDQlblwD^}Ims2iUK8)vN>93KUcp{mGKDxIh#L+Q9a`@uUE94tV=WA-)_x8S|bF?70SB4Ll7O)Bei&!n5uu^HRd#VZRW89@LZn=a>pNq1m(UTT^BA#>NPE%WSj9~S1Usnfelo-%7bZ-<4fl^RM}k~NjCqTaUj4V6hkeSuL^F3fcFPJ<^0pVT=z2AK`Rb#y(cW(MFLQ_D^G6V<?CjcEegVc*a}a!tzc+8_*D^hN&IHp{)a1tgnya|H%1505z-DyMqJ#W;|ZsaMpcE)>vMXqllg%#U86IDLpEIO^_za|e&i>snI=?GvQQrOaSfDHf|#0JB+Fj3w-<ONJRTlTZ@O*J{-yH}}3=vff2U9|xJx-pg><R6=ERYjqd2Hv<R-x=yu@#wAu9g(+nG4DCoTU(%>RsjRFsL31ta<>sztDH;5@o=$KL^e*z#yTFR8+#9Hg$HGYMf#_1&lfft!vdrjGphT)l0GIA0h=D;3vPV}%Q&)Bd2N~9xtq@}FI)uYlOdIrLG{el6wK8%y#<o}1cxU^_cO&B@LYEeq7*#xsE5yhgD89lZW*6s1l~_S;eqeL319y)@p3x)OHN)v6idblmwVK{SWkaYMzNbuQmJmm<kA%R!!PF+kQB%PMvs^?~=h@m8wjY&_dt~SQp0;LD_rpGqG8DFCKguwS?u;;9<|CUbG{y?%5TAL~Q_!kuU_`@bAvh}}MVSC*$|FRnQy!XkPUhGOXaEO~Mn`7!LiQRcC-Yt$fCqu{c&d+rv$+x(c1EA(p}2I)%|U|gA#bYXk}w6ukQRUeZfG2H)x(8hgoHqqG?!`YGIz5s#4rj&@<Fw6WJ+Ko#etN;w8^H<8QKXx<{4FH<=g~_MJ>ZoS(Je7F+ckd5ISMbnRq^6aS3H&Xhrb6R$le6hNmq?ya0a>OlX4RginO8Z4A!ks&%IC*qEu1OH>t?K{o(3Yf(~l$~mAbuH``{qf^u(vTknNQ)q0)0CEjO1K;;zce1C%5JIbH9e+flt?blhsC5pjMfPZ*MlW2)c;IQ8ChdCc2A2Q;uLXs4%@m^nB4lbtqIFcG(qej&$Iqc;0cA6FWaH=%_CyIq)o@HGk&-ryvR8|Irn+o<3!|G<DQ6ks0ml%F?>ro(bdA@rzVCs}&?rk+E>buq$H+8gFK&;;p%4{P$4ohBs*~!154a8smPe2(VDN}t5k`eR#nmA#1zz8OpcWIV0z!;s6EhlEK^mcBtp)K0iSJ<@Y#7|(9Thj7&@3&FLN~b*SH>1{hO|U)O08t;3tg~+SM4fshiO108)&P>f|xYYdu)Q<!nZ>sp3b}8RT(dl7e&MAQSc&xpjUicgbOWLfwM}0z?g0wE-gS~l(Ok)FYd|HU;2T~%@xM0M#^y;>>NVD8qE8!*C2o}dt!6c0lY$Es!sjj*?&845QstRzPDm;Ldh;L@UVL<#+f$Y!wN*rJntn_2e9BSgHT<@DLE`(%=wbtx2qPqqba&z_X7+rTXD9j8_+gj5(JVANhSYNLJ>0WjG?qBhuCY2tXNF7u^nI6HQ*nCOoazQTx$%i5^kZ@PRxgel6!z;afX4vdvW4{TlpT>IM+Qcrm4g$+Oh||QFv}ESVO?}$<m{N*b!H;kUa0y#l;rVk9(@`=h3vZkq}ZSQyGe@hXzd$JThKD9=2l>Y7r=9_RS21kQivh?f@-vj{~&E&?o$=O#qRlbdd((O-q)!!_DAldNI{~u2n{?usdm=(YZ|qk25ofaj0UQ;0`bF=`gXeH@;yonS<o9(s&GUSNsP)z!w!*3|i1QuYp;$D070Snax&gEB^pqrDth?G$cY9;>S?yi@4}TdkICLkcfZhL2l2@vk;FGk?Q0w+|n~&JpsrByd<`VMPY7P6U(DD5IRr7SR`vO%jJns#X>?PG<hN$-5qK*r@vK8@lY*Tt)!~Vi{8~{2@wD$GP`(b)&`T{Hb_Be$1tlPd+*zz=9Hf?kq$YU(Ab`V!i#u@)#D0%1$KuJvF<|AL;z9d5wRhIk3lzZpi#{*xS5(U0|XRE4~ndYPR13GD~UAO&z0Cx0U&wAnjZe_L8Kq>&}>pTNo2erWsDS^GM&&{3uc(T3M&W2(^y25S~sKJP)rclOQc+&^pan=f%fE9TZREvhsS{HfDdtL?m|^7aS~44CsrTM@Av9Du-wGBGujeCu!$zmTc!gnTm*g|g`sqXT#5(~35nos5=&;dXb(1vl6T?377>Di(j|;Gb0h)`WNWyECu%HpOA{G4>42vbJw;~nPzP$U>)Cg-LE*z;P3Wb^L}z4BH;yQV*`=KLk-kXn@jjv|bP7KNF%C5mhfvXvTqjlr9Pua;uIi!1GOMYqcsD|4gz?H=#r>tfkk*Xsqeh^`Ih;y8lq>_zx`ierI8wx3462||bj@6{Vogm`?dOP#Oc!!4U=2yUfp`e+ITHVE@LNf;lza{Y0(=~W%&-@69Qx9Wi^Z?7h}H@r<BzSBlp>?t*uw*;f%rh70@{tgsJt8zWEpOtZKS3(j?YCoWuWT$3I9*Ba}{vG0njfemYRWqYSf_1T<jBNQW|i}@dP-{iRTSfgF6@+9H@>|x5Lc$ZeK!C88qKR@Yq4BK}TsKrHyqK^Tk8t90D)ng<U=OQvl6No8fl!AI&9pWwN9p%MADdnbaht-ZV4B2hZ*y{MwI53K8oDxq&^eBwN<dC)SV%WyKhnvg^`}9hgeaY|>>#*D-f#&!~F9(!tq{$-DgE>8D9;o|m>udM1>`<|RXk97rl<V=!?h0*o*vn1X=If*S`x5*|@}qej*-U}6JYz_3FXM#8l4jF!>^Dl6%)t*8Pp6mKNlo`vwe_sPa2>Zkfjs0~2{qc~#SfcD2rb-)ztJ&BnIX$b*y@!#4-uOtOgJwh9}5vxm7s*tw*BLT`T<_Wef!faSMy40qjMbs!84iyL}ATgI<$8IyR5W~aWQLwIsA{McRlwjcbO>D^4fMI9=twaNe)eZX@LMT=&ALf|Q=Vc^4`baXIgG126Q|Jacha6`j&fE4P%(!QQ#xPI<=m;tweA~fp62T!{uGR~P7rzo5YB~K0Ruq9!QZ!@~1kJs8TrIN^kWy+b=P$IEomC{Y0oH2hsTMg@dq@anFp@EZ-ZE+&nJ$J(jt+H+y{Z5g_!gs!X38?NL|pLf<^Je<dg8Pwkx;}x>VZVzn%*O))E3kcg2ddhivd`4@~pJv=e-<J+6b>ioU@jcC)mIYka!}AR3aF2%;@2fWRgWoM>FFFU(r={kt`Fdrcz;+L!~pRV4zyy2<F3a?{hBNAxBl3L6_4x?n+<|kw7JalJrs%cTxl_1;gKq->Jx@3$O@bp_>&Zrxsgy3D@1%H7JkuLV_eksc3!<wT_Ksk2!)j@*~AQvm|PySR4!Jz=(t%hYWy71(wg?Zij(mRMq|zL8bthrlP9M^Z<_zav48(iT*v!j!VMrQq@d1Gw!rhk-?If0i)`G*z!9ow%*B!MM+-mI}ya7*7DapsJc=^MM}p1GcVALCX6s13=>w}+P%`X$OE*PL*Gax$rum-yxGga46TJX<=}$l7ARHl31B2ib*N2U>I#cq%c19tR954oa2`=ka8PXp(^|m{pevo<t1;66RL(Q-fCIPT8islQ{Dov?gdy=~h+khW%W`ZP5Hm!TGI`H8(oC|e*qh2?Js}M$uf=RblvR>6Q`LP&1K@gi7lfAv(~k`3MV%L8Ab|?nlz=%P(Fx~$iE&C@NVV!)Er)pEmcF857_`_mOd3896Usy)6oF<44`LvKoHoXk8#$(dk|Cu<DJE+#;3~@CCRjyDdhYPLF{Y)98Y6=v7J-VR1s&=X6!foZfGzPoV1!W=XofIW$>=~430&xgIl+ZGffwb-*kmF5I?Q2<E?y>QH|Rouk<EVeml%dw1MnFAeRoA9H2fF9vcD)!pq4^4dx>w5(#kG|Hw-`kR@6q$VS4e{p`pB{)Y<ohR7RA^%bgsisg7E(8aNrLAl8tu`x)fEgw(j2X5{^}CugOUEVnYjNNZnQ39Veq{fWJB{QzqDA08}-8W}mPCY#OoTi|1thX8XyrAE#{3yLFZQz}o-%7{RVev}UEwxMmTxy0OXZ_$fvD;XEsGRp&#E$$jqp^;8j3V+1|c~>;3!T@8x<y1nvo|rBlZ6by#-4d#j9AYz=vP-<bCl>J2o*dxoydMXcYtR0iB2p=Awg>6>Ck6M*nTHvQW%BhP=l_;r^^)%UBpyq5(2=J(qYgzQE)3T8wYXPWWrg-4DJ4Q(Jc|cgnt<!Kx*9>nn89WcqXyA1SRQvE=8Io2V^Q)rzCm6%crn(oVZptZ%Yw`$*Dda$$Al`w1#)=l`^pc|)V+`vj4S@6jL0JNkv$~w!8m@wzMRv{krHwlD$h5fBa*Yto)Q27{2K{J*P0c!S<E}*(+wl5F-Bov4YmPXv9i13{`TP=#mdc0tg8JZm)w(h7+Fa`^123LLt^W&C#A>pJDC*L;^Zxs#oi&{T7`-nN?%=+!#!*$;aU!RW_Gddle_^+W=3s_tt&a4uBw5~50cPyC&8A`!?-kTqJ=Z}JB<6o_aH97VE-KqbBBwAwy-+h^>U(W8aSVASV6fYbgF`(vLQes4i?X(Iii7>P44G~{YK1lObc>Cl6%a}pk`TDx`O49aZv;eirIh9P&Ia_KnyEo98G|P9FPNBbQ5hiiK>C&G{D4$%46NNNbO)6LXpK1cGmi~PPLp>F?HhCKnNN~v=&MQGrcKQv!A|7)ej4DHja6z{0w_Ah^dCsaRFM6$NP#Q)TvFOvaW~o>dwgNrR|t*!UWBsT~XF7o@OqI+sdg9M!HaD6iQ4I1t0*oSbOKix3cA`*nw?`cvGtoN)sHGr=qEv%FB_Gl+novJeh(`vUun-$-&DY?-FxQ%vTLb6S<?{;sX=jhxEgsX6gkKNZhQ^OPo)VXpg@Z!IqaSct$x<hDfC!0eO+vas_8jv~A?HCyFzouOdBUCP7st=NnjLbaDSs6Bdb8E0NZjIpKm7uHgvWs~n?QW*w~!5<=iG=hD(1RkC^}3-*1B%c$k`6YRhqD~V}yITL5<7qX-sc`u-92{ygFntbA0bQTAoi40C6wqzQjOD*p!Qs|Reh<Q<7LC}GH?y8L(+6%$qygLX3?^xT^4~)EP=w6+7E0{r!Q{{vt`x=okA}0IymxDdV1jdr1SIR)8>Hv|;YwDRCdFR^ps>uWH7AuecQ<99Ba52<^Jnoq#wv?J2B5wla*h8pG9HT5%UL?y#qmA+ksP&=jpI(wa*sw~2WEU>(ks9`u^_<k|neqPz>0K#$"


def _unpack():
    raw = zlib.decompress(base64.b85decode(_BLOB.encode("ascii")))
    o1 = _N_FEAT * 2
    o2 = o1 + _N_FEAT * 2
    o3 = o2 + 10 * 2
    mu = np.frombuffer(raw[:o1], dtype=np.float16).astype(np.float32)
    sd = np.frombuffer(raw[o1:o2], dtype=np.float16).astype(np.float32)
    sc = np.frombuffer(raw[o2:o3], dtype=np.float16).astype(np.float32)
    wq = np.frombuffer(raw[o3:], dtype=np.int8).reshape(_D_RFF, 10).astype(np.float32)
    W = wq * sc[None, :]
    rng = np.random.default_rng(_SEED)
    R = (rng.standard_normal((_N_FEAT, _D_RFF)) * _GAMMA).astype(np.float32)
    b = rng.uniform(0, 2 * np.pi, size=(_D_RFF,)).astype(np.float32)
    return mu, sd, R, b, W


_MU, _SD, _R, _B, _W = _unpack()


def _deskew(X: np.ndarray) -> np.ndarray:
    n, h, w = X.shape
    ys = np.arange(h, dtype=np.float32)[None, :, None]
    xs = np.arange(w, dtype=np.float32)[None, None, :]
    mass = X.sum(axis=(1, 2), keepdims=True) + 1e-6
    cy = (X * ys).sum(axis=(1, 2), keepdims=True) / mass
    cx = (X * xs).sum(axis=(1, 2), keepdims=True) / mass
    dy = ys - cy
    dx = xs - cx
    var_y = (X * dy * dy).sum(axis=(1, 2), keepdims=True) / mass + 1e-4
    cov_xy = (X * dx * dy).sum(axis=(1, 2), keepdims=True) / mass
    alpha = np.clip(cov_xy / var_y, -0.75, 0.75)

    sy = ys + (cy - 13.5)
    sx = xs + (cx - 13.5) + alpha * (ys - 13.5)
    y0 = np.floor(sy).astype(np.int32)
    x0 = np.floor(sx).astype(np.int32)
    wy = sy - y0
    wx = sx - x0
    bi = np.arange(n, dtype=np.int32)[:, None, None]

    def smp(yy, xx):
        v = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
        return np.where(v, X[bi, np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)], 0.0)

    return (
        (1.0 - wy) * (1.0 - wx) * smp(y0, x0)
        + (1.0 - wy) * wx * smp(y0, x0 + 1)
        + wy * (1.0 - wx) * smp(y0 + 1, x0)
        + wy * wx * smp(y0 + 1, x0 + 1)
    ).astype(np.float32)


def _extract(X: np.ndarray) -> np.ndarray:
    Xd = _deskew(X)
    n = len(Xd)
    pool7 = Xd.reshape(n, 7, 4, 7, 4).mean(axis=(2, 4)).reshape(n, 49)
    gx = np.zeros_like(Xd)
    gy = np.zeros_like(Xd)
    gx[:, :, 1:-1] = Xd[:, :, 2:] - Xd[:, :, :-2]
    gy[:, 1:-1, :] = Xd[:, 2:, :] - Xd[:, :-2, :]
    mag = np.sqrt(gx * gx + gy * gy + 1e-8)
    ang = (np.arctan2(gy, gx) + np.pi) * (8.0 / (2.0 * np.pi))
    b0 = np.floor(ang).astype(np.int32) % 8
    b1 = (b0 + 1) % 8
    frac = ang - np.floor(ang)
    orient = np.zeros((n, 8, 28, 28), dtype=np.float32)
    for k in range(8):
        orient[:, k] = mag * ((b0 == k) * (1.0 - frac) + (b1 == k) * frac)
    hog4 = orient.reshape(n, 8, 4, 7, 4, 7).sum(axis=(3, 5)).reshape(n, 128)
    hog4 /= np.linalg.norm(hog4, axis=1, keepdims=True) + 1e-5
    hog2 = orient.reshape(n, 8, 2, 14, 2, 14).sum(axis=(3, 5)).reshape(n, 32)
    hog2 /= np.linalg.norm(hog2, axis=1, keepdims=True) + 1e-5
    spec_mag = np.abs(np.fft.rfft2(Xd)[:, :6, :6]).reshape(n, 36).astype(np.float32)
    spec_mag /= np.linalg.norm(spec_mag, axis=1, keepdims=True) + 1e-5
    return np.concatenate([pool7, hog4, hog2, spec_mag], axis=1)


def predict_batch(X: np.ndarray) -> np.ndarray:
    Z = (_extract(X) - _MU) / _SD
    H = np.cos(Z @ _R + _B)
    return np.argmax(H @ _W, axis=1)
