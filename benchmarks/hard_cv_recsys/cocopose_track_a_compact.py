"""Standalone Pure-NumPy Code-as-Model Track A for COCO-Pose Mini (17 Keypoints)."""
import base64, zlib, numpy as np

_RAW = zlib.decompress(base64.b85decode("c-lQ!4~!gFeGUmI6e>{?5Je8)3-O<QGw0?^e0zpi&_s88XPXop-^{E{NN8@}o7qbpWbe$IxkH6CH*emo0R^0$*|pP<%Dp@Pt3YjC+n81b6w{zKMW{(?At#Dj6*X;8p-Q8Qmh}6**>u)BclT!Ad%r*5@B4kvc9XyV@@=g7mRmM%y1x0t58gAn*CV!h`r72rKhWQFb@DA^_iz5f<h4z&j_&nH{q(}*J2u|Axte_Y*xNR5nEdf=yKbxR^+^4+HyLmI(q@11l`(Jg>W*u->aqG>kJL|3OwMe)VT+jj&#^Z)e{09bZynrL-|Lb3>5nI~jkjz$KY8ESvs(^L9v(Y6y4NH1)1R{S##7d-Ti<OjTAB4?;~Vxf_QUp8_AdK&`^NFz){XX!*1uZ6XuQB4YW&3d)z;fBpN-qc*d_Z``+9r7ePY{v<4d+berWuNy)b@kTWbHz!gKq-*$3D@`-kkG*srk-_RH*l?G5&GR%U;C+vl)yHvZM|aoe|B+rDZ4z`E7`2m9mJ26mIJ*bSD&{>55hFWGNc&su@~%J@5N%l?z`OXHjEciAtFf5rYQ>+SYs`=8m>#x3?q_Gj#;jVsoB*dz91))DJ@YjWEGi(9A1&yPFSqQ$no+xDz;)<L_=&Np7S=Gi@sg~o2{J6pD~yRBEPuWkKXcBg&Dez@^0yT`8VLycS5wDs@S$*psZO^w2Oddn{-9%EPR#qIyauG#P1zR9{cy4NH1)8{AlvfQ?|zsA0A@0fUxb^GXEkJL{uPwZl!v;Sk_b#~0YG;!7X>(RX)sh?h%@YxQG{Dj?a=M%56O{04~Qa^ou;<3g9_6N7`VxP1hnV4pGjqdeG{ghAK$!xora9P8?f8v*ovC+LAsh^hYM-AH=Hh#<c5qp7MXsoigS-);AH_ozi%(ZmmLsr5jt*ea}*=pmH*1^W#vxnIitlwvctn00d$kH3ux7l^<d+cv;|2F#{>t^c$d#klzJ;}z{_pOu6XS-P2y2{R4*VsPxVe2OQAo~=Xv-Vl{vd;otpTN%-**C18v-h(j)^2vQm9l@sdhfKav0t#yTYK%ZY=ymMU1vYS*4ZArXZ?)5%-(9h#J<;f(t4e}&w2-I!iK-Io?w5@uCxBpo?=tT<z4nRb{Bij9<#p1&aw;E751yfC#+Z4YmL8XJi)%Rbsu|(U1q=0xPf_WnQd&`#6AoR-Q1XBi|}Q<@!iJVjhn64w_Z23<0CgsJ+=K>^QrAk{QP?JkGAuvm+#ooeEE+4)Q0ABlN*}9JM~iYW6hVE(^KVC)GVj&oI1QyHxKXp(A4TjzuR2>C>MeY9`iU>aV&*Sq>vIn107aj8YDrEOUopYI#5E!zU0zexlmHc`fX8vC1%S+OHFem{z?2D$5`CVz$*CWG)KtMh1Zfq<D)PxV=S3qD2_#5FCAb`An{lJ<_uU1YZ6$-X;aSOK?1|f6f#EgoYzas|DT4}C1zlPsJ|o2l)@Vdt}6r}ruWPWK^|zg2#Z7uO|J*oPjW3~MiycgMN9cP7K%Ocm39(2FR=}bCFccsn}{HYA}on*>I;^SY@oQuA`)?|wJ|i8m8?Y7LNqY7Le#O24%209B67FYYKc}bHQ1?I>D=*jkht*M8@4aa>DjZ(1B4I*0xlN8a!SVJVtu_@&o3sYy^^0!(*wyY79AwR_UWCcg5^Dl7X&7pWD6`!OwP=u@;Hy;I0#I3@o{r^-9-$L4vt810*r`|C@BV_4yec-1<UahuTu<Vk|$b|`xQA(pK5?%tesF=1cHn_Xh18eGba+6VlgaAFVKX6s6-MB@SE8Jxs4-AR4moVRA9v+;9-?qRGywaHFvR-w%3!YUK22FMGo$9#ep<wvc-8-DWwU-1NT&LdbT$;OoJBet}|KjGRj5F6@13dF1A+6bvc(5kp$7oy_}wTcxpffGsrS7d7WE$fi2+(po6>wn3A}jtI3O)AWad1H37XKYpmypSPJv-e4sV{X#h~C2`qtwHAG;Oq(YTIhc-Z?PaM&rSWPEIG7N@V2e}l+P9O)iVqOl|B4~=LHa5=7qDY6~*~N1Q&vc%6=yXwA6Qp4gq)D#>pJRkIArNZML@rk$p0<zfIkC65`^%pR=Y-HyyhW(PB<*#uk3$G2q!huR200AV6o<BM2W{<9eGnLs*#X5Bg-a!j8-OJ##8P^m7vPhGL6C&NQ%v!r%9dPlN$v-t{!ly<1m4sjYEtH$?$S^X{L!f8Buoi8BT9%>gttTtTg@j&vFC<@azhk4C}8QZzyh)1MS?p={__OuQb2T)Vt<_sa0N7^gI>Cv_IfflBt{G&lq<7LWtB2h5ReqLA9&s@B5C+5?WD_{PE4tf$uZ7B0KV^Y?i#z`7}$q0;wFY#lVBJQgRq?l+QD2fN^y?RaA7JrCd?YPt)ou<Cn8O$Q0oc<`gkPB&^qE=`PsbRU73%#GPL9h7r-QDkVJ1hcGP^vV?V;O*vm|zfhcnnFAeJlK@jRR4T;AnTCiXtiZI2bgF<Nj@FOM4c+CW`NQ$%wdP@a(OcCuUl|_-CWpP}|*mxI3Q3hL`e8!*<K)?=Rr;~<>XDEwvOo)6RaBu-_P`L8@VC9IHjxt4w0@7(vq{L&U4I%d{SQzFDpwO^B_Utcoqduoj0EB~s5jEm5YG7tjkUo7u*9xQx%lrkn6FKNW4ktLqGJ-L{sv$Bg6G)H32SzkNq^c6AtAVQnM9_3GWJ@XTBoegZiW%-;-Fd$TFLh+$yS^X@E3*N0-Y6P%DTIc?EEEbmccrIioEg`d5l$Xw+!&5#;kMjn>?uF+G`MhjerA4Vnor9+;Bk~yRay4SGFpvS`FTHE$Xsz@9qr=6dW9th8hCZ9wX&@8H9>%)iV^j;;5Yyi!3{KwA;3qOPox~zz5|j~CRgw~UMy9GPZ^hyq^NUho5mS*H!iBOW`3%@Kr7gZ043D)-N5iUm3*l%pC}K+<;T>K@fW3`8)e-nDwP%^)=mr`RLQ9T<ST0Oulo$4(8Q5P)V*Ri7kng0QbF}wNyl-xi!X@VaZp$UZC5&gKbH$#-vj`WjVot$GA`E;lbGH{Pw=TWjPu=SA>#A%-TAJ+-{+Ms5W%=Yfkkn)5P|NKR%=GMj?1U#?^Y<*Jm0iqv-3W_C2B4-b8)6~F?ssR`4`F`s0-2hN-lc4gQ>N(wJNX5RduWn%VEWg<FsNwj{5knfbnH_B~nqp-|uGK>~S{^gHn}fZwmYqkzt&0&84HJ%lN{KLm4z`BQAL<Rk!PBLIMxS(;8|5zoO_l(Id&BGzPPSa$HJWUH)cKiM+&AWCU62{;nR$LU6l={6Q;58tB1bHV=YU0G<_fT4GaM&^p33;sI&!s4GAzB$V_7e0mf$Lo&<=xMa4N8*~orE<$jVrZUrD;~WKue0d(xmUPQmzzdXwMm^(lBnLczEaYl{SirYZMSQ00C!qkk!a@4X;F9OO_nA}vz0x=2$lc88NB%q(;jNa_a@;0bXU<!dT$7brFV`<rBnQ_OkTGLGhnV^Pd_O~tIOx`?=QRd9pDt$`$Dn&S8R5)Cd`-<eMS?7@RVs%a2)xRK>!HvF6bN3aQ-m~!G%Cb_fXISap>}PgGBjJb<efR*3$?*Bnt|@*i#p{fLL+D}8sr10Khh(n7vjQ;gkhKT9HKn{tyeiHk%Y3M0;BGbw8J2zT!VN}q&$OO6I3gt7j&LVr4nhRHMSK4!)6*~S`3q6a`wQvy=U+H>Su?6aG_Z8K~(_^E>Qob41!yk!=rxeSJd56FX&!AHBueO2oPFTf9(J1j(x{Yx-R4`)Ru;+WeX*?|G_vS-uK*DF&m^atv=#mS~7QlS+%gBqDq=J*jHJ1etzZA$d@k2WRRSyPUWdyFZnbS3bq1Ef*jXpoJSuAb8|k;?{K!Oub=<O-BrGxQ=bBDq2I%Km_Wg+^0@R-Nb?b@+a*0BT-T2)<v5@p*-qO@`^27ed;f6HlZSM>dXs5D{KBwV0EXeDY&;PX<qPU2APsa>rF<M=3_0a79dPJ;(K}ugM$Qd_)828fXhVer=J+Bc4jQq~%`wXKTeNhEqge`yMDK-8@_OM?2Yw?%Wl4wvmnH@FZ+R{1w<*LTr8SGX+)0r@Qf*<5o(*QCcOlo>$2-H`(M1aQYJW9bee~qvuO0h?2fnm_f9p4wQgrHJ=gfiQi_nGeBMjTc+|iGn+x5ineerh&Z8?B!ar}Az!6Qc&7P{nb2L36t{*gylj&xTbI%P2|PKTEl|8nnFKJ(2l4re{Fw1oY8?Gw9?9;_Fgo}LFUKKR>*_uc!z=O2Ikh4p|0`w;JR+DAL2&|o$o0%@6wB2@?_$yK!07;@L=-EOHI;XoNcnup*A<d){p*{JCBpd6%!3{g;%Bn7lnTyLI4bJ3T1l&QEr@PNMtbNav_9U@$G<OG(Zmh$M3qU$w?9;x9(ysA5pPI_}exD+OC7#Q#;$x^X=ToWLH2k;_9Zy*m0U>(KWBr^;_Y7niWJ|huW3z>GHTa#JObzNwyFi4A(9H&C2qZxGp@I%@br28O8!%os$s!#5u`Vf^W32~8(BTWd#tuhhNDx@vViJqfkJCOQhdVp34X`+W|p+P8EU&E|oX?YP*%1MrJAF?qQ87gIvp2|U6S`UjJ<Q0jtT80M&$e~E_o30OZvPg9pBv4z5dT~O>$e|3pp+-xt(-5WyI)vcBoQUYGcL2yuD>?d)2qHh6gpw-GJw=6=tF@@&=6D$VAL)u7LI"))
_D = 252
_ST = np.frombuffer(_RAW[:1076], dtype=np.float16).astype(np.float32)
_MU, _SD, _B = _ST[:_D], _ST[_D:2*_D], _ST[2*_D:]
_U = np.frombuffer(_RAW[1076:], dtype=np.uint8)
_W = (np.stack([_U >> 4, _U & 15], axis=1).ravel()[:_D * 34].astype(np.float32) * 1.12617717e-03 + -7.82870594e-03).reshape(_D, 34)
_SWAP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15], dtype=np.int64)

def _feat(X):
    N = len(X)
    r, g, b = X[..., 0], X[..., 1], X[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    opp = np.stack([lum, (r - g) * 0.7071, (r + g - 2.0 * b) * 0.4082], axis=-1)
    p6 = opp.reshape(N, 6, 8, 6, 8, 3).mean((2, 4)).reshape(N, -1)
    gx, gy = np.zeros_like(lum), np.zeros_like(lum)
    gx[:, :, 1:-1] = lum[:, :, 2:] - lum[:, :, :-2]
    gy[:, 1:-1, :] = lum[:, 2:, :] - lum[:, :-2, :]
    mag = np.sqrt(gx * gx + gy * gy + 1e-6)
    bi = np.clip((np.mod(np.arctan2(gy, gx), np.pi) / (np.pi / 4.0)).astype(np.int32), 0, 3)
    hog = np.zeros((N, 6, 6, 4), dtype=np.float32)
    mb, bb = mag.reshape(N, 6, 8, 6, 8), bi.reshape(N, 6, 8, 6, 8)
    for k in range(4): hog[..., k] = np.where(bb == k, mb, 0.0).mean((2, 4))
    h = hog.reshape(N, -1); h /= (np.linalg.norm(h, axis=1, keepdims=True) + 1e-5)
    return np.concatenate([p6, h], axis=1).astype(np.float32)

def _one(X):
    return np.clip((((_feat(X) - _MU) / _SD) @ _W + _B).reshape(-1, 17, 2), 0.0, 1.0)

def predict_keypoints(X):
    Xf = X.astype(np.float32)
    p1 = _one(Xf)
    p2 = _one(Xf[:, :, ::-1, :])[:, _SWAP, :]
    p2[:, :, 0] = 1.0 - p2[:, :, 0]
    return 0.5 * (p1 + p2)
