"""California Housing Final Hybrid: Geo-Anchor Coastal Distances + Multi-Scale Zero-Byte RFF-1800 (Closed-Form Ridge)."""
import base64, zlib
import numpy as np

STRATEGY_NAME = "CalHousing Final-Hybrid: Geo-Anchors + Ratios + Multi-Scale Zero-Byte RFF-1800 (int8)"
_N = 30
_D1, _D2, _D = 900, 900, 1800
_BIAS = 0.08156
_ANCH = np.array([[-122.42,37.77],[-121.89,37.34],[-118.24,34.05],[-117.16,32.72],[-121.49,38.58],[-119.70,34.42]], np.float32)
_RAW = zlib.decompress(base64.b85decode("c-jq=S#R5h0f2c^q$r7^DC(9aE3#wDS7f_(+NQCcHEDwtX@Fu_ABtg5d)tO#2llv!J+H6Zo(Ak~*Z~wxmaN-4r@4IAXJkvUPV1y3ilQXmT>irM;ro95>gOL{z4xa(*d6`-C%4%5{_@@XH}}#%x{+IHZmew_tOah}y%k$eEKJR(mS$(OGb_{V3bPzv7@yxG;kDaqAKgXYu3bO6{>PhNE&ukT&lW#P{UQC6)nBgt_vSCw7S?~d_V~u;;{Vc~<typ+YwL6Um7lGAwoEMlIC0+#*&p<62g!qu?its7C}I#-`dU3Ul5AXLq{rFgslycF%vCNNLsOrg60XLi0aNZvg5v6;ELT&27alCx7e+?oFvhQeQ!1ZYDANg+B$ka~)H4}RfbtME<<Lf}<<z<vs_~5OhB({Hpxk3^cWZb6m_OOJ7gmF2?@%uK-9J2ar!v*jDq+bGHl&nlT?A`o5bcz5;Sr=(f;ds`c~st~tPU`g@{UNC(Qe~P<VZC^q0&Pdugo$``p(>2UfSEKbgYExIrnQSDjr>xZH&P3)gJJVMF+G*D~M%*^I#VCQ4;C)O*F$}P%kXDRJ=fh8t~QWS^fPM2GntTJ?yG$ax*2HwkD_G{<w3h+p6Xn0dGdrPC~0WI;;c>GU5ihzS@xw?2q;bGgs<;)<SiZB2O{I=kD~H=}D9(tZ6DXWoG3;+M73lZ8D~E@3QCz)!hP(NMHER&NK<s`#M>M>Ldt&@wmW(uNJ|Z2+mE&MYKlKNB`-0WSDPBUb|+sj)SL1Lz~fDiuJA25!_o1ijul*`decY2+DVHM?-k+-G}2P(tPOx>}RP0eoN;1EUbZ|ZARl21dg{Vg|QgO>yTi$yF6gp-x!<-W~>bHY!XXf!ABOg3DB32W(K!J)5OM+;o=)E*)jUWp9xH^si7p&a5p+&)HSCIBNpG6Am$3?%!ErpK;&vd*h^70AHW|=T}?z)Grwc2Qxs1m+istvlskU97Y2c_Cc~<{qS<sc9Es|R6{%5pd;kI{WNSv+(Pu6X2}%b8=c*sQK{NJq(}j{wpFZ83BCYCbhu}p#TJ8a$tJV$;6Nb7|du)c`O%Ze+R|a&&PmLLzqcG93!R$#uJ-ei%F~TgHOU{5lV*|Qw2}VH5l+Z_R1qNlSvlS7K$C-=D<?epLmT%GaWQb0YRJfm)YO9@`>r$ZI2dZT?oxB(;i5$qPMP6kh|5EY{)`caf=1HoEU^q`%?nK~Wh8kUlMp5QX5Vc(O;aN$F6*9AI!j6%bAexLMZA{{__XC~NBbVZC_Z3nchmbzX_AHe5^`(Bu0jd~oK*Sf`eC0eW*U8@Si8#n-mvE~@%>7%i{SDdDgspLD8)*#7P7SB@Z_VfXmjPYLym!W`Rq@f|4id$!kfxF6GT0kLnj;1?i;BMOJYL${4U`y-at(q;G3y&ti2~Glvj)uS#vU>F+oy;Na$GBuTzAkHzzy|z?#oy+Q=AD@XCcS1b)@gV=1{>`YaX9|=OP<@&bK_X_pHBqAjk}&($hms5mhHc0UXena-|kVqavw>O<G~gq2E8uRUp?oGxWeGxe!=q7g}v(2wxZ>OtfB>-+8zlvYga2GMAKGIncAeIi?dXHh4B)@h`=R7a&D)a2V$gbN=+!>-gtbY*78sxG`l5O`l`dj0YS?LdACvwLQ_EM~%VtBVf-n@S^wng$vKzK4iV~yVPSB0TD>2`V^E$+0NGVhu4q;VdT3#P<jyEbnjvldY8UW2dLrf5|Z37=R%K}{Q&pMLw06{F!#hg4VhmSly+<OB}QTnB;4sS<kQ#wj-DNwEqH?X;Ge(wTG^XJd+Y<k!vN>1!iBh4sy^;W<lEqmtP$A+(*?2=C%f=(2$yz@=WLu@Hfo-bB!kl>>vj~Y*0*au0^1B-7_c|jq_LA#{3$xy58mMyA;>bFMO9bg86qu{uGmQQ57piALc%(@hB)3*yk$^R2Kgv6`6+hjOQR|ZIC6iN58EdR%L!3w+n5QEvw^dm@&tmUqG4cXC;|>n8{g8r`{*J&sF=p3%TNwWjkcFYMo>v)x7!y3xs%QCU7?D8|Egp>`*b2=^wqF;tWUKAT+YrF#yPOr8VPqKA2|S`y0fXMuN~%2^;dqtQGsOpgDkE&rRZ*i4=wa1=FJK8j1!t1S$oBxW~!rhk)3zhKmQ(riRue)1+J@1+uxsV?RZh!$y>m-!Cmm1UNyBYAwauZEshS6jpQP2G!CGJuvz@`wH+1z3f-TRhCcXfgUJRR(PEA2;OKd$=@pd1{{cj<pX2".encode("ascii")))
_MU = np.frombuffer(_RAW[:_N*2], np.float16).astype(np.float32)
_SD = np.frombuffer(_RAW[_N*2:_N*4], np.float16).astype(np.float32)
_SC = float(np.frombuffer(_RAW[_N*4:_N*4+2], np.float16)[0])
_W = np.frombuffer(_RAW[_N*4+2:], np.int8).astype(np.float32) * _SC
_RNG = np.random.default_rng(2030)
_R = np.concatenate([_RNG.standard_normal((_N, _D1)) * 0.14, _RNG.standard_normal((_N, _D2)) * 0.35], axis=1).astype(np.float32)
_B = _RNG.uniform(0, 2 * np.pi, size=(_D,)).astype(np.float32)

def _feats(X):
    lon, lat, age, rooms, beds, pop, hh, inc, oc = [X[:, i] for i in range(9)]
    dists = np.sqrt(((lon[:,None]-_ANCH[None,:,0])*0.8)**2 + (lat[:,None]-_ANCH[None,:,1])**2)
    oc_oh = np.stack([(oc == k).astype(np.float32) for k in range(5)], axis=1)
    return np.column_stack([lon, lat, age, np.log1p(rooms), np.log1p(pop), np.log1p(hh), inc, np.log1p(inc), inc*inc,
        np.log1p(rooms/np.maximum(hh,1.0)), beds/np.maximum(rooms,1.0), np.log1p(pop/np.maximum(hh,1.0)),
        np.min(dists, axis=1), dists, np.exp(-dists/0.5), oc_oh]).astype(np.float32)

def predict_batch(X):
    Z = (_feats(X) - _MU) / _SD
    return np.clip(np.cos(Z @ _R + _B) @ _W + _BIAS, 0.15, 5.05)
