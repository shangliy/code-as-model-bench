"""Final Hybrid CV Winner: Deskewed Micro-HOG + Curvature-Spectral + Multi-Scale Zero-Byte RFF (Closed-Form Ridge).

Synthesized via persona-org TOURNAMENT_JUDGE (SYNTHESIZE_HYBRID):
  - Fuses Track A's 57-dim curvature-spectral features `irfftn(X * d(d(X)))`
  - With Track B's 245-dim deskewed micro-HOG + spatial pooling + 2D FFT descriptors
  - Expanded via 2,000-dim multi-scale zero-byte-seed Random Fourier Features + 4-bit nibble-packed
    closed-form Ridge weights (10214B payload). Zero neural nets, zero SGD, zero external files!
"""

import base64
import zlib
import numpy as np

STRATEGY_NAME = "Final-Hybrid: Deskewed Micro-HOG + Curvature-Spectral + Multi-Scale RFF (4-bit Nibble)"

_N_FEAT = 302
_D1 = 1000
_D2 = 1000
_D_TOT = 2000
_SEED = 2027
_BLOB = "c-k#`YmgjQm8J(nfU&)Ps3qA(5|XS}s~>t;Qn!qE1{il&b(`g3cV%X^7-q3M@4Z=KX9HY$@68rLEU5C{n=P{}R##?LizNuGuIjdf4Q5QMWte4oj4@`IF~f6Vc4h*W7<Pu&4~X4mnF#hf*><$luFA@L&pqe+zVn?d{oM_Z-SPc>GsCYqaP`)S8$NaG-yS}F>cxq-oqE&ZQ@0)7`OtWFX7lv)nWJORZ2RJlpB=k;`tgZ}&wOqCukW7O7LWH%-7s<b%(LTPzx$?Jo<DNqsUwpI@B8Ax&Yf3oFn2tA@aH4{xcm0keB_4RH~z0(|8VpRyXLnIkA3vy{^4J5|J>1Up8WRkZ*KVf9zJ^IuIGR6k^MUlJ#gp3j``y&$3DJq_s~m6S5Ca?@Wv~Cdg#r^m+$`0P5TeN>%d>#{N+85jDKPDkM4Q%p1&CX{K${@bnZTTd~^K3J>z%m+xLaNpSs}-`_@OkJ@Wmb-yXU+{;8us-~Ri1o*MtfzEijVVAuNayZ0Wx`SGKFa^m3l-|QG1edNRk#$LMXf!&`Qy}0)cx18GbqhsOW#ankB`Sb}k{!c^C@BhsBpB#JQuHAS1^zd8v|L%r&+%tUqf#dJI=bO83ANy~kzu4{V`pDR|kyq~7dF%c|bNhy0^~|e-dmlXZ>wDgL+pC7v_)iZ0WXJiDo5wEi@4RxyzPIfO|CJp5hx=xa)=phNcH{Ah(RZC%9RKm?!zVv@ygvGGM@CP6<LJMfyg0Ub-)qLaQ~!1Rg=5#pyC*K4_}SP`My?K@IXO0R@7R|npFZ>L6X%X^j9(vp{=UCIo*eHSAB=xs^u&qH<9~f@dE6g+-RN^;Zy&pF>=&aqk3M?zdt<X>|99k%kDeQT_Ypn%N29YNpC497Zan-yKk=hoKic(<*Sw?ij?P<O_w)P{#TWn6#w~w!%k`aOmv3EOyZ!4+|NP<i-}PtP_w4wPD|S8pvA?<Fw?q22&)#%L+1mNrTb{n{tJ{Zf{O8N*wr}iy<I46cuXxQ3ANk!a_m>y$d}-*0n_m6uH$U;YV)wSCZ4>`-^yW9;bX)Jwia+kYaK~-0|AXP7v4@X-dDq_CezEH>N8fPYwfk02K0BK2`OLj{oLD$@@{~CB!ttN){ouX-?&M>q-gj#D)O{zPIIy($qbHs?wQ_35sXsq4b>QaR&y0QXzH2A{{^WzB59~dE=Pj>)-^g3X&mSDS=hL^pZs_+9ylLc-dw;p--D58v?~i<B?=z#V<7Y>A-uXWcd~Wn#_TIbg<l&<udiU?`+i~pG<2N5UwD;|!Up=;G<gG*h{^;*U7x(?{uGbz-j<oODc4*?58GHY|Z#?K9`+uX49QyITd&gfpw&&g-?)pE6e{gXB?H@lhH1-m9KYjF<V<$!r?fcq+^-+1azx${Aw~gF>NDTdSq&$A}`15-|G<xm${OB+Cz3bjRV^1IY=#Ja&ZH#??xU*|=<mTgV2T(tA_$}j;;|KQtaM#Glw+{Jtym$Yu@!7HO?*G++uaEtgvC{`%bKuuw-x%F}=+0eZM{hlJ)6T<pbq;SE+rIzjyRMDY#@=}JKkU0S`oQ=f9QoOf8xMW;z>~Y48_kdPM_zgS$75d@`-9P+jKAX8{bRoxKQ#WAqi-7BHU9IF*BoCOyMFAz=&O!@VeFmb_m7=A))@cn*wdqTjdaI{Mn5_B=;*DZza0PDv2TrjV&wejwWA*x{qpD!M_w52jLweMN6gWehW8G4M}BzpKOcQ|_<tXH_{i|l7lyxd<W)y@96o#KH%DGN@~@8^Km6K5cO3lu-M`xYtL=Zj<KVV~+n(HceEZz?p>0=&t_}U>uFj6&u5{?v+y8F++lKs|C%3<N`?;O}X6LaT`?kxWcMSbtNNvA**SEKSY3GyMPHmsszOwV7?L*tYwf$p5M~2Sc<96P&b7JU*q3><mbN3r}{OR^r41IR!{Ps`poZNBju5a%C+OD<TfB5?Do^S8DWzV1P`N*CdUVr%cC|5xdsFpgyRJkIQUI_cCmDjyE$erlNzSGRibG07&amlm{=gwb<b!tWG7MW+b<<c%X9@MhjKI#fSl_}m#BwM?zJI=ObN1M9S#y0z^VFc5<p6FFSZF-h3c60TZQiXSINeLDtN-RXR+z6{xZ*E2zZfx*yndCxlBuqNb7Ajym`f}HuYN?(S@fG72jd%N^TvIX=^15$$`%GpY=~<DpeyKuh=0xjhY0q4-xFHdq;EtzL5ql==`q5Ilex!CTO_)t<f%R=x^5k@)@-z7bUaaMhsktC2rLe8X{h1d;;LW!C>;A;GUM^P5f+%9{ViCknwK=~suNN<W$oZz0W`5n-zV6#;Z99&4)#`Lll~T>};FHDlb>|lgTE#*pDQ7Gh<jsj$=gV9w|9lX8h0NdSxafOjBbJ$}nZ#tG(PJWwT}yeL{F)MlG^t7ALWj-BDi<SXOekaeT8C#8j|#?0&#oIOjpgBW(e|=MQP{(4CNeITYwe(M!FpT|>P|(86TZEl&+}3`7Q~sbD`B&o>H8g)*Vk=7Vp+($I_Hg`(6$K5In+Fu&+U6Yn1}hs%0gH~UEtw+wdK0xf!|x`%yr8`vSwkhbdc=Sh2>e%T;NTeOFmz)j_xc(F4rv8;+i_M*(e&N?rsQS80R)?WskRQUN=sz7XRo@DpR!Q8B^!uhPWWS^+LzC(Yd5d+^H+~pbd)tM6bnc_xzKypRt0Mo?1F=bZ&*OT=N}+o~ZjhYuwZa9+{jhgf*NCE9YCTmiisOW=-kGnlr7^B2+g2Zq91!vnmv9F1MKo+2UGgBPYFJU4F7{ip-1Is=azBb$Lsf4)0yIDBp~q_Bx5;GL5c^K;#jiZhhmpK63HHY4Mh{k(tB>XB~5K-Yyd7$;>Jr302bQw&qLrNaBafc3wG=GVKm)9?C(~mfZ&zuRLX~dmmMZtHkf7{i~&$i%Ju-DDYY7lv>x1DwDC;1TxwvnyF`F2g=DtD_Yx#_zauUZgsKDR;PSs<+61%+Hl<oF37eu!N6o6RfYPDYDCWIt6B!SUFf{47P~z08DCObZcdaURPE;;w0?c9=S?pzH)a#h=~xSCx%X&te$8<?F(|rEap!WM=SI5FCRSwAR!UuPA)ytnZH%|{xH3l`DwOd)y~y6`+t_=~Duw-Qq(U_l=w{AxrKYc1V^r?SX)R-Koinv)n|Y$ra&V?*3(>iHuB;dHk6Io@foS!@*`RDHuI5^q?{9FcZPXRs#d5NoXPcqPxao4slxB<0*T$LJqV1Ttxck~7=gAl4N=@n0m*SSWE>wU7uFFY(<ASUQ8})uOsq4p9SXcFCW`gOjH07WOjLErfGG!OTffe<D&$Nnqhw-c%LqFn9*!;i(GaCAkOK<Z+Ggye4LL_njxxuSL(6$Ku-gF|NdCQqRm|rn2?5(Cj|HbtaNj|B4_ClX`X5Er#=v-%WrJOs@^b}u7C;Ig(oCn=PG|fWUvfRjScQ|^YX6DXMYv(1AENw6Ja=u<~L=D@0UN&=Iz4jCHZpr2?J|NY0g9+Vd>av#QVq{}h)K{UF$&{Lx0dJX$jOS}%Ka*#Z?<lV}9i*)s*oddiOyZ{>=&7l>=5&^;>0)^Bp2R4{q!lU>)-UT1x(%M_)@36^DmYNS7ByUJO6o{tJ_rZ(&p8uqp$e(jr{-p__d-9Ljdak}OV3_49og)0FX3*XP%dRosv<RY?k;%NQzFZ?)Ug?K&$yzL4;O{-*}PLOlrpjHZj>+SX;~|@oI<}S-N0u}8!fbZvSWMoXp*z%vpNEn##fuJ)@5%g8@#rbTPEj?P#Krfx9&m!k&?};+-R>ha3V^5+kZfM#kEJ&V$z+#Ub+?~oaMUo7uuVB^S)xh`<!ddWE9LV3(-iNNqymF81ygEQrT|<+$>>jeZOS0HqiW%c+4tkO^OQI8JtUKr{%Qkpg&A4v-ERw7us^o%Z*B8k|&3yZ?qMn8M^uY?D7Lfx3UL?43sU|6nicz8`1^C7c;F@9!&eSL8~?pOs+2GP0w@<Yp*%qS4xUr^th2;UTB4;0qHCH1y7ku!PizZ_TuX@%?88GAh%tAI`Nk>;mJr8Dq+ef5ZTqtYAc$yu_{e5*EAekp4*6H1$>=OF1y&KsZAkw&PbJoE)wNM7=}$B?b<@kS(KIxV$-#8LucrMD@v5L$w&oUUb6#3ea&#l==$(VXuBm7GDm;pH!YVNx$j(kHP+SwLVfK7_v@jj`BTkTsX->YI7<B8-eaPj4LDSbw^3`OrMVQ>Bk!63a(IYHTA>@nvzvNuLVfkoXU)LK)O)cfA5?mSdyy$Wq#V<&3GXYhD3SES^Yf+>5%w&y8E+wH8#U+ni^4Ypp=wRps<)VC8XvWuuB&{>J+9qlSL2=F$(6!F`-H8#RC=y3-5DM)HkEH%+{VUSf2d=m@V>`<RWdVC$}U^=SA^%Yvo^`iW|&L+SY)Dh$@}+sak9qk3>v#)S!CEiom-ZR3u|>xI$^AS!SnpW={88w?+InQVdfO;bOtz%n@Oe@nb3Vvv?Z`E2ZGnbMWr`=wlZb2UL*7^U*d8}7~Yz`ekPEfFiFz)yfr^x^KFfbl`hN&n<o@?9Zy2G#NWKmo$XC9`Pwwi@(Z7Qeu}N~Br+r!n(=|YE7fHwzv>>BJjthdJhPU)&u<jjhF8DZGydd*SFZ9%sHTdRBM62{YDLkuLEG^xW*4KxS`|go$bJ+jr|nW(nY0a~sf1*Smn~;JXeadq5l!>jrM^x}U(5iS&C!LRf4#NdSeDbvZxC07Mz(F=z<SMwqCY*2Jo!1lB-Pwf{7}-=VwIKG*;L%jbME<(ZrTavuNS9v(@AXu<!v}fL%JAq0dPWcywWTFyH`G_I|_Cq3pE!oC(XbuJ1L3_`r-LWXJH4*LuI4wl9DfHjq55`5*=Ij7F1C-1n8kmEl5lvecl(VSqTA{g^}amnQ{`!P_S^rTzqHKnrUrXyrDZ<WPw;P=@nRDCPJ^Z2GoVMuM8eN8~sHMq1q--h1cvF-_Cx|=`e9JHr>rLa=_1uCAHx95~m;Je5JoCV`Y)rq%1<g<z_IQv^wW}$z;teoyoZByR$V7!vtMK%|VL#V2u|@#999cd+wo7FW7<bY}bm!hRt;Kaqc#?^*mz??>1Mpt))_F;mf#?)|$(rt5zmGz&Fqm$UEznh3a=j>C0?EWH3jq!vnA0(V4ADxnwxNn_wj2@8?lFTIKS}nQ{^0Wklc?yeM>gF@37J97Ep09Rd0sT1>c#n`RODyqNoO(sVYGLB4uVr{sD;ujWgNaT}%byr(wvy1E$1=d@xI;)3>Cz7G0kA<}v(u`c@V^do9jS+y2Q7-zj2veeJh=UG3%nO0XPQz<!j;_1_aDYkApey$HE;FXG9k@H*#zj4XrF&U4BKlkx^&LI|E8x~2oJJnm${zB3yr;{X?QMlOZJ_q*A8*g5OB1`3DnJv`IP#UkV!ueV`=<sx{3&-d;!CV1z)eoQ;VtMJ*K-|+4?f5P2RIg3Ot#qRuX<^R>NRq9KXd&60|B#+Q58;z-VK?IsPtQTcJJGtgk}bsRoisM}lJoin9$J099lLfjmU(Cv2a}ie!se_jJY90@K}KD`SMiq({9$Y7n`Ip3wr-Rz(gAOW(K+c|h?Ci6J|FP2ewVL_GpQFXv1PcpS?{5hG=mjn*u@ELE_FP_Z=+;}6?$?>&V*%QV_&b{j|!rzhbC$&>1T`Ur~9>H#_Mc4S#O3>E;iO=EeM}>-A9T+Yg&j}$-7o&n1Q;bY8KgN#c?}1@VOMc2@4^)7OV`G?V!<EvPiF6(0O$Kv{`p-#`)JzFB$FEnT&10XPmy6PM9!DW+m${L`p9YbQmtOk`-RsWLgwS!$uj#(EFPT2Cyi6{ZViFT^C^Ol<+(K-lZXUX^wHStNNR;31=eBeXHRXgL+uH5Io9w>|@3g=caXm0nbiz3=WBlBWaaZ9ZV!Vx(JKt!>3FqMKC?jugfgOtLUSpi-xoMh7}uefVsM67I2G_XL6Mkek{7_3q>*E$?nW`AB{ujlYP@vfsttEm~mjCFSgB@>4|^RK@4BQw8h*2z@zJU?}_JUp6>EUAr<9@d=d>lzOLGet*P$W!E7tciqJ7}KiK0S2EN~uw)w)G3p*;=U}?4(ZWPl&ZAonE_m(kBF_bMv9P%yAf*<xQs3arXUzSjmh$rPIBc1v(bZbU3TMozSYH7KO3V+fxH~i0rt@Qk5%xifwT%A!m#tH%Q6+e%`SI<7)T;r>$#Tj7|mqc@}fGJa$6VXAsnEWE%?bXs+F9?L(jHYI|fw{Y0XD*l5rUpe`6f73cJm#<4t_X4+cIC7BTG_63`_>8*6kdK+4wz(tZ<d5Qqn=Qyl}Y1U+>~W)+D2{DP*+?KDrYuYK4xvno?d9>5ii_=;?oJbkc4;jXT%^>I$E2PX@TKQZsKh-`QGfiWx=4l&&8?0eh|!ZBZYQMtNH6O_v4gB@jP5#2v^<d1io7<8@5@7jMdX#7hbF7;03vvsq3y*1F2Xcz2y}V^UWxQ@jC0&gU`g;aR_@b=Xy3zn9S~8^!f7ry=Nh~S>2l{S>IUDM4d7pvz#yRbLZk_&17qqokoR`PU*GNXJ90`(mT~=eSMLo-JqAIIAvYM8OD4p#o>GcC8c*s^5B|4r%<Y97tQw?3YidA`vXj5-8>3c)6QUKRdsbKEh`#YcVhn4+FGH`Zphx5dhR7E#Gsgk*+#1o_3Sjb;|69jR<caVn8#hcppv``ZHvS6OOxogUL;&o%{!z~su{Kt+g`x^;wjjn9`Bp5STN2d;^LZl=z)bI>$WY6#M(@F&V)Q`s@hT#r>dv;B?ufQXxLUUt2BnuRAy_U7B=6a7S{YQGb;_auMD5y7aFq1C5uecVIo<urEGewBJLRz)R!V#>rR)K-}AU1FAipqbab)ME_yHpx%x`8F~eoq<~H}eq`W2?nD+S+vlyN^G7b$BQiJGl2pA2RwG9K>STr0)wt;h#<Feuo+)iRc+^6YFD}VtIw3&p^>lCd4PLt*l!Eie>_`JeGjGj3t1frC4kaSf|EZ7@EgQkyYWvs6?VnH+l+~Ue&96|GrHB*IUmGh3#<}^ej#`Ykyg3q^_IZcPa5)6NdmqWwSn60eoLE{hrV1m7JrJckmF1dk&*@WU40MR07iwRvgj{nGS;Pd#+=r<-01&8Ih;mC}l>lSSSXOQ@KR=s1m5tiY^T){YS4ndbVm_#-$$&hroLZ?*RQ0h3&1J1!G<KC?cxCF6Qw7Aif9^A+!W(ag$T2*njhOGs>hGKDoETPxp*rkO>zzd|qS`AsibwSn#d-DWS7OjZr8N3j!=rl`sgcD<DIvutw7#&%;0Now_N%>C5DijGDqyl82s8a>8AC(6`hVsmC6~#x(QPta3)~nkXdY{tNQh+1Mp-NFEdentn(+5T23loFoC1oUX)qNIm!|f^p9X?74$6cr}V1OheA*h?Gs)HW}eWu2weKKp9=utuxR&A*O^5?j&VvTs!+(2YHrZs^QK(_S}8X*(`82}`<G_QGBx|vC7Lnpc(L7h)<(hR(%HRV87u!B#4r^Rw8romy6SvrWS&RcNgNkhXBwk=cy_;SjIN^zT}WHHJ*{lqA8AfX?a-~dmoVI52&UXi8%-4!u#NX))iMhFxcBc0O`vqC|%6w%Y-PC62{v>0D;5aIwO2@o6@;w-IAl*8@7T}IC~F#9JSKB0kFz=L|ErE?6#6p)m1=!f*cARIFS-@r-Ci5ep@m6C)2={BSY$VZ8KaGQC6WFeTtO%~fy*zMdnNSmOf(QSqlr=mRW=Y$bRyr{U~h%Gv<;A9E*V1%oHWh(}7<!SH;v#z8(P{2T^$_T^YkyT+tC8+?$Dtcg4qVWNECTwyOJB4A4P>PZfKcq8(R@Ge?)p3C;hZ_h_v<^nj60g|+lA{73m?W*RR{F9E1=z6y;8+xXwJpvG-+;e(#*D84G*hvH)C6&R2$O?1VgUb+jc{Tih!v7RE~?zZJ0ds@_g=k8S?mM)AR8u6kQBYb_)t7T2KF)dUsPF;?8z!6kSYZWkh%ibkyb@ByP{Ys?!rrhUTaW}N{$4Pg6>6eEc6?bmf{{FqhuIHLZwL{ByvlS+n~&J9+Fh7PBe5Re1sy>8BLE|Q92|7vTRG}4}2$*q$^oPh@#R78K9{IIY|)GL|g~%37|lLWPZvr@Ca!JA><b0A=w3i$f1z52<e)sVfZC##g%9vH6W*TL9BT|%?pXZ32`JKmmb?FSJ41P=C)!8j|mR8S`3NvBk;$1AR7{3(bTHKS*jw+V5>sn+yUu4Ju$;cNFXyP8>xEeP&rC#!l)%sx%8GWqGd5!A|urS*)8&fidvZx^r}wdst<CaAcBlB0B{+>=IIDYmX-L3s{ars0F)94hO!}rS_o?1z*V#*qf%mM1fuD{h{mU9p{9ZYtzxM_=sdCzaMB_J@MuwilG6-H#OTqfRi$c__^O{4#M+qp8dQmrO`Jixaq@;BG^!HUVpWiIMbKEJwra(MIg)%LF{Rq4%+tFl2H2u13C1QGS+x}m!BpgyQ=bH&fLw#q6{;&q9-Z<ym62MUNBUib&#O#hYhYDxwHfLh01=u@RR)n!V@6*1%Rr_>TWT?AHqZ)7UnrtFFSoMl)D)Xi7#q>$WML#4-~zlIsgdlWUFiyknv#d=CJ2}MFm(uQ>~FO{q9g;J7*8D$#E_+;_f%DBK@YI$sV;db<keK3gEY{AAvl*$za=G{Z*^11zcFOWB)ouBIZ&F#vf?=fEl@Vp2I<~fhj@%1IKdQ}tG3*YtB{OCQq?7Wk%FdESu6aBNjJF6n<}bO0HU*mi0>zeyg~h|5VVz4O?<qG^-yw4F>(^0%ERy(yqp}^%1fcRoK%7KPN-=jfktep5#23GN-CIWMj?|}klPSMD>8P}!jU*m7SNGrBS}LF$x;&2>7hEXj(4{n7jZ%DBs3YaLD_>CkrB0?=8N3bwDQQfkeCwAB)FQ8^^4GDfDZ<c8B2x`88fcZ?xI2k!QMoWlRA#9>5D!^#Fe;{C<BS`)gqmPid+%KsmlF9)it>#C}nEUlt}Rrucqopvg!Lqlb^8qWsQD0kzHX*o=RECryz~OjggCam6k2%MOeo`M{t1bT3S@XNz=+z?x^I3@Ik~?d1b%URy`~|5ribuSM9JW0FK3O$Q2Ned=QjzILEgZA>q-aiBK~KRsgK%S(3z?N@&RO5MQ<$OM;A7Qdg-}1qw|Bq(q4Uq$kDAR#$0ea7*O&6nQ*gp)y0<Wec`qDX|^UH!1b}cuT_Rxi-uU)sI|X6UG4-pmeSiqLsrCQ7;k@nONW@H=(UMrmfH^c^g+asO-_mQ`ryDS(D)=xgdHv92M`T33QrbBQc1o{Bab()GbC)#D`{&jpzf=VoeW0rE7M<2C^XJ!7y)V<)boNMWfS^o~DSHnm(nhAahN6g)Hizn!+IVP-^P16}Ku%r7ncs4{!tPkx9WhaaqC9R?fxJH=+PqRFPa8IxAsO40KGkT5bt2eU(GLRaT}cs1(e~>e(>Wnb=Cw?`Ua8;z&YQX@sphd{s!&Z4^opIe29-sKaQQTq?kbt+5gaM0Rb0p4o&(#zkdyKpE=u71=R3q4Y_LilR!EoU!mKcf)Np4B85PbT<4zuec5~O@^6Q$LCeJsxtDSgY9%EBl;&qlG8ZI3vv{6mQ+?TR^G3mx@qdCG*xnyr4=-wQ=*#v{4LX6*=r4VOHG4912;%BEILw!YapK!)}Zj3`WZSdR)nZQcuYVkqnQC8L2(^OC^BLfEH)#-B7e$M)J|vsCgVh|-c}|)sVooqsLHv4HZ;D9%2T}TRsejF&`?0^f*X~UlsUUK?X*zQYBrOY*72L6fBDo@&_3)Em4#+GO;$+KOkt}TeXHrwd}EMqWRnI#Q;ml-?D@{4aVLVkv0Fn2jZP>mz;5wNR!!b=7a$N*#DdzY+G=RLl4i0u0exXgnoN;HODuJ0CYOLqQ{juAq!Ca{43ab?D3;VRny|UbbroIZbMZN{Unq2}s~U5_gKS)7MhUm{#eYIv)-?K7o)wWgQfIOz%i8(c)@6tow#;4SlTdQdwScMX(%hYEN*sX$Wu#~z&y`=vNteM>zz{~Wpy#+i8$=d%&7_rfCY6{tUX2DyRVv|%kdbJWmCn#CO065{v6EyIY1n0z*7|NMY@$jvLc+;GDiB6YGsKpd5%?2XIqS-&VZ{XTW7N?!e_%qW=4uD+#2BXxJ$P*za)F34fLxMc)#O(-&jAO95tR}}=E<mP{L?hhgMbz8=#MO_GNJZ5r{D$VC`fV4E8|l|sxg@Hn9w7`oFoxuwlZr3QY4$l36)t_HWG|t)$@xk5CCDvKu^3}0Ne?EfG{aBi6K350aU8aDXWpDf)-h5fY|z^-<m|Fn%~HcRZplihAc{?a4}i;%K1=1L}mWy3Z1!{)NlYnaw{rti&Y|zdJG(wc-i(+UJx`%8Hi0P0toPz+ba%Nse+^!QenvhLpfeHWsd$`RP~e%@pBm`*p^t1F#kW$$*pS"


def _unpack():
    raw = zlib.decompress(base64.b85decode(_BLOB.encode("ascii")))
    o1 = _N_FEAT * 2
    o2 = o1 + _N_FEAT * 2
    o3 = o2 + 10 * 2
    mu = np.frombuffer(raw[:o1], dtype=np.float16).astype(np.float32)
    sd = np.frombuffer(raw[o1:o2], dtype=np.float16).astype(np.float32)
    sc = np.frombuffer(raw[o2:o3], dtype=np.float16).astype(np.float32)
    u = np.frombuffer(raw[o3:], dtype=np.uint8)
    wq = (np.stack([u >> 4, u & 15], axis=1).reshape(_D_TOT, 10).astype(np.float32) - 7.0)
    W = wq * sc[None, :]
    rng = np.random.default_rng(_SEED)
    R1 = (rng.standard_normal((_N_FEAT, _D1)) * 0.045).astype(np.float32)
    R2 = (rng.standard_normal((_N_FEAT, _D2)) * 0.075).astype(np.float32)
    R = np.concatenate([R1, R2], axis=1)
    b = rng.uniform(0, 2 * np.pi, size=(_D_TOT,)).astype(np.float32)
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


def _extract_hybrid(X: np.ndarray) -> np.ndarray:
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

    # Track A curvature-spectral features
    d = np.gradient
    curv = np.empty((n, 57), dtype=np.float32)
    for i in range(n):
        img = X[i]
        curv[i] = np.fft.irfftn(img * d(d(img))).T[:, :3].flat[:57]

    return np.concatenate([pool7, hog4, hog2, spec_mag, curv], axis=1)


def predict_batch(X: np.ndarray) -> np.ndarray:
    Z = (_extract_hybrid(X) - _MU) / _SD
    H = np.cos(Z @ _R + _B)
    return np.argmax(H @ _W, axis=1)
