"""UCI Adult Final Hybrid: Pure-NumPy Empirical-Bayes TE + Log-Skew + Domain Ratios + Multi-Scale Zero-Byte RFF-1400."""
import base64, json, zlib
import numpy as np

STRATEGY_NAME = "Adult Final-Hybrid: Empirical-Bayes TE + Log-Skew + Zero-Byte RFF-1400 (int8)"
_N = 22
_D1, _D2, _D = 700, 700, 1400
_PRIOR = 0.24048
_BIAS = -0.0022
_MAPS = json.loads(zlib.decompress(base64.b85decode("c-l=>O>f*d4E-;2SnL9$g(ZK^UKVLKlS$DgL6fvtEcT$0HMS7jGGy6lQ1ri-6y;1#GomQ+@$r%V@5koBORrgDm(5?vpQ6mF?dIN@1&qPK%W}K<WR>jRe0Ev7-TaMzc~XG;gYHgD_aifdLTjFj;+=J{e!UTu;M>h!*V>)qrBx2@-;8hV?Aa(^L*xvT-0DR;_F~<$u7kBovY*=@n-5a8y0dOVW5x@Bcz9rqljN0GVE8O2ugL=dAxztArfk>gCX~i^9IRaU7EcMj;XEGl9bA>ZWmPm3RleO^Op{eis=5!wWPG>U7EATzIYvp=M;L`qo@J{+Ai4I$Ce>Qop{-0ZsQw?TymgWDl9yo0A$zgHL2$eEz%htEhe(PvMOKKdUOH!pt|ZGVBqA7?G7FnVJ5M1=mK7P~HH&pBlAGii_Mx^f@p)CI=jZg4$>XF4AFnfP^C%HGy(o(O{NiH&E?=7Q&^juA)XK=tzY-Fx=+eoPXAYtn7pN3PNUmBlXl7Ad)2KpXE~@G*K*S(BJ&}Algu1AEraJ8mh&DK-sJch3S~kt&Xq_h+W0b4!S^;H)Y`~w~vkKL+m##NM!%k)b1Wky;Q|QY<4mAXyFohhV!jb|t{OBZrg!rttOME1t3ERz`Z=p4lc8gJ(S|h@sS+A8hiw<{zClLpbwSn)|o}?+3=6WD@k3FM;`7W?}8)l51WN$i}pCkoh4)b&bxWsY^fuDx=@<8tHUIqpncVyvdx`K7OlZcGaCIY2#BI%TQNcyccaY^K;oDZE;&(t5_;-ZHbH$!dYz^<le(_5ktTX8X=^<FA=Gj)JZQ^)g)$K>S7gQ`D6a|1Df$i434ne#;8{nG#_Y8KWQagyN>UTX(!eWgyr`Nm6PCKZ7hX}lq@0*;rqoBN}Yq1X~}+(0i$w>gyl)o4G+p7NG3_Mi24qioz27#`^&riDnsa6fD3E&CF^IL9%+oR9J>iogzSzzS%;*KQ`cCWr`BC*#h9%d3uo$`@JNNKU$rfCz(pJwy3G4OLJH2!Ay+E2LC}wGM4I;|TLaJXN^AK1n;#Hbhz;rFmKF#=(M(+|uI34fIj=5{8QQbAW8u4B#Mejls--$H2bmaXxlN#kB{%dmvQBRe(~wQuA9iRhnZk=jSGlY>t9E*f>K~vBT*CMrv9A_Gpi?vBYBnkuN3MLu8J<cx<IPHv<D*JFO|VD6pL$<ru5X@$+^IkezI1sw}}6ceC$aasHnkeg|%Q`2Bjrv{!#bcxixF&rTA31$Oj7S^t(f!xkOpp^=VcDDac^@7!1r{SrIRaS2_@{%E5X#122Hhd?a5)i@3KmpTT6_VfQ=<gzVd".encode("ascii"))).decode("utf-8"))
_RAW = zlib.decompress(base64.b85decode("c-kG5+iu*(0YGPl!x`SW+^cBq%1&&_RuTh_-4t*TICfDWO^O0Zke7ZypYj!X%3I#^89^>UKcH^`a&b{3mZeB5%i85Gm&@U8$l(kt1m_11&cpfTWA&l+;qk-o-|;^A^zQHt{O7+ty7AYq-c25VdH<US-#+;6if{kmhX=oYWIlZD$>rmJJ-YkR=YRU?KK)Dl@Y?&|Kl%IP=<VaTqI=W(|GD?}{eK=lzx(x_osokt8Uj5|sh-9*R0+i<g@zht`n^#lyxa;Ffv;_}vMW;kABjRGj(tEev%Q3!2;Z9%D#3r<o{<iDeYO*l7kcWbyh0A7u2hD&)JkapB!gMjkEe3OEzkrbT}cUUVAwS(D+YR71go)LW&X`7?Nn8n<?Cp=bmRV546n1zvPl66t0J$WsbT_;hIj&*=}W6+>NA(ihNiGj9KQ(Lvt&B7ZFExVIfn1l*f6E4H64&P5I8o5oI<Sm$HO2RQnelxdjv8SXey}o>OpE1%vBD%6GU;5zJhs!rk!agQlgq*x75SiILYT*6}wUskagFg>4<@2BpS>BFUnXoQLy#Ene8xX8Hss@jk@jq6v<y9>;?)As!#`5W?hBR$|TdO`Mr)CF^`ZYrHR)DCOL(`9|g!-XI5?KoYWjU<7;dy8krTnZQlT`mk5|C4a`)Rhb7(v2zq^@HKgjzj8GR%HM`i8nYr+{CpjDqP$^u}-`4Wvs+eVVZeY2>kZQ~EY8}-}Kko)mNMl2h;kK6aQ_z_`W7}#&f&;?=ji)2VMKfh3Z&T{Uy$%cHY0ab<Sl21gH@0PB2ojB=I<jG1vzUVVfR__X$Btuaji#h<G;)KT$G$-bi%i)I7L*}JpFsOmkyiKJQ%@AaY;h2y=#pAqdGmv{JqomRkXbLs6>&9Dsow^$<wL(#n68r-hnH3{)`6vE+nuLU^np0oS!?XF+uvPnM!U>}Q>iD%tIkb}_2AjULkTZLXWz2(DO)`idD)s4Y0LR}yu9Aj6nM&}{iF`XQlE`$u$h%DKvq!ksWU&<3a9ka@>TXEM!~@#^Kcg&2@TonZGY9qYx9jZEBTlVJ&Tjv;8nb^dp&@PA~pJw3XNms?Gd|I2F(fIbLT9rF36F--xOh-5oX^GaxPrd(O?cdy&r|kct3=@cAk?L@pK=(312zehM}F?sN9tOZTE~i5}DTAp4MGmz2@aR{awzB+{`TGzt{Kc9Q5STA#jf7(5PN_nZAgw;UQqoza!n^FB?q5j0FA={LeZsH%_Gzvr#+UNKK5}Vc6W^i^V_^Epl)D)-yt83Ad~i%eJST7|D&YQ6T|EtBZE#xJ3G>)wu6jEQX*p(s*FY)uGW&m$B!HaUQR_+NevI&(fAP!Tics6Jj(_5{66)&@&5`uc|?H5iU5+Ha=~N3O2cR5KPo$%f6UZg_zK&LAzW|8<TFcQz6OLD8OQ=xG`sZmlwe$@AeDSCn(a(7Tr2*QcJtw{Vps-jYB6NJw1OkapBLbi0Ui-bMeyD&OovUmVRBRgSBO2D=*G{*mPrbhf|UE<eQqkC`(7@qD4pDkE;w<y>8J(_*s1UykX?HyxF{v2+()0#@Cv^C-u_g_9+gYzr=P+eQSlT)vX>I*8c$smC)M".encode("ascii")))
_MU = np.frombuffer(_RAW[:_N*2], np.float16).astype(np.float32)
_SD = np.frombuffer(_RAW[_N*2:_N*4], np.float16).astype(np.float32)
_SC = float(np.frombuffer(_RAW[_N*4:_N*4+2], np.float16)[0])
_W = np.frombuffer(_RAW[_N*4+2:], np.int8).astype(np.float32) * _SC
_RNG = np.random.default_rng(2029)
_R = np.concatenate([_RNG.standard_normal((_N, _D1)) * 0.14, _RNG.standard_normal((_N, _D2)) * 0.30], axis=1).astype(np.float32)
_B = _RNG.uniform(0, 2 * np.pi, size=(_D,)).astype(np.float32)

def _feats(Xnum, Xcat):
    n = len(Xnum)
    age, fnl, edu = Xnum[:,0], np.log1p(np.maximum(Xnum[:,1], 0.0)), Xnum[:,2]
    cg, cl, hrs = np.log1p(np.maximum(Xnum[:,3], 0.0)), np.log1p(np.maximum(Xnum[:,4], 0.0)), Xnum[:,5]
    hcg, hcl = (Xnum[:,3] > 0).astype(np.float32), (Xnum[:,4] > 0).astype(np.float32)
    cnet = np.sign(Xnum[:,3] - Xnum[:,4]) * np.log1p(np.abs(Xnum[:,3] - Xnum[:,4]))
    cats = np.empty((n, len(_MAPS)), dtype=np.float32)
    for ci, mp in enumerate(_MAPS):
        cats[:, ci] = [mp.get(row[ci], _PRIOR) for row in Xcat]
    return np.column_stack([age, fnl, edu, cg, cl, hrs, hcg, hcl, cnet, age*hrs/1000.0, edu*hrs/100.0, edu*cg/10.0, cats[:,2]*edu, cats[:,2]*age/50.0, cats]).astype(np.float32)

def predict_proba(Xnum, Xcat):
    Z = (_feats(Xnum, Xcat) - _MU) / _SD
    s = np.cos(Z @ _R + _B) @ _W + _BIAS
    return 1.0 / (1.0 + np.exp(-np.clip(2.5 * s, -20.0, 20.0)))
