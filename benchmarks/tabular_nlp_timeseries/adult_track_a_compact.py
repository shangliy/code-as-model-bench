"""UCI Adult Track A: Ultra-Compact Empirical-Bayes Target-Encoded Log-Skew Linear Classifier (Pure NumPy)."""
import base64, json, zlib
import numpy as np

STRATEGY_NAME = "Adult Track-A: Empirical-Bayes TE + Log-Skew Linear (int8 packed)"
_N = 22
_PRIOR = 0.24048
_BIAS = -0.51877
_MAPS = json.loads(zlib.decompress(base64.b85decode("c-l=>O>f*d4E-;2SnL9$g(ZK^UKVLKlS$DgL6fvtEcT$0HMS7jGGy6lQ1ri-6y;1#GomQ+@$r%V@5koBORrgDm(5?vpQ6mF?dIN@1&qPK%W}K<WR>jRe0Ev7-TaMzc~XG;gYHgD_aifdLTjFj;+=J{e!UTu;M>h!*V>)qrBx2@-;8hV?Aa(^L*xvT-0DR;_F~<$u7kBovY*=@n-5a8y0dOVW5x@Bcz9rqljN0GVE8O2ugL=dAxztArfk>gCX~i^9IRaU7EcMj;XEGl9bA>ZWmPm3RleO^Op{eis=5!wWPG>U7EATzIYvp=M;L`qo@J{+Ai4I$Ce>Qop{-0ZsQw?TymgWDl9yo0A$zgHL2$eEz%htEhe(PvMOKKdUOH!pt|ZGVBqA7?G7FnVJ5M1=mK7P~HH&pBlAGii_Mx^f@p)CI=jZg4$>XF4AFnfP^C%HGy(o(O{NiH&E?=7Q&^juA)XK=tzY-Fx=+eoPXAYtn7pN3PNUmBlXl7Ad)2KpXE~@G*K*S(BJ&}Algu1AEraJ8mh&DK-sJch3S~kt&Xq_h+W0b4!S^;H)Y`~w~vkKL+m##NM!%k)b1Wky;Q|QY<4mAXyFohhV!jb|t{OBZrg!rttOME1t3ERz`Z=p4lc8gJ(S|h@sS+A8hiw<{zClLpbwSn)|o}?+3=6WD@k3FM;`7W?}8)l51WN$i}pCkoh4)b&bxWsY^fuDx=@<8tHUIqpncVyvdx`K7OlZcGaCIY2#BI%TQNcyccaY^K;oDZE;&(t5_;-ZHbH$!dYz^<le(_5ktTX8X=^<FA=Gj)JZQ^)g)$K>S7gQ`D6a|1Df$i434ne#;8{nG#_Y8KWQagyN>UTX(!eWgyr`Nm6PCKZ7hX}lq@0*;rqoBN}Yq1X~}+(0i$w>gyl)o4G+p7NG3_Mi24qioz27#`^&riDnsa6fD3E&CF^IL9%+oR9J>iogzSzzS%;*KQ`cCWr`BC*#h9%d3uo$`@JNNKU$rfCz(pJwy3G4OLJH2!Ay+E2LC}wGM4I;|TLaJXN^AK1n;#Hbhz;rFmKF#=(M(+|uI34fIj=5{8QQbAW8u4B#Mejls--$H2bmaXxlN#kB{%dmvQBRe(~wQuA9iRhnZk=jSGlY>t9E*f>K~vBT*CMrv9A_Gpi?vBYBnkuN3MLu8J<cx<IPHv<D*JFO|VD6pL$<ru5X@$+^IkezI1sw}}6ceC$aasHnkeg|%Q`2Bjrv{!#bcxixF&rTA31$Oj7S^t(f!xkOpp^=VcDDac^@7!1r{SrIRaS2_@{%E5X#122Hhd?a5)i@3KmpTT6_VfQ=<gzVd".encode("ascii"))).decode("utf-8"))
_RAW = zlib.decompress(base64.b85decode("c-p%d@XwRW^RDGqQ@+3;T@fu7GY>ljmp-fa4(&!8jW-)_0m98-xXt*I7pJA7<8y~pJ6*4Alk-OGPH!!x?6*34JG?TytMkf0#^|Vlp;4sfE!~+K^73Dq-`AIX>{zQM#{0&Di;3qfzYr56697&RD8T".encode("ascii")))
_MU = np.frombuffer(_RAW[:_N*2], np.float16).astype(np.float32)
_SD = np.frombuffer(_RAW[_N*2:_N*4], np.float16).astype(np.float32)
_SC = float(np.frombuffer(_RAW[_N*4:_N*4+2], np.float16)[0])
_W = np.frombuffer(_RAW[_N*4+2:], np.int8).astype(np.float32) * _SC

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
    s = ((_feats(Xnum, Xcat) - _MU) / _SD) @ _W + _BIAS
    return 1.0 / (1.0 + np.exp(-np.clip(2.0 * s, -20.0, 20.0)))
