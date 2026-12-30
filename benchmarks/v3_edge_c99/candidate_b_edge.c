/* Track B (edge_c99_eng): Ultra-Lean Bare-Metal ANSI C99 Goertzel + Morphology IMU Classifier.
 * Raw (9, 128) float32 50Hz waveforms -> 6 classes. Zero malloc, stack-only, -Werror + UBSan clean.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define BD 215
static const float BG[6]={1.9975909f,1.9903694f,1.9615705f,1.9138807f,1.7638426f,1.2687865f};
static const float BB[6]={1.17028f,-2.93872f,-4.78947f,3.9529f,1.17225f,1.43277f};
static const float BS[6]={0.0213715f,0.0312065f,0.0278544f,0.042647f,0.0418126f,0.0222996f};
static const char BST[]=
"TJHgwlGzOjVEw1DDpDCLOijE68HcxfjF7MS+xRbGfMbWjPnCH7SWMWHDdMOKMLg6OMQIwojFeMVVxRbGJcaYxgSO7sJ6slcxT8Njw30wxDo2xAHCRsUJxZvFUcZ5xt3GB5g1wXy4YDhhwa7Bey8iOyXDwsAswjrCRMSVxBLF0cVCjQjB4biKOVbBh8F/MM06j8ITwEbDOsI2xGPEAMVAxU+Fy8G9tkk2AMJEwhUwADuYwzjBRsS0w6DE48SHxQ/GbjoPw6E4hDzmt4TDEjFeOinE7MFMxh/G+8THxRzGf8a+JCzDhbMLMvq9rMP+MI86OcQKwiHGpcVlxR/GLMac"
"xlwsJMMksFgzz76fw/owljo3xALC4MU3xa3FXcaAxuHGMjEgw2UnpjbDwZnDxzEbOhnEvsHHxYLFj8VUxiDGx8ZNNlzBnSzDOwTA1cHSMJc60sJVwPjCWsPow7rEGMXExSE8IcNmOok9Fyiaw8AxGToZxNDBusZMxuzEvcUixmvGbzr0xV06gzrRJILFTR0NKGIsW8XXKkgtSzD5MfuvxS9ssqSws66jIDqwyi5AsmxU4TcJRGxB2zfMN3VLrEdDOC04nDaNNXwzqTQ0NaQ1L1S5OBNDn0XOOLw4ckxpSbo4mzgWNy41oDTbNa41BjYdVFU5WUS6RW85WjkyTItJ"
"hTlDOYQ38jQbNX02TzbKNkNFSDj2PVc+Nzg/OI1MF0pZOFg4XTQCNMk07jTkNCI1A0xvOJM9rjyFOGs4+ksnST44MDjaNTk0wzSfNNg0nzTNS2w4MUClQIA4ZjhFTL9JczhjOLQ1UjS+NMA0NTVZNYJBsze1QY4+bzubN4NLRkdCOCw4rTaDNXAzpDQwNaI1WkGWOPg+P0KTPJc4yEw6Sbg4mjhmNyY1mDTXNak1AjavQS054j9lQic8LzldTFZJhDlCOb434zQSNXY2SzbFNv5FxjhoT51AtDjMOLxKYUfFOKM46zb2NQA1NjZONYI290CoOOVJwTuGOKU4C0sn"
"SGw4YDhENeQ0hzQrNRo1cTX4UXA3HkTNQC1SUzfmSudGSjgvOC82YDU8M4s0NzWHNYVBTDp+QY5BXUF6OlFBZ0GzQeE6p0G9Qes9VT53QUBBEUIlQalALEFMQuNBHUM=";
static const char BW[6][BD+1]={
"7UhBVVVLaUVLLSSeVeTPeecJigXgVTadYaSLaadLfhNVbSZZYdTYYfTRic4uWVWQXhWthhPdeeGdhcObNZNVUVzTdXHaHnFKaUjNYVRNaUTNLRReZeXUHeaKigShXUZdYbVSUbgNfhQVeRZaGPaBYPmGTNL_RLOaYdMObfVRgZ2YdXiasUnBsWJSYWabLLNRb5daZRYYY9ZWWWvhcCya_kf",
"WYIRYYXjTYTdhSWSTVYiVVPgSQOWdWXWPWYgVVPeQOUcSZVSTVUaXVeIYbjQbQabPURLUVRWTTWfLFUcVXjkZZBXRUdhjBYePZHPTYYjTYUchSWSJVPO_WQgSQVVcUXWPWTVWWMfQOUcSaVTaVWVXVYXUZTBXYXUVTbWVSXcRTZTbQURXZIWXYZeVXTVfYXfPaPQJWKKPdQRPSTRPbSQVRP",
"qZTyZZLUaXabYjdWZSNSSSaQUWYQTbVVbTQWUUZRZZYTaVVaVRVOUQNnKLeLPcSWUPWPQPeNUUgIZlcMiTKLUUZRXYVGTigZXZVnVYLTaXcaYjcWeSXfDSaPUWVQScVUXTTZXUYQZZWTYVVZhdYrWdLadcbUacdXZSdbUSZMUXkYLYObIZOsIZNWZXcXbgeSWjWXeVedXZXXbX5PTf8U0OT",
"STYSVXZXVTSTNNVQUYORbZWXVWVTSaZTSYaXUYYWZTVPTYUUJENWO9UH08YRNXKUQcdVbeWbbcYXUUYURZUWfXQTVfZZWMLdcSfYdVUZVTQQONWPdVXcSUWXVWPQWWSUWZZYWbXdZTRSXZQXVWVUWXUXSYUVXVbRbbbWYbSUQXWRWZSLNQYSOUZPUTQNPLRPcQcddPcdWUYWVTTYVYUadXU",
"WTWTQOVQSVVTYYRYVQgVNPSWTSWUUMOUUPSPUQPUOUWYURUTgmeTaqXn_sNXdSeVgNOVNKXOPOPSXVRVURWRISVbVLTQSdeKeUfZbRaPSVYYXYQZJUSHNURVTScZPRWTVPTSQOOQOUdWRQYQRSRTRQTXVQYUQSMXMOKTQOVaZSVVRQWchWXUiSYVSUVZWbWZeYeeJdJIVZTWPTZaUTRPOUV",
"UVWTVVWSUTXTTUVTUUXTUUURSTXWUWSSZVXUUVVWUUZUTUUSXUXUWUTOSSYUTWVTRTWTTTPXSRbSQUUSVTXTVTZRRRUWUTTT0T1B6TaOUUSSSUVTfTdgiTYTSTWTUUSSVTWUaTcQUUURSSTSTVTUUVTQTTWYVWUTUVUUVVUTTTWZYZWUEVWSDUXVVVTUTUUT0Z01fUffVUVVfedIbQibeTX"
};
static float f16_to_f32(uint16_t h){
  uint32_t s=((uint32_t)(h&0x8000u))<<16,e=(h>>10)&31u,m=h&1023u,u;
  if(e==0u){
    if(m==0u){u=s;}
    else{int32_t ev=113;while((m&1024u)==0u){m<<=1;ev--;}u=s|(((uint32_t)ev)<<23)|((m&1023u)<<13);}
  }else if(e==31u){u=s|0x7F800000u|(m<<13);}
  else{u=s|((e+112u)<<23)|(m<<13);}
  float f;memcpy(&f,&u,sizeof(f));return f;
}
static uint32_t b64v(unsigned char c){
  if(c>='A'&&c<='Z')return (uint32_t)(c-'A');
  if(c>='a'&&c<='z')return (uint32_t)(c-'a'+26);
  if(c>='0'&&c<='9')return (uint32_t)(c-'0'+52);
  return c=='+'?62u:63u;
}
static void dec_f16_b64(const char *s,int n,float *o){
  int si=0,bp=3;uint8_t b[3]={0,0,0};
  for(int i=0;i<n;++i){
    uint8_t p[2];
    for(int k=0;k<2;++k){
      if(bp==3){
        uint32_t w=(b64v((unsigned char)s[si])<<18)|(b64v((unsigned char)s[si+1])<<12)
                  |(b64v((unsigned char)s[si+2])<<6)|b64v((unsigned char)s[si+3]);
        si+=4;b[0]=(uint8_t)(w>>16);b[1]=(uint8_t)(w>>8);b[2]=(uint8_t)w;bp=0;
      }
      p[k]=b[bp++];
    }
    o[i]=f16_to_f32((uint16_t)((uint16_t)p[0]|((uint16_t)p[1]<<8)));
  }
}
static float q6d(unsigned char c){
  int v=(c<='9')?(int)(c-'0'):(c<='Z')?(int)(c-'A'+10):(c=='_')?62:(int)(c-'a'+36);
  return (float)(v-31);
}
static float fln(float x){
  uint32_t u;memcpy(&u,&x,4);
  int32_t e=(int32_t)((u>>23)&255u)-127;
  u=(u&0x007FFFFFu)|0x3F800000u;
  float m;memcpy(&m,&u,4);
  if(m>1.41421356f){m*=0.5f;e++;}
  float t=(m-1.0f)/(m+1.0f),t2=t*t;
  return (float)e*0.69314718f+t*(2.0f+t2*(0.66666667f+t2*(0.4f+t2*0.28571429f)));
}
static void ext_b(const float *x,float *o){
  const float i128=1.0f/128.0f,i127=1.0f/127.0f;
  float v[128],u[128];int p=0;
  for(int c=0;c<12;++c){
    if(c<9){memcpy(v,x+(size_t)c*128u,512u);}
    else{
      int bs=(c-9)*3;const float *ax=x+(size_t)bs*128u,*ay=ax+128,*az=ax+256;
      for(int t=0;t<128;++t)v[t]=sqrtf(ax[t]*ax[t]+ay[t]*ay[t]+az[t]*az[t]+1e-12f);
    }
    float sm=0.0f,sa=0.0f,mn=v[0],mx=v[0];
    for(int t=0;t<128;++t){float vt=v[t];sm+=vt;sa+=fabsf(vt);if(vt<mn)mn=vt;if(vt>mx)mx=vt;}
    float mu=sm*i128,vs=0.0f,ms=0.0f;
    for(int t=0;t<128;++t){float ut=v[t]-mu;u[t]=ut;vs+=ut*ut;ms+=fabsf(ut);}
    float vr=vs*i128,sd=sqrtf(vr+1e-12f),zc=0.0f,a1=0.0f,jq=0.0f,jm=0.0f;
    for(int t=0;t<127;++t){
      float pr=u[t]*u[t+1];if(pr<-1e-12f)zc+=1.0f;a1+=pr;
      float dv=v[t+1]-v[t],ad=fabsf(dv);jq+=dv*dv;if(ad>jm)jm=ad;
    }
    o[p]=mu;o[p+1]=fln(sd+1e-4f);o[p+2]=mn;o[p+3]=mx;
    o[p+4]=fln(sa*i128+1e-4f);o[p+5]=fln(ms*i128+1e-4f);
    o[p+6]=zc*i127;o[p+7]=(a1*i127)/(vr+1e-6f);
    o[p+8]=fln(sqrtf(jq*i127+1e-12f)+1e-4f);o[p+9]=fln(jm+1e-4f);p+=10;
    /* Register-pinned 6-bin Goertzel recurrence (6 parallel FMA chains) */
    float b0=BG[0],b1=BG[1],b2=BG[2],b3=BG[3],b4=BG[4],b5=BG[5];
    float q10=0,q20=0,q11=0,q21=0,q12=0,q22=0,q13=0,q23=0,q14=0,q24=0,q15=0,q25=0;
    for(int t=0;t<128;++t){
      float ut=u[t],s0;
      s0=ut+b0*q10-q20;q20=q10;q10=s0; s0=ut+b1*q11-q21;q21=q11;q11=s0;
      s0=ut+b2*q12-q22;q22=q12;q12=s0; s0=ut+b3*q13-q23;q23=q13;q13=s0;
      s0=ut+b4*q14-q24;q24=q14;q14=s0; s0=ut+b5*q15-q25;q25=q15;q15=s0;
    }
    float pw[6]={
      (q10*q10+q20*q20-b0*q10*q20)*i128,(q11*q11+q21*q21-b1*q11*q21)*i128,
      (q12*q12+q22*q22-b2*q12*q22)*i128,(q13*q13+q23*q23-b3*q13*q23)*i128,
      (q14*q14+q24*q24-b4*q14*q24)*i128,(q15*q15+q25*q25-b5*q15*q25)*i128
    };
    for(int k=0;k<6;++k)o[p+k]=fln((pw[k]>0.0f?pw[k]:0.0f)+1e-4f);
    p+=6;
  }
  float gm[3];
  for(int a=0;a<3;++a){
    const float *ta=x+(size_t)(6+a)*128u,*ba=x+(size_t)a*128u;
    float gs=0.0f,gn=ta[0]-ba[0],gx=gn;
    for(int t=0;t<128;++t){float g=ta[t]-ba[t];v[t]=g;gs+=g;if(g<gn)gn=g;if(g>gx)gx=g;}
    float m=gs*i128,gv=0.0f;gm[a]=m;
    for(int t=0;t<128;++t){float d=v[t]-m;gv+=d*d;}
    o[p]=m;o[p+1]=fln(sqrtf(gv*i128+1e-12f)+1e-4f);o[p+2]=gn;o[p+3]=gx;p+=4;
  }
  o[p]=atan2f(gm[1],gm[0]);o[p+1]=atan2f(gm[2],gm[0]);p+=2;
  static const int PR[3][2]={{0,1},{1,2},{0,2}};
  for(int g=0;g<3;++g){
    for(int q=0;q<3;++q){
      const float *ca=x+(size_t)(g*3+PR[q][0])*128u,*cb=x+(size_t)(g*3+PR[q][1])*128u;
      float ma=0.0f,mb=0.0f;for(int t=0;t<128;++t){ma+=ca[t];mb+=cb[t];}
      ma*=i128;mb*=i128;float nm=0.0f,da=0.0f,db=0.0f;
      for(int t=0;t<128;++t){float a=ca[t]-ma,b=cb[t]-mb;nm+=a*b;da+=a*a;db+=b*b;}
      o[p++]=nm/(sqrtf(da*db)+1e-6f);
    }
  }
}
static void run_b(const float *x,const float *st,const float wf[6][BD],float *lg){
  float f[BD],z[BD];ext_b(x,f);
  for(int j=0;j<BD;++j)z[j]=(f[j]-st[j])*st[BD+j];
  for(int k=0;k<6;++k){
    float a0=0,a1=0,a2=0,a3=0;const float *rw=wf[k];int j=0;
    for(;j<=BD-4;j+=4){a0+=rw[j]*z[j];a1+=rw[j+1]*z[j+1];a2+=rw[j+2]*z[j+2];a3+=rw[j+3]*z[j+3];}
    float ac=(a0+a1)+(a2+a3);for(;j<BD;++j)ac+=rw[j]*z[j];
    lg[k]=BB[k]+ac;
  }
}
static void prep_b(float *st,float wf[6][BD]){
  dec_f16_b64(BST,2*BD,st);
  for(int k=0;k<6;++k){float sc=BS[k];for(int j=0;j<BD;++j)wf[k][j]=q6d((unsigned char)BW[k][j])*sc;}
}
void predict_logits(const float *x,float *logits){
  float st[2*BD],wf[6][BD];prep_b(st,wf);run_b(x,st,wf,logits);
}
int predict_one(const float *x){
  float lg[6];predict_logits(x,lg);int b=0;
  for(int k=1;k<6;++k)if(lg[k]>lg[b])b=k;
  return b;
}
void predict_batch(const float *X,int n_samples,int *out){
  float st[2*BD],wf[6][BD];prep_b(st,wf);
  for(int i=0;i<n_samples;++i){
    float lg[6];run_b(X+(size_t)i*1152u,st,wf,lg);
    int b=0;for(int k=1;k<6;++k)if(lg[k]>lg[b])b=k;
    out[i]=b;
  }
}
