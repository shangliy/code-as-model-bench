/* Final Hybrid (auto_researcher): Bare-Metal ANSI C99 Paired-Real 128-pt FFT + Residual MLP(12).
 * Raw (9, 128) float32 50Hz IMU waveforms -> 6 classes. Zero malloc, <=16KB source, -Werror + UBSan clean.
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define FD 336
#define FH 12
static const float FBT[6]={0.121364f,-0.244996f,-0.445675f,0.468294f,-0.164937f,0.0892392f};
static const float FWS[6]={0.0111926f,0.0115624f,0.01119f,0.0161001f,0.0153756f,0.0100676f};
static const float F2S[6]={0.0104038f,0.00969722f,0.0104643f,0.0124044f,0.0136667f,0.0130541f};
static const float FB1[FH]={0.962819f,0.231041f,-0.0652415f,0.417771f,0.360339f,0.194818f,0.404457f,0.303028f,0.286738f,-0.0766866f,-0.249039f,0.0408281f};
static const float F1S[FH]={0.00924072f,0.00563193f,0.010244f,0.0107716f,0.00744802f,0.0108819f,0.00647336f,0.00596728f,0.00720967f,0.00668094f,0.00949633f,0.00747124f};
static const char FST[]=
"TJFRszo1pDCLOns44MJEw1DDKMTrwdaMH7SWMYowuDqrOPnCYcN0wzjECMIEjnqyVzF9MMQ60jjuwk/DY8M2xAHCB5h8uGA4ey8iO6g5NcFhwa7BJcPCwEKN4biKOX8wzTq7OAjBVsGHwY/CE8BPhb22STYVMAA7TjnLwQDCRMKYwzjBbjqhOIQ8EjFeOhY4D8Pmt4TDKcTswb4khbMLMv4wjzpLOCzD+r2swznECsJcLCSwWDP6MJY6Yjgkw8++n8M3xALCMjFlJ6Y2xzEbOvA3IMPDwZnDGcS+wU02nSzDO9IwlzrWOFzBBMDVwdLCVcAhPGY6iT3AMRk65DYhwxcomsMZxNDBJMVTMgjE"
"9TTIxIYvfsSJMcnEZTCrxQgru8a2IJDEXDRexBwz/MSXL33EUjLaxGww6cV5KfzGGCAYxM41hMR7MknFvi3NxMww+MQ/MNDF0ioNx5YgP8CHNtDBEjKlwkMwdMKEMH3DvC3DxBAo8cWgHpTAgDXAwV8xJMKsMDXCSTAwwscwF8SWKqvFtx8dwmA1z8IxMkrDnDGEw6YwHsTMLh/FqShfxnwfg8VjMB7EDzXRxBwwhcQeMs7E6jCyxf4rxMZLIQHFdTJzxI8zBsVEMIXE9DLixOYw8sVAKgfHpCCHxJk0msT0MlXFlS7VxHAx/sTQMNjF4CsYx00hysTSM5bEATIkxRsvlsS4MvnEPjBmxYMt"
"X8YiJ1bBCjV+wZUzLMOyLpTCszAwwwQvKsQ9LEHFRiXyxXcqFMRuNdPEIzCGxJcyr8TxMZ3F3Sy5xnAibzr0xV06gzrRJILFTR0NKGIsW8XXKkgtRTqHJW0sSzD5Meq1+6/FL2yypLCzrqMgOrDKLkCy0iVGLSanyaslpyYsxRDKq8skbFQJRGxBdUusR/1D4TfbN8w3QzgtOC9UE0OfRXJMaUn1RLk4zji8OLo4mzgdVFlEukUyTItJsERVOW85WjmFOUM5Q0X2PVc+jUwXSkBFSDg3OD84WThYOANMkz2uPPpLJ0kARG84hThrOD44MDjNSzFApUBFTL9JzURsOIA4ZjhzOGM4gkG1QY4+"
"g0tGR8NDszdvO5s3QjgsOFpB+D4/QshMOkkgRZY4kzyXOLg4mjivQeI/ZUJdTFZJtUQtOSc8LzmEOUI5/kVoT51AvEphR4BExji0OMw4xTijOPdA5UnBOwtLJ0iVRKg4hjilOGw4YDj4UR5EzUDmSudGTkNwNy1SUzdKOC84rjWLQ/UyqUMyNJJJSjRgSIc03EhHNbJMaTaUV7M16kNbNGdGIjVnSbI0O0jWNHFJ4zWhTns3s1i5NfND1TScRuA1Q0t4NT1JkjV0SVo26k0HOKZYHDRCRHY0IUeHNIpIQTTGSFU0lErzNHtOwjW2WL00BUSaNCFIOTTMR1o0K0kwNM5HnzRETXs1Nli5NAlE"
"eTSyR0Y0X0aCNJVIjDRvSTo1FE+ANlJYjjXFROUyw0MuNGJJRjRESIQ0mUhCNVhMYjZyVoo1/kRRNG1GHDUfSa00XEjQNGtJ2zULTnI3E1h3NZVEyTSqRtc1qkpyNSRJjDVhSVM2fE0EOA5YEjYwRMU0okgXNeFJjzQYRww18UpLNWVMYTadUAw1cUSBNH5H4zQ5S5Y0AkmoNPNKtDR0TDI1JVEyNYBMtTJpQx80yUlUNO9HgDQ8SDY1zUtKNo1VhUFMOn5BjkFdQXo6UUFnQbNB4TqnQb1Br0FsQcRB6z1VPo83d0FAQRFCJUGpQCxBTELjQR1DWkRWRIJDPkQDRBVD70NERDFD";
static const char FWL[6][FD+1]={
"MdKTVSVVVWVRTYXTSaaaaZYXSbSRXXXYZXXVWTRYXZaZTZcPWUYYYXYUQXaSQXWWYXWbPSVTVVVWVUUVXUSZVaaZUVTaTTXSXYZOaLcRQTWTUSVSSWUSXXYYWfgKNWVVfVVVRSWUWYWYXcURVUXSaYYMadaXaUbVUSZbUOYTZbXaXVZTYUZVaWbbbWaVVPWLduXMYbVNXTWJVNe_VPWTWWWURSWUWYWXXbURVUYTaYYMacaXaUaUWUZaUNYRZaXYYUZYTYSNSMUaUgSURMZfXNYfYXYYZVTSWWWVVTWZUSUUWHWVUPVUUJVTVVUVVdobZKfYrcbfQSdHY8dn",
"SLSdXZXXXWXUSaTWXWWWWVPZaUYYVVVUUVUabSRWXWXYRQSXUTVVVVVYaYSXYVWWUUSMSdYaXUXWXPPRUWXWkWWVTVWQYYWYWUUYXUbSRUWUWXZcXZWTUWUUUdMWaXZYdYXXYSYeWOWTVOVVXVVRXgVSWTVSUTVUWVUWYcUYTNTSUUXaVQSHXdYZVVWWXcTYPAVXWZWVUTWjWaO5USWZWTWXZUYeVNWSVNVUXUVSXgVSWSVSVTVVXVUVYbUYTOTSVVNKUWXjVdVWVXVZURVbTUVXUWVUROYTYdWLWQXRWUZVSYSTPXPPTYUUSPTSURRSRcVURTSDI_LjCrcb",
"lQsMUXYYYYYaTSZSSTTTUUZNWWSTVVVXVWQURbcTTSQQWTUcTVTTTUUYTVZTTUVVWWVRjMVXYUYYYaXaZSSTNTUUXSZYTSVVVXVfVmRXVaWZaZWXZXRUUUUUVJMpQVXYJYYXZVYWZZYSYRaWaVTUSOVgTUTZWaUVUUVVVTWWXYYVXXSWSTWhSQQNRRRUUUWYVSVaTOXgXaTOUXVUYhWXXXWUZWYWZYYSYRbWbVTUSOVfTUUZWZUWUUVUVTWWXYZVXWVQbWaUchaWaNaUYbSJVdUNUYUVXeZUYWZcZUXObWaVVeVVaWaaXYXXVaXYXRASTWMQ7SThl3ZSlTH0",
"TaRXeVTTVTTTQVSURcebVWScYXXUYVYXTDLXTSXEP903QdVVdYdbfceQUVQVUXdWWhgkZQeVRgUSTfZgXWUYRXVWbccabXcXdXUUTTUdbWYXTZbcWQYVZXZRYKZQYVPPKRQRYWTSQSSXSXMdPZaVXSaXTaUTQSYQXTYSfYTYTYSYVNBUHSHX9MQgRjZWaUZaeQWWdXVSRXWbWXWMVQZVUUdXWTSRQaSeQXKUNTVUaVXbQTUUPUXWZWaTfWRVSWQSQXWXXUbUVTQQPYRYVWVUWaSUXVUSUWRURSNVNTPcJeOSgQghfOefbWbahebVSEVaTZTdZWWVXWXUWUUU",
"XVTWJRUTRVVXfSWZcNKNTSVOPPUYRURRVlhQWZSmYq_xgOUVNSNOKOMVWSVYZTLUTJffaeLSWaTVVGPCOVXQKRTTPPMLSWNNMQVSSTSRUTQSVPKKSWUZRQQYSlWVWSYXlUWWPWTUWaUSVYbPXQPZRUOUVQUUYVPYTZQVKUVRURWQTdnRjhiSrgYLYGPSPSSWLcUVMTTYXWVQUTUeUYQUUTKPSdVWXOVIXWeYZWUZOQRQYYUUYWRWRXPVKWXSWSYWXTWbRVNTTQYWZOXPVZTTURXTRSUVUUVZVUaYZaXQdNXafXgfFeGFPZPReGPRToTYXWTNOXTSXRQYVZWY",
"SVUSXXVWWUUUXUTUWUUUTTZWVVWVVUVUUXXUTTWVXVUUSWURXYUUUTTXXUWUWUVTSS00CUUTU8UUUfcgXXYUjUTUVVUZSRTeTUUUTUSVXVVVUTUVVSWVWWWVVHVTXWTVHVWWXXUSVUVbUTUTUYVYUTVWTQUWUYUaVXUSUUUUVVVVVVWYVQWaUQURVZVZWbTPTSUWUSVTVQUWTVTSUXTTUXVaUQTSUaUgUVUVUYVYUVUWTQTUTVTUTTTSTXUYUYUXTVWXVSUVUTUVVWVYXWWUWUWUWVWXWSVXURUVVZVZVWUU0b01fVffUTUV0fVcbUfHXPaZeOWURWYVUUVZ"
};
static const char FW1[FH][FD+1]={
"TdMYVRPPPQQVbQOZZVVUSTTaRRaZUUUSSPXQUUUNPMLMXbRSaZWXWVWPWQMZZXYWVYu_eYUQPqPQQTXQSXXTETSTWZURbaUNUSSOOPPceUTURUQTRLbcVUVSUVeMdRPOVOOPRaONOSPWQbOZNUWbSQTWSUSQQQSQWZTQWZSURRQTRRMQQdOUMSQaQYRYWVXbWSVVVUSRSWYdWUVPUOWUUTWVQXOOOVPZQcNXNVUZSSTYRTSTQTRWVZTRWaSTRRQRQTYgTSUSSNROQSRUXdTQVXTPURTPTUOUNONVOdObMZMWuTtuTYSUWbWXuTWRPSSjTYJcUcSSZURZVWXV",
"WaXOWTYYYZYSRXYTQaaabbbSUaSRYZZabVTVTWVZYZZYVYbTVUZZZZZTNXcRPZYYbaYbYNWUYXYZYWUXXURaOabbTSSaTSZTZbbVbVYTQXZXYWXTVXRRYYZZYaaUKYXYaYYYURZWabZWaaYRYTZRaVaQbdbbcVcVWRbbVNaUcdbYaVZUZUbaaUaWaTZRXNZOfuZQZYYRaVXEXOh_ZWZVZWZTVRZVabZVaZZRZTZSaUaQbcbacUcUXTbaWMaSccbXaUcWYYWLYTYaYbYTVOZaYSZbZYZZbZXRZXaZYSZVYRYSYOYXWQWWTNUSYWTVTYdZaKbVfZalaDgIh7VW",
"abbNUSWXXYXVUTZSQXXXYYdRSaRQWWXZZWURRXXWVXWVWYZVVUXXXXXVQUdRPWVWYYYbaMUSXWXYXYWYZSQXLXYYVSTcSRXTXZZVYXWUSXXXXVURUWRTXWXYXUaYMWVWUXXWTSWSZdXWZbYUXVWSWQYWYcYbZXYVURZZUPYUadaZYWWTWVZgWQWTXUWSUMYQeuXRXUXVYXUDVPf_YaXUXXWTTSXSZdXWZaYTXUWSWPYWYcYaZWYUVSZZUOYSacaYYUbXYZVKXTYZYXXTVTXUXUXXYXXYabVQXUZdXVXWYUWTYPYXYQZYUOVTYYUXUYYYZNXTZZaqh2hGn5QO",
"QWTSXXVVVUUVXUTVWUUUTTYWVVVVUUUUUXXVSWYWXWVVUWTUUVTTTTTWXTXTUTUTSS11BUVVU7UUUecfVXYUkUTTWXWXTSTeTUUUTUSWXUUUTTUUUUWVVVVUUHWSWWTVHVVWXXURUWUaUTUUUXVYTSUVTRTVTXUZVXUTUUUVUVUWUWWYVRXaVRVQVXVVUXTSTUUYUTUWVUTUTVTTTYTUUYUYVUTRUYUdTUTUTXVZTTTWTRTTTVTUTUTTTVUYUXUXUWVYUSUVTSTUUVUXWVWVWVVUVVVWVTUYURUWVbVXUVUV0b10eWeeWUWW0eXZbVdKXRaYcQWURWYVTVVY",
"HXDcXUVVVVWOScTXWaabaaScXXXWXXXXYVXacPMZZadcRVaQXUZZZYYTVaUWVYYYYXVXLbXVVWWVWOPRSYXbdbaaRVSUYYYVYXYPbHfPPSXSUUZXTXWRXZYYXlaGVYWWlWVWSPWcVRVWVYTRTSZRdjYHbZbUYRaUWSYaYWWVWTUUVSaVZSWHbeegcXbVZXVOXYXQZeVJVOZZYRYaVJYVXTYWTQXbVQVVVXTRTSaTdiYHbXbTYQbTYVYZYVXTXSUTWSTRRXTaSPTaThSXSJalWMYgYXZYVMUOXcULUPXZTQUSVKWVOSPPRMSQVPRRSYmXURlYqYUJE_SXDTkv",
"PYNWORUUUWWadWZWYTTUYYYUTRRXVVVRXcZXbWTnfouqbRWcKOPONSSYXUbTVWPVVPbdVgOTWZUWX9K7QRUWKWYXYXWUOVSISRWPVNWNRQUQSPQKTaRRUVVYUqcOeRXWqVWWTWVSYWXbXVaPWTUWXUSUXUWUXXSUWcVWPJULUTVUXkmPmgkWpfeKeKZQNPQTQfURRZXaWaXRULZlVVRRRRLSUbWRYTXWXWbRWUXWWSURYaWSacUVUaUWMJVQUVWYXUXXSaPRQOUWTVVWUOYeUMYbWZXVVSUaVRaZYeXUaKVabTcc9cB8YVYXaAYMXvhfOe0UYlSYOHXROZhj",
"YaSUcSUVWUUiUVhQJZZYZadXWYVSYVXYXYZQlGG7659EJcTXcVdbdbejUYPYSbdZaihnaKhYUjWUUfbfQaRZxZYaifijZXayZYWTTVTbXZXZWaRTRaTRVRSUaKZQTZSRKTSSVVSNUcUgTWNaRfXMTRafYeZdVWWVVOZaYZVUXcUcUS6K9VDi7NHoFjEEaCgvjXaZfdVUWfZVbeZLaTccXVaTWZSPTcTcTRNTQVWPWTYcXZYbTRWUYXZUZMURXaUZUbXQZeWTZaUNTZSaPJUhUcTXVYUXReXpQNQaQXQTLfQYhKhhfFdfiWhiieiVV1LbR_RQXKXSZWpFZaha",
"fJhdLYUVTVVPTVVWaOLOPNVObPVZQURMRaQabicmeonnhOShOUIIHJGRZXLZfLJOICeWgRRfXaVUUELERXcQuQOODHEIUYNFNNSeXgTLRVRVUTXXZhTXQQQPKgIjCcoagZWWSLblYZWQVMZMbTLMWiPeSQRZSOQaTSRXQgScQMQLShiRkcgalpUAS4TFLWKbGJPkGNPYTgLaOiJEOVJULMQeXWclYQWEWHbObRPTTeRTSPRYSLRQQSPVOgSfPMRPTORZVKRNWZZZYRXYWcSWQUPHNTQWRUclekaQaNYEcBcKeXeeFZGFDfCGeFDQMI9hjVAJ0dWJamKeYtSN",
"TMScZZZZZYZTQeUXXZZZZZVYcUZYYXYYXVSdbSQZaZbbPPWWVUYYZYYYXcSXXYZZYXUOTbZaZWaYZNNRTYYaiaZZRTVQaaZWZYXYaUcSQWYWYZcdZaWSXZXYXgNVXZaagaZaZPahYOZSXPYSZTYPblYPZUZTYSYTZUXYbbXXWPVRWSaaYPVGaebcaVaVacWVTEYWZaYSXRZhZZSAXQZZYSZVaQahYNZRYOYSZSZRckYOZSZSYRZTaWYXbZYWXOWQYTPIWZZkXbXXXZXXWPYdWRYaYYYVUOaMbgYKZOaSYRaSVXVUNXNNRVSRUNRQSSTTRbbTUVRCG_LhBjfd",
"iSnOUVYYYYYcUSYSRUUUVVbOVXSRVVVXXVRSRZbUUUSSWUUbSUUUUVVZTUaSRUUVWXXUhOUVYVYYYaXZZSRULUVVXTXYSRVUVXXcVjRXVZWZaZVVYXRUVUVVWMQkPVWYMYYXYUXUZaYVYVaWaVUTTNWgUWVZXZUVUTWVVTXWYaZXYXTUUUXjTQROSSSUURXWXaVZVRXfXbTLUWXbYhWXXXVTXUXUZaYVYVaWaWUTTNWfUWVZXZUVUTWUVTXWYaZXXWYTaWZRbdaWaOaTYaTLWbVPVYVWYeYSXUZdZXXQaWZVWaWWZWZZXXWWXZXYWVFVUWLRDVUkl0ZQnNJ7",
"mIsSXaaaaZZcSVWUVTTTUUUOaSWWWWWWVVPXUZbUWTRSWPReRUTUUVUaWWUVWVWWVWVLiSXaaVaZZWUXWUVTUTUUXTaRVWWWWWVhUoPYXbXbbcYcbZTVUVUUVMFrVXaaMaaZdVZaZTZSYMbWcVUUTUWgTPTVVYTUXXUSYZWYWSXSXWTZTRUZSURORRTWWaWcQ9VdUQYiXaVbWdP4YgXbYVWVdWaaZTZSYMcWcVUUTUWfTQTVVYUVXWURYYWYWTXTXWSLcVdfdlbSbKcVadSJVeULUXUTVbcWaZaWaUYLcWdVVkUVWcWWXgWXVWWVWQ4RQfHS0QOTeLPeZoL2",
"YUWWHQTTTVURbSZZbNLNUUeTRLSVNRNPVhabWaTrfuz_fQWQLPMJJPOXYTaVVNDORKaaZgKRUWRUWAK7LWZTRTUUOOLPOTNZMOTRRTOTWRNPTPPJWaUVSQSZUoXXZQVVoVVWTXWXXbWJWWeWYUPYTWMNVRVXWVPbQbPTJSQPSURMOZpMpmkQsmeMdFZMJKOXMjScLRTWQSMKNSQkRfMSOOFKUfWXWQU9XWdcYbVhSQOFYVWVYVTXOYPRJXTSTXXVUXScQUNUQPVXUMSGWaUPTVVbPMVWPPUXXVbfZSWNdSYeaaaaAbC9NZOMYBOOUqTHVWp8RFaLbTKSTUbT"
};
static const char FW2[6][FH+1]={
"EosSnhTGUQ0S",
"GM0RmTRiyHhT",
"LbmS8KTbNr_S",
"qTTJV0w9TUT5",
"aORKQ_DoNUQu",
"ISS_STUVQUTW"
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
typedef struct{float st[2*FD],wl[6][FD],w1[FH][FD],w2[6][FH],twr[64],twi[64];} FParams;
static void fft128(float *re,float *im,const float *twr,const float *twi){
  for(int i=1,j=0;i<128;++i){
    int b=64;for(;(j&b)!=0;b>>=1)j^=b;j^=b;
    if(i<j){float tr=re[i];re[i]=re[j];re[j]=tr;float ti=im[i];im[i]=im[j];im[j]=ti;}
  }
  for(int i=0;i<128;i+=2){
    float ar=re[i],ai=im[i],br=re[i+1],bi=im[i+1];
    re[i]=ar+br;im[i]=ai+bi;re[i+1]=ar-br;im[i+1]=ai-bi;
  }
  for(int st=1;st<7;++st){
    int len=2<<st,hf=len>>1,step=64>>st;
    for(int i=0;i<128;i+=len){
      for(int j=0;j<hf;++j){
        int u=i+j,v=u+hf,ti=j*step;
        float wr=twr[ti],wi=twi[ti];
        float vr=re[v]*wr-im[v]*wi,vi=re[v]*wi+im[v]*wr;
        re[v]=re[u]-vr;im[v]=im[u]-vi;re[u]+=vr;im[u]+=vi;
      }
    }
  }
}
static void bands7(const float *pw,float *o){
  static const int LO[7]={1,3,6,9,15,25,43},HI[7]={3,6,9,15,25,43,65};
  float tot=1e-6f;for(int k=1;k<65;++k)tot+=pw[k];
  float it=1.0f/tot;
  for(int b=0;b<7;++b){
    float e=0.0f;for(int k=LO[b];k<HI[b];++k)e+=pw[k];
    o[2*b]=fln(e+1e-4f);o[2*b+1]=e*it;
  }
}
static void ext_f(const float *x,const FParams *pm,float *o){
  const float i128=1.0f/128.0f,i127=1.0f/127.0f,i126=1.0f/126.0f;
  float cen[12][128],v[128];int p=0;
  for(int c=0;c<12;++c){
    if(c<9){memcpy(v,x+(size_t)c*128u,512u);}
    else{
      int bs=(c-9)*3;const float *ax=x+(size_t)bs*128u,*ay=ax+128,*az=ax+256;
      for(int t=0;t<128;++t)v[t]=sqrtf(ax[t]*ax[t]+ay[t]*ay[t]+az[t]*az[t]+1e-12f);
    }
    float sm=0.0f,sa=0.0f,mn=v[0],mx=v[0];
    for(int t=0;t<128;++t){float vt=v[t];sm+=vt;sa+=fabsf(vt);if(vt<mn)mn=vt;if(vt>mx)mx=vt;}
    float mu=sm*i128,vs=0.0f,ms=0.0f,*u=cen[c];
    for(int t=0;t<128;++t){float ut=v[t]-mu;u[t]=ut;vs+=ut*ut;ms+=fabsf(ut);}
    float vr=vs*i128,sd=sqrtf(vr+1e-12f),zc=0.0f,a1=0.0f,a2=0.0f,jq=0.0f,jm=0.0f;
    for(int t=0;t<127;++t){
      float pr=u[t]*u[t+1];if(pr<-1e-12f)zc+=1.0f;a1+=pr;
      if(t<126)a2+=u[t]*u[t+2];
      float dv=v[t+1]-v[t],ad=fabsf(dv);jq+=dv*dv;if(ad>jm)jm=ad;
    }
    float jr=sqrtf(jq*i127+1e-12f);
    o[p]=mu;o[p+1]=mn;o[p+2]=mx;o[p+3]=zc*i127;
    o[p+4]=(a1*i127)/(vr+1e-6f);o[p+5]=(a2*i126)/(vr+1e-6f);
    o[p+6]=fln(sd+1e-4f);o[p+7]=fln(sa*i128+1e-4f);o[p+8]=fln(ms*i128+1e-4f);
    o[p+9]=fln(jr+1e-4f);o[p+10]=fln(jm+1e-4f);p+=11;
  }
  float re[128],im[128],px[65],py[65];
  for(int q=0;q<6;++q){
    memcpy(re,cen[2*q],512u);memcpy(im,cen[2*q+1],512u);fft128(re,im,pm->twr,pm->twi);
    px[0]=0.0f;py[0]=0.0f;
    for(int k=1;k<64;++k){
      int nk=128-k;
      float xr=0.5f*(re[k]+re[nk]),xi=0.5f*(im[k]-im[nk]);
      float yr=0.5f*(im[k]+im[nk]),yi=0.5f*(re[nk]-re[k]);
      px[k]=(xr*xr+xi*xi)*i128;py[k]=(yr*yr+yi*yi)*i128;
    }
    px[64]=re[64]*re[64]*i128;py[64]=im[64]*im[64]*i128;
    bands7(px,o+p);p+=14;bands7(py,o+p);p+=14;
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
  float gnm=sqrtf(gm[0]*gm[0]+gm[1]*gm[1]+gm[2]*gm[2]+1e-12f);
  o[p]=gm[0]/gnm;o[p+1]=gm[1]/gnm;o[p+2]=gm[2]/gnm;
  o[p+3]=atan2f(gm[1],gm[0]);o[p+4]=atan2f(gm[2],gm[0]);o[p+5]=atan2f(gm[2],gm[1]);p+=6;
  static const int PR[3][2]={{0,1},{1,2},{0,2}};
  for(int g=0;g<3;++g)for(int q=0;q<3;++q){
    const float *ca=cen[g*3+PR[q][0]],*cb=cen[g*3+PR[q][1]];
    float nm=0.0f,da=0.0f,db=0.0f;
    for(int t=0;t<128;++t){nm+=ca[t]*cb[t];da+=ca[t]*ca[t];db+=cb[t]*cb[t];}
    o[p++]=nm/(sqrtf(da*db)+1e-6f);
  }
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){
    const float *ca=cen[i],*cb=cen[3+j];
    float nm=0.0f,da=0.0f,db=0.0f;
    for(int t=0;t<128;++t){nm+=ca[t]*cb[t];da+=ca[t]*ca[t];db+=cb[t]*cb[t];}
    o[p++]=nm/(sqrtf(da*db)+1e-6f);
  }
}
static void prep_f(FParams *pm){
  dec_f16_b64(FST,2*FD,pm->st);
  for(int k=0;k<64;++k){
    float a=-6.2831853071795864769f*(float)k/128.0f;
    pm->twr[k]=cosf(a);pm->twi[k]=sinf(a);
  }
  for(int k=0;k<6;++k){
    float sl=FWS[k],s2=F2S[k];
    for(int j=0;j<FD;++j)pm->wl[k][j]=q6d((unsigned char)FWL[k][j])*sl;
    for(int i=0;i<FH;++i)pm->w2[k][i]=q6d((unsigned char)FW2[k][i])*s2;
  }
  for(int i=0;i<FH;++i){
    float s1=F1S[i];
    for(int j=0;j<FD;++j)pm->w1[i][j]=q6d((unsigned char)FW1[i][j])*s1;
  }
}
static void run_f(const float *x,const FParams *pm,float *lg){
  float f[FD],z[FD],h[FH];ext_f(x,pm,f);
  for(int j=0;j<FD;++j)z[j]=(f[j]-pm->st[j])*pm->st[FD+j];
  for(int i=0;i<FH;++i){
    float a0=0,a1=0,a2=0,a3=0;const float *rw=pm->w1[i];
    for(int j=0;j<FD;j+=4){a0+=rw[j]*z[j];a1+=rw[j+1]*z[j+1];a2+=rw[j+2]*z[j+2];a3+=rw[j+3]*z[j+3];}
    float ac=FB1[i]+(a0+a1)+(a2+a3);
    h[i]=ac>0.0f?ac:0.0f;
  }
  for(int k=0;k<6;++k){
    float a0=0,a1=0,a2=0,a3=0;const float *rl=pm->wl[k],*r2=pm->w2[k];
    for(int j=0;j<FD;j+=4){a0+=rl[j]*z[j];a1+=rl[j+1]*z[j+1];a2+=rl[j+2]*z[j+2];a3+=rl[j+3]*z[j+3];}
    float ac=FBT[k]+(a0+a1)+(a2+a3);
    for(int i=0;i<FH;++i)ac+=r2[i]*h[i];
    lg[k]=ac;
  }
}
void predict_logits(const float *x,float *logits){FParams pm;prep_f(&pm);run_f(x,&pm,logits);}
int predict_one(const float *x){
  float lg[6];predict_logits(x,lg);int b=0;
  for(int k=1;k<6;++k)if(lg[k]>lg[b])b=k;
  return b;
}
void predict_batch(const float *X,int n_samples,int *out){
  FParams pm;prep_f(&pm);
  for(int i=0;i<n_samples;++i){
    float lg[6];run_f(X+(size_t)i*1152u,&pm,lg);
    int b=0;for(int k=1;k<6;++k)if(lg[k]>lg[b])b=k;
    out[i]=b;
  }
}
