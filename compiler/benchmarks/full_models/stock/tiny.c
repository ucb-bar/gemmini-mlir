/* Two source-audited Jack Tiny ABI replacements using stock automatic WS.
 * No model controller, parameters, expected outputs, host math or scales here.
 */
#include "include/gemmini.h"
#include <stdarg.h>
_Static_assert(sizeof(int)==4 && sizeof(void *)==8, "RV64 int ABI required");
_Static_assert(DIM==16 && BANK_NUM==4 && BANK_ROWS==4096 && ACC_ROWS==1024,
               "selected Gemmini geometry required");
_Static_assert(sizeof(elem_t)==1 && sizeof(acc_t)==4, "i8/i32 required");
__attribute__((noreturn,noinline)) static void provider_fail(unsigned code) {
  __asm__ volatile("fence" ::: "memory");
  *(volatile uint64_t *)(uintptr_t)0x80001000ULL = ((uint64_t)code<<1)|1;
  for (;;) __asm__ volatile("wfi");
}
/* Stock auto selection uses sqrt only on positive finite compile-time
 * geometry values. Use the standard RV64 double square-root instruction,
 * observing the caller's normal dynamic FRM, with no external libc state. */
double sqrt(double value) {
  double result;
  __asm__("fsqrt.d %0, %1" : "=f"(result) : "f"(value));
  return result;
}
/* Header assertion paths fail visibly instead of silently continuing. */
int printf(const char *format, ...) { (void)format; provider_fail(161); }
int puts(const char *text) { (void)text; provider_fail(162); }
void exit(int status) { provider_fail(status ? (unsigned)status : 163); }
static int supported(int m,int k,int n) {
  if ((m==1 || m==128) && ((k==2048 && (n==2048 || n==256 || n==5632)) ||
                                      (k==5632 && n==2048))) return 1;
  if (m==1 && k==2048 && n==32000) return 1;
  if (m==128 && ((k==64 && n==128) || (k==128 && n==64))) return 1;
  return m==1 && ((k==64 && (n==144 || n==160)) ||
                  ((k==144 || k==160) && n==64));
}
__attribute__((noinline)) static void dispatch(const int8_t *a,const int8_t *b,
    int32_t *c,int m,int k,int n,int sa,int sb,int sc,int trans_b) {
  if (!a || !b || !c || !supported(m,k,n) || sa!=k || sb!=n || sc!=n || trans_b!=0)
    provider_fail(164);
  tiled_matmul_auto((size_t)m,(size_t)n,(size_t)k,a,b,NULL,c,
      (size_t)sa,(size_t)sb,0,(size_t)sc,
      MVIN_SCALE_IDENTITY,MVIN_SCALE_IDENTITY,MVIN_SCALE_IDENTITY,
      NO_ACTIVATION,ACC_SCALE_IDENTITY,0.0f,
      false,false,false,true,false,0,WS);
  /* Auto WS includes a fence; retain explicit synchronous ABI completion. */
  gemmini_fence();
}
__attribute__((used,noinline,section(".text.provider_entry.dense")))
void provider_dense(const int8_t *a,const int8_t *b,int32_t *c,
                    int m,int k,int n,int mode) {
  if (m!=1 || mode!=2) provider_fail(165);
  dispatch(a,b,c,m,k,n,k,n,n,0);
}
__attribute__((used,noinline,section(".text.provider_entry.generic")))
void provider_generic(const int8_t *a,const int8_t *b,int32_t *c,
                      int m,int k,int n,int sa,int sb,int sc,int trans_b) {
  dispatch(a,b,c,m,k,n,sa,sb,sc,trans_b);
}
