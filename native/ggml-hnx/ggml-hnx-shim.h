/*
 * ggml-hnx-shim.h — ggml's calling convention, over the plain-C decoder.
 *
 * Separate from ggml-hnx.c so the arithmetic can be built and tested
 * with no ggml headers anywhere in sight. That separation is what let
 * the bit order be verified against the Python encoder before any of
 * this touched upstream, and it is what keeps a llama.cpp rebase from
 * ever needing the decoder rewritten: only this file speaks ggml, and
 * all it does is adapt signatures.
 *
 * ggml wants one function per type with a fixed shape:
 *
 *     void to_float(const void *x, float *y, int64_t k)
 *     void vec_dot (int n, float *s, size_t bs, const void *x,
 *                   size_t bx, const void *y, size_t by, int nrc)
 *
 * where k and n are counts of *weights*, not blocks. Converting those to
 * block counts is the only real work here.
 */
#ifndef GGML_HNX_SHIM_H
#define GGML_HNX_SHIM_H

#include <stddef.h>
#include <stdint.h>

#include "ggml-hnx.h"

/* Exported from ggml-base like ggml's own API. ggml-base is built with
 * hidden visibility (CMake's VISIBILITY_PRESET), and ggml-cpu, a separate
 * library, calls these through the traits table: unexported, the link of
 * libggml-cpu fails with "undefined reference to hnx_ggml_vec_dot_...". */
#ifndef HNX_SHIM_API
#  ifdef GGML_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#      ifdef GGML_BUILD
#        define HNX_SHIM_API __declspec(dllexport)
#      else
#        define HNX_SHIM_API __declspec(dllimport)
#      endif
#    else
#      define HNX_SHIM_API __attribute__ ((visibility ("default")))
#    endif
#  else
#    define HNX_SHIM_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

HNX_SHIM_API void hnx_ggml_to_float_iq0_9 (const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_iq0_75(const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_iq0_5 (const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_iq0_25(const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_int1  (const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_hnx1375(const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_hnx15125(const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_hnxiq1s(const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_int4  (const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_fp2   (const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_int8  (const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_int2  (const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_int3  (const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_fp8   (const void *x, float *y, int64_t k);
HNX_SHIM_API void hnx_ggml_to_float_q8_K  (const void *x, float *y, int64_t k);

HNX_SHIM_API void hnx_ggml_vec_dot_iq0_9 (int n, float *s, size_t bs, const void *x,
                             size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_iq0_75(int n, float *s, size_t bs, const void *x,
                             size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_iq0_5 (int n, float *s, size_t bs, const void *x,
                             size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_iq0_25(int n, float *s, size_t bs, const void *x,
                             size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_int1  (int n, float *s, size_t bs, const void *x,
                             size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_hnx1375(int n, float *s, size_t bs, const void *x,
                               size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_hnx15125(int n, float *s, size_t bs, const void *x,
                                size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_hnxiq1s(int n, float *s, size_t bs, const void *x,
                               size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_int4(int n, float *s, size_t bs, const void *x,
                            size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_fp2(int n, float *s, size_t bs, const void *x,
                           size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_int8(int n, float *s, size_t bs, const void *x,
                            size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_int2(int n, float *s, size_t bs, const void *x,
                            size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_int3(int n, float *s, size_t bs, const void *x,
                            size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_fp8(int n, float *s, size_t bs, const void *x,
                           size_t bx, const void *y, size_t by, int nrc);
HNX_SHIM_API void hnx_ggml_vec_dot_q8_K(int n, float *s, size_t bs, const void *x,
                           size_t bx, const void *y, size_t by, int nrc);

#ifdef __cplusplus
}
#endif

#endif /* GGML_HNX_SHIM_H */
