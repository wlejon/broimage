#pragma once
// Internal: sixteen bytes at a time, the same on NEON, SSE2 and neither. Every
// operation is defined to the bit (wraps or saturates as its name says), so
// what is written with them gives one answer on every machine.

#include <cstdint>
#include <cstring>

#if !defined(BROIMAGE_NO_SIMD) && (defined(__aarch64__) || defined(_M_ARM64))
#define BROIMAGE_NEON 1
#include <arm_neon.h>
#elif !defined(BROIMAGE_NO_SIMD) && (defined(__SSE2__) || defined(_M_X64))
#define BROIMAGE_SSE2 1
#include <emmintrin.h>
#endif

namespace broimage::simd {

#if defined(BROIMAGE_NEON)

struct U8 { uint8x16_t v; };
struct S16 { int16x8_t v; };
struct S32 { int32x4_t v; };

inline U8 load(const uint8_t* p) { return {vld1q_u8(p)}; }
inline U8 loadHalf(const uint8_t* p) { return {vcombine_u8(vld1_u8(p), vdup_n_u8(0))}; }
inline U8 loadQuarter(const uint8_t* p) { uint32_t x; std::memcpy(&x, p, 4); return {vreinterpretq_u8_u32(vsetq_lane_u32(x, vdupq_n_u32(0), 0))}; }
inline void store(uint8_t* p, U8 a) { vst1q_u8(p, a.v); }
inline void storeHalf(uint8_t* p, U8 a) { vst1_u8(p, vget_low_u8(a.v)); }
inline void storeQuarter(uint8_t* p, U8 a) { const uint32_t x = vgetq_lane_u32(vreinterpretq_u32_u8(a.v), 0); std::memcpy(p, &x, 4); }
inline U8 all8(uint8_t x) { return {vdupq_n_u8(x)}; }
inline U8 add8(U8 a, U8 b) { return {vaddq_u8(a.v, b.v)}; }
inline U8 sub8(U8 a, U8 b) { return {vsubq_u8(a.v, b.v)}; }
inline U8 addSat(U8 a, U8 b) { return {vqaddq_u8(a.v, b.v)}; }
inline U8 subSat(U8 a, U8 b) { return {vqsubq_u8(a.v, b.v)}; }
inline U8 addSatS8(U8 a, U8 b) { return {vreinterpretq_u8_s8(vqaddq_s8(vreinterpretq_s8_u8(a.v), vreinterpretq_s8_u8(b.v)))}; }
inline U8 subSatS8(U8 a, U8 b) { return {vreinterpretq_u8_s8(vqsubq_s8(vreinterpretq_s8_u8(a.v), vreinterpretq_s8_u8(b.v)))}; }
template <int N> U8 shrS8(U8 a) { return {vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(a.v), N))}; }
template <int N> U8 shrU8(U8 a) { return {vshrq_n_u8(a.v, N)}; }
inline U8 diff(U8 a, U8 b) { return {vabdq_u8(a.v, b.v)}; }
inline U8 max8(U8 a, U8 b) { return {vmaxq_u8(a.v, b.v)}; }
inline U8 atMost(U8 a, U8 b) { return {vcleq_u8(a.v, b.v)}; }  // 255 where a <= b
inline U8 operator&(U8 a, U8 b) { return {vandq_u8(a.v, b.v)}; }
inline U8 operator|(U8 a, U8 b) { return {vorrq_u8(a.v, b.v)}; }
inline U8 operator^(U8 a, U8 b) { return {veorq_u8(a.v, b.v)}; }
inline U8 andNot(U8 a, U8 b) { return {vbicq_u8(a.v, b.v)}; }  // a and not b
inline bool any(U8 a) { return vmaxvq_u8(a.v) != 0; }
inline U8 zipLo(U8 a, U8 b) { return {vzip1q_u8(a.v, b.v)}; }
inline U8 zipHi(U8 a, U8 b) { return {vzip2q_u8(a.v, b.v)}; }
inline U8 zipLo16(U8 a, U8 b) { return {vreinterpretq_u8_u16(vzip1q_u16(vreinterpretq_u16_u8(a.v), vreinterpretq_u16_u8(b.v)))}; }
inline U8 zipHi16(U8 a, U8 b) { return {vreinterpretq_u8_u16(vzip2q_u16(vreinterpretq_u16_u8(a.v), vreinterpretq_u16_u8(b.v)))}; }
inline U8 zipLo32(U8 a, U8 b) { return {vreinterpretq_u8_u32(vzip1q_u32(vreinterpretq_u32_u8(a.v), vreinterpretq_u32_u8(b.v)))}; }
inline U8 zipHi32(U8 a, U8 b) { return {vreinterpretq_u8_u32(vzip2q_u32(vreinterpretq_u32_u8(a.v), vreinterpretq_u32_u8(b.v)))}; }
inline U8 zipLo64(U8 a, U8 b) { return {vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(a.v), vreinterpretq_u64_u8(b.v)))}; }
inline U8 zipHi64(U8 a, U8 b) { return {vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(a.v), vreinterpretq_u64_u8(b.v)))}; }

inline S16 load(const int16_t* p) { return {vld1q_s16(p)}; }
inline S16 loadHalf(const int16_t* p) { return {vcombine_s16(vld1_s16(p), vdup_n_s16(0))}; }
inline void store(int16_t* p, S16 a) { vst1q_s16(p, a.v); }
inline S16 all16(int16_t x) { return {vdupq_n_s16(x)}; }
inline S16 widenLo(U8 a) { return {vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(a.v)))}; }
inline S16 widenHi(U8 a) { return {vreinterpretq_s16_u16(vmovl_high_u8(a.v))}; }
inline S16 widenLoS8(U8 a) { return {vmovl_s8(vget_low_s8(vreinterpretq_s8_u8(a.v)))}; }
inline S16 widenHiS8(U8 a) { return {vmovl_high_s8(vreinterpretq_s8_u8(a.v))}; }
inline U8 narrow(S16 a, S16 b) { return {vqmovun_high_s16(vqmovun_s16(a.v), b.v)}; }  // to 0..255
inline U8 narrowS8(S16 a, S16 b) { return {vreinterpretq_u8_s8(vqmovn_high_s16(vqmovn_s16(a.v), b.v))}; }
inline S16 operator+(S16 a, S16 b) { return {vaddq_s16(a.v, b.v)}; }
inline S16 operator-(S16 a, S16 b) { return {vsubq_s16(a.v, b.v)}; }
inline S16 operator*(S16 a, S16 b) { return {vmulq_s16(a.v, b.v)}; }  // the low half
inline S16 operator|(S16 a, S16 b) { return {vorrq_s16(a.v, b.v)}; }
inline S16 subSatU16(S16 a, S16 b) { return {vreinterpretq_s16_u16(vqsubq_u16(vreinterpretq_u16_s16(a.v), vreinterpretq_u16_s16(b.v)))}; }
template <int N> S16 shl(S16 a) { return {vshlq_n_s16(a.v, N)}; }
template <int N> S16 shr(S16 a) { return {vshrq_n_s16(a.v, N)}; }
template <int N> S16 shrU(S16 a) { return {vreinterpretq_s16_u16(vshrq_n_u16(vreinterpretq_u16_s16(a.v), N))}; }
inline S16 mulHi(S16 a, S16 b) {
    const int32x4_t lo = vmull_s16(vget_low_s16(a.v), vget_low_s16(b.v)), hi = vmull_high_s16(a.v, b.v);
    return {vuzp2q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi))};
}
inline S16 mulHiU(S16 a, uint16_t b) {
    const uint16x8_t u = vreinterpretq_u16_s16(a.v);
    const uint32x4_t lo = vmull_n_u16(vget_low_u16(u), b), hi = vmull_high_n_u16(u, b);
    return {vreinterpretq_s16_u16(vuzp2q_u16(vreinterpretq_u16_u32(lo), vreinterpretq_u16_u32(hi)))};
}
inline S16 zipLo(S16 a, S16 b) { return {vzip1q_s16(a.v, b.v)}; }
inline S16 zipHi(S16 a, S16 b) { return {vzip2q_s16(a.v, b.v)}; }
inline S16 zipLo32(S16 a, S16 b) { return {vreinterpretq_s16_s32(vzip1q_s32(vreinterpretq_s32_s16(a.v), vreinterpretq_s32_s16(b.v)))}; }
inline S16 zipHi32(S16 a, S16 b) { return {vreinterpretq_s16_s32(vzip2q_s32(vreinterpretq_s32_s16(a.v), vreinterpretq_s32_s16(b.v)))}; }
inline S16 zipLo64(S16 a, S16 b) { return {vreinterpretq_s16_s64(vzip1q_s64(vreinterpretq_s64_s16(a.v), vreinterpretq_s64_s16(b.v)))}; }
inline S16 zipHi64(S16 a, S16 b) { return {vreinterpretq_s16_s64(vzip2q_s64(vreinterpretq_s64_s16(a.v), vreinterpretq_s64_s16(b.v)))}; }
inline bool any(S16 a) { return vmaxvq_u16(vreinterpretq_u16_s16(a.v)) != 0; }

inline S32 all32(int32_t x) { return {vdupq_n_s32(x)}; }
inline S32 operator+(S32 a, S32 b) { return {vaddq_s32(a.v, b.v)}; }
inline S32 operator-(S32 a, S32 b) { return {vsubq_s32(a.v, b.v)}; }
template <int N> S32 shr(S32 a) { return {vshrq_n_s32(a.v, N)}; }
/// a's low (high) four times x, plus b's times y.
inline S32 mulAddLo(S16 a, int16_t x, S16 b, int16_t y) { return {vmlal_n_s16(vmull_n_s16(vget_low_s16(a.v), x), vget_low_s16(b.v), y)}; }
inline S32 mulAddHi(S16 a, int16_t x, S16 b, int16_t y) { return {vmlal_high_n_s16(vmull_high_n_s16(a.v, x), b.v, y)}; }
template <int N> S32 widenShlLo(S16 a) { return {vshll_n_s16(vget_low_s16(a.v), N)}; }  // N up to 15
template <int N> S32 widenShlHi(S16 a) { return {vshll_high_n_s16(a.v, N)}; }
inline S16 narrow(S32 a, S32 b) { return {vqmovn_high_s32(vqmovn_s32(a.v), b.v)}; }  // saturates

#elif defined(BROIMAGE_SSE2)

struct U8 { __m128i v; };
struct S16 { __m128i v; };
struct S32 { __m128i v; };

inline U8 load(const uint8_t* p) { return {_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))}; }
inline U8 loadHalf(const uint8_t* p) { return {_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))}; }
inline U8 loadQuarter(const uint8_t* p) { int x; std::memcpy(&x, p, 4); return {_mm_cvtsi32_si128(x)}; }
inline void store(uint8_t* p, U8 a) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), a.v); }
inline void storeHalf(uint8_t* p, U8 a) { _mm_storel_epi64(reinterpret_cast<__m128i*>(p), a.v); }
inline void storeQuarter(uint8_t* p, U8 a) { const int x = _mm_cvtsi128_si32(a.v); std::memcpy(p, &x, 4); }
inline U8 all8(uint8_t x) { return {_mm_set1_epi8(static_cast<char>(x))}; }
inline U8 add8(U8 a, U8 b) { return {_mm_add_epi8(a.v, b.v)}; }
inline U8 sub8(U8 a, U8 b) { return {_mm_sub_epi8(a.v, b.v)}; }
inline U8 addSat(U8 a, U8 b) { return {_mm_adds_epu8(a.v, b.v)}; }
inline U8 subSat(U8 a, U8 b) { return {_mm_subs_epu8(a.v, b.v)}; }
inline U8 addSatS8(U8 a, U8 b) { return {_mm_adds_epi8(a.v, b.v)}; }
inline U8 subSatS8(U8 a, U8 b) { return {_mm_subs_epi8(a.v, b.v)}; }
template <int N> U8 shrS8(U8 a) {
    const __m128i lo = _mm_srai_epi16(_mm_unpacklo_epi8(a.v, a.v), 8 + N), hi = _mm_srai_epi16(_mm_unpackhi_epi8(a.v, a.v), 8 + N);
    return {_mm_packs_epi16(lo, hi)};
}
template <int N> U8 shrU8(U8 a) { return {_mm_and_si128(_mm_srli_epi16(a.v, N), _mm_set1_epi8(static_cast<char>(0xff >> N)))}; }
inline U8 diff(U8 a, U8 b) { return {_mm_or_si128(_mm_subs_epu8(a.v, b.v), _mm_subs_epu8(b.v, a.v))}; }
inline U8 max8(U8 a, U8 b) { return {_mm_max_epu8(a.v, b.v)}; }
inline U8 atMost(U8 a, U8 b) { return {_mm_cmpeq_epi8(_mm_subs_epu8(a.v, b.v), _mm_setzero_si128())}; }
inline U8 operator&(U8 a, U8 b) { return {_mm_and_si128(a.v, b.v)}; }
inline U8 operator|(U8 a, U8 b) { return {_mm_or_si128(a.v, b.v)}; }
inline U8 operator^(U8 a, U8 b) { return {_mm_xor_si128(a.v, b.v)}; }
inline U8 andNot(U8 a, U8 b) { return {_mm_andnot_si128(b.v, a.v)}; }
inline bool any(U8 a) { return _mm_movemask_epi8(_mm_cmpeq_epi8(a.v, _mm_setzero_si128())) != 0xffff; }
inline U8 zipLo(U8 a, U8 b) { return {_mm_unpacklo_epi8(a.v, b.v)}; }
inline U8 zipHi(U8 a, U8 b) { return {_mm_unpackhi_epi8(a.v, b.v)}; }
inline U8 zipLo16(U8 a, U8 b) { return {_mm_unpacklo_epi16(a.v, b.v)}; }
inline U8 zipHi16(U8 a, U8 b) { return {_mm_unpackhi_epi16(a.v, b.v)}; }
inline U8 zipLo32(U8 a, U8 b) { return {_mm_unpacklo_epi32(a.v, b.v)}; }
inline U8 zipHi32(U8 a, U8 b) { return {_mm_unpackhi_epi32(a.v, b.v)}; }
inline U8 zipLo64(U8 a, U8 b) { return {_mm_unpacklo_epi64(a.v, b.v)}; }
inline U8 zipHi64(U8 a, U8 b) { return {_mm_unpackhi_epi64(a.v, b.v)}; }

inline S16 load(const int16_t* p) { return {_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))}; }
inline S16 loadHalf(const int16_t* p) { return {_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))}; }
inline void store(int16_t* p, S16 a) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), a.v); }
inline S16 all16(int16_t x) { return {_mm_set1_epi16(x)}; }
inline S16 widenLo(U8 a) { return {_mm_unpacklo_epi8(a.v, _mm_setzero_si128())}; }
inline S16 widenHi(U8 a) { return {_mm_unpackhi_epi8(a.v, _mm_setzero_si128())}; }
inline S16 widenLoS8(U8 a) { return {_mm_srai_epi16(_mm_unpacklo_epi8(a.v, a.v), 8)}; }
inline S16 widenHiS8(U8 a) { return {_mm_srai_epi16(_mm_unpackhi_epi8(a.v, a.v), 8)}; }
inline U8 narrow(S16 a, S16 b) { return {_mm_packus_epi16(a.v, b.v)}; }
inline U8 narrowS8(S16 a, S16 b) { return {_mm_packs_epi16(a.v, b.v)}; }
inline S16 operator+(S16 a, S16 b) { return {_mm_add_epi16(a.v, b.v)}; }
inline S16 operator-(S16 a, S16 b) { return {_mm_sub_epi16(a.v, b.v)}; }
inline S16 operator*(S16 a, S16 b) { return {_mm_mullo_epi16(a.v, b.v)}; }
inline S16 operator|(S16 a, S16 b) { return {_mm_or_si128(a.v, b.v)}; }
inline S16 subSatU16(S16 a, S16 b) { return {_mm_subs_epu16(a.v, b.v)}; }
template <int N> S16 shl(S16 a) { return {_mm_slli_epi16(a.v, N)}; }
template <int N> S16 shr(S16 a) { return {_mm_srai_epi16(a.v, N)}; }
template <int N> S16 shrU(S16 a) { return {_mm_srli_epi16(a.v, N)}; }
inline S16 mulHi(S16 a, S16 b) { return {_mm_mulhi_epi16(a.v, b.v)}; }
inline S16 mulHiU(S16 a, uint16_t b) { return {_mm_mulhi_epu16(a.v, _mm_set1_epi16(static_cast<short>(b)))}; }
inline S16 zipLo(S16 a, S16 b) { return {_mm_unpacklo_epi16(a.v, b.v)}; }
inline S16 zipHi(S16 a, S16 b) { return {_mm_unpackhi_epi16(a.v, b.v)}; }
inline S16 zipLo32(S16 a, S16 b) { return {_mm_unpacklo_epi32(a.v, b.v)}; }
inline S16 zipHi32(S16 a, S16 b) { return {_mm_unpackhi_epi32(a.v, b.v)}; }
inline S16 zipLo64(S16 a, S16 b) { return {_mm_unpacklo_epi64(a.v, b.v)}; }
inline S16 zipHi64(S16 a, S16 b) { return {_mm_unpackhi_epi64(a.v, b.v)}; }
inline bool any(S16 a) { return _mm_movemask_epi8(_mm_cmpeq_epi8(a.v, _mm_setzero_si128())) != 0xffff; }

inline S32 all32(int32_t x) { return {_mm_set1_epi32(x)}; }
inline S32 operator+(S32 a, S32 b) { return {_mm_add_epi32(a.v, b.v)}; }
inline S32 operator-(S32 a, S32 b) { return {_mm_sub_epi32(a.v, b.v)}; }
template <int N> S32 shr(S32 a) { return {_mm_srai_epi32(a.v, N)}; }
inline __m128i pairOf(int16_t x, int16_t y) { return _mm_set1_epi32(static_cast<int>(static_cast<uint32_t>(static_cast<uint16_t>(y)) << 16 | static_cast<uint16_t>(x))); }
inline S32 mulAddLo(S16 a, int16_t x, S16 b, int16_t y) { return {_mm_madd_epi16(_mm_unpacklo_epi16(a.v, b.v), pairOf(x, y))}; }
inline S32 mulAddHi(S16 a, int16_t x, S16 b, int16_t y) { return {_mm_madd_epi16(_mm_unpackhi_epi16(a.v, b.v), pairOf(x, y))}; }
template <int N> S32 widenShlLo(S16 a) { return {_mm_srai_epi32(_mm_unpacklo_epi16(_mm_setzero_si128(), a.v), 16 - N)}; }
template <int N> S32 widenShlHi(S16 a) { return {_mm_srai_epi32(_mm_unpackhi_epi16(_mm_setzero_si128(), a.v), 16 - N)}; }
inline S16 narrow(S32 a, S32 b) { return {_mm_packs_epi32(a.v, b.v)}; }

#else

// Plain C: what the others are held to.
struct U8 { uint8_t v[16]; };
struct S16 { int16_t v[8]; };
struct S32 { int32_t v[4]; };
template <class F> U8 make8(F f) { U8 r; for (int i = 0; i < 16; ++i) r.v[i] = static_cast<uint8_t>(f(i)); return r; }
template <class F> S16 make16(F f) { S16 r; for (int i = 0; i < 8; ++i) r.v[i] = static_cast<int16_t>(f(i)); return r; }
template <class F> S32 make32(F f) { S32 r; for (int i = 0; i < 4; ++i) r.v[i] = static_cast<int32_t>(f(i)); return r; }
inline int s8(uint8_t x) { return static_cast<int8_t>(x); }
inline int u16(int16_t x) { return static_cast<uint16_t>(x); }
inline int within(int x, int lo, int hi) { return x < lo ? lo : x > hi ? hi : x; }

inline U8 load(const uint8_t* p) { U8 r; std::memcpy(r.v, p, 16); return r; }
inline U8 loadHalf(const uint8_t* p) { U8 r{}; std::memcpy(r.v, p, 8); return r; }
inline U8 loadQuarter(const uint8_t* p) { U8 r{}; std::memcpy(r.v, p, 4); return r; }
inline void store(uint8_t* p, U8 a) { std::memcpy(p, a.v, 16); }
inline void storeHalf(uint8_t* p, U8 a) { std::memcpy(p, a.v, 8); }
inline void storeQuarter(uint8_t* p, U8 a) { std::memcpy(p, a.v, 4); }
inline U8 all8(uint8_t x) { return make8([&](int) { return x; }); }
inline U8 add8(U8 a, U8 b) { return make8([&](int i) { return a.v[i] + b.v[i]; }); }
inline U8 sub8(U8 a, U8 b) { return make8([&](int i) { return a.v[i] - b.v[i]; }); }
inline U8 addSat(U8 a, U8 b) { return make8([&](int i) { return within(a.v[i] + b.v[i], 0, 255); }); }
inline U8 subSat(U8 a, U8 b) { return make8([&](int i) { return within(a.v[i] - b.v[i], 0, 255); }); }
inline U8 addSatS8(U8 a, U8 b) { return make8([&](int i) { return within(s8(a.v[i]) + s8(b.v[i]), -128, 127); }); }
inline U8 subSatS8(U8 a, U8 b) { return make8([&](int i) { return within(s8(a.v[i]) - s8(b.v[i]), -128, 127); }); }
template <int N> U8 shrS8(U8 a) { return make8([&](int i) { return s8(a.v[i]) >> N; }); }
template <int N> U8 shrU8(U8 a) { return make8([&](int i) { return a.v[i] >> N; }); }
inline U8 diff(U8 a, U8 b) { return make8([&](int i) { return a.v[i] > b.v[i] ? a.v[i] - b.v[i] : b.v[i] - a.v[i]; }); }
inline U8 max8(U8 a, U8 b) { return make8([&](int i) { return a.v[i] > b.v[i] ? a.v[i] : b.v[i]; }); }
inline U8 atMost(U8 a, U8 b) { return make8([&](int i) { return a.v[i] <= b.v[i] ? 255 : 0; }); }
inline U8 operator&(U8 a, U8 b) { return make8([&](int i) { return a.v[i] & b.v[i]; }); }
inline U8 operator|(U8 a, U8 b) { return make8([&](int i) { return a.v[i] | b.v[i]; }); }
inline U8 operator^(U8 a, U8 b) { return make8([&](int i) { return a.v[i] ^ b.v[i]; }); }
inline U8 andNot(U8 a, U8 b) { return make8([&](int i) { return a.v[i] & ~b.v[i]; }); }
inline bool any(U8 a) { for (uint8_t x : a.v) if (x) return true; return false; }
/// Lanes of N bytes, a's and b's by turns, from the low (high) half of each.
template <int N, class V> V zipOf(const V& a, const V& b, int from) {
    V r;
    for (int i = 0; i < 8 / N; ++i) {
        std::memcpy(reinterpret_cast<char*>(r.v) + 2 * i * N, reinterpret_cast<const char*>(a.v) + from + i * N, N);
        std::memcpy(reinterpret_cast<char*>(r.v) + (2 * i + 1) * N, reinterpret_cast<const char*>(b.v) + from + i * N, N);
    }
    return r;
}
inline U8 zipLo(U8 a, U8 b) { return zipOf<1>(a, b, 0); }
inline U8 zipHi(U8 a, U8 b) { return zipOf<1>(a, b, 8); }
inline U8 zipLo16(U8 a, U8 b) { return zipOf<2>(a, b, 0); }
inline U8 zipHi16(U8 a, U8 b) { return zipOf<2>(a, b, 8); }
inline U8 zipLo32(U8 a, U8 b) { return zipOf<4>(a, b, 0); }
inline U8 zipHi32(U8 a, U8 b) { return zipOf<4>(a, b, 8); }
inline U8 zipLo64(U8 a, U8 b) { return zipOf<8>(a, b, 0); }
inline U8 zipHi64(U8 a, U8 b) { return zipOf<8>(a, b, 8); }

inline S16 load(const int16_t* p) { S16 r; std::memcpy(r.v, p, 16); return r; }
inline S16 loadHalf(const int16_t* p) { S16 r{}; std::memcpy(r.v, p, 8); return r; }
inline void store(int16_t* p, S16 a) { std::memcpy(p, a.v, 16); }
inline S16 all16(int16_t x) { return make16([&](int) { return x; }); }
inline S16 widenLo(U8 a) { return make16([&](int i) { return a.v[i]; }); }
inline S16 widenHi(U8 a) { return make16([&](int i) { return a.v[i + 8]; }); }
inline S16 widenLoS8(U8 a) { return make16([&](int i) { return s8(a.v[i]); }); }
inline S16 widenHiS8(U8 a) { return make16([&](int i) { return s8(a.v[i + 8]); }); }
inline U8 narrow(S16 a, S16 b) { return make8([&](int i) { return within(i < 8 ? a.v[i] : b.v[i - 8], 0, 255); }); }
inline U8 narrowS8(S16 a, S16 b) { return make8([&](int i) { return within(i < 8 ? a.v[i] : b.v[i - 8], -128, 127); }); }
inline S16 operator+(S16 a, S16 b) { return make16([&](int i) { return a.v[i] + b.v[i]; }); }
inline S16 operator-(S16 a, S16 b) { return make16([&](int i) { return a.v[i] - b.v[i]; }); }
inline S16 operator*(S16 a, S16 b) { return make16([&](int i) { return a.v[i] * b.v[i]; }); }
inline S16 operator|(S16 a, S16 b) { return make16([&](int i) { return a.v[i] | b.v[i]; }); }
inline S16 subSatU16(S16 a, S16 b) { return make16([&](int i) { return within(u16(a.v[i]) - u16(b.v[i]), 0, 65535); }); }
template <int N> S16 shl(S16 a) { return make16([&](int i) { return u16(a.v[i]) << N; }); }
template <int N> S16 shr(S16 a) { return make16([&](int i) { return a.v[i] >> N; }); }
template <int N> S16 shrU(S16 a) { return make16([&](int i) { return u16(a.v[i]) >> N; }); }
inline S16 mulHi(S16 a, S16 b) { return make16([&](int i) { return a.v[i] * b.v[i] >> 16; }); }
inline S16 mulHiU(S16 a, uint16_t b) { return make16([&](int i) { return static_cast<uint32_t>(u16(a.v[i])) * b >> 16; }); }
inline S16 zipLo(S16 a, S16 b) { return zipOf<2>(a, b, 0); }
inline S16 zipHi(S16 a, S16 b) { return zipOf<2>(a, b, 8); }
inline S16 zipLo32(S16 a, S16 b) { return zipOf<4>(a, b, 0); }
inline S16 zipHi32(S16 a, S16 b) { return zipOf<4>(a, b, 8); }
inline S16 zipLo64(S16 a, S16 b) { return zipOf<8>(a, b, 0); }
inline S16 zipHi64(S16 a, S16 b) { return zipOf<8>(a, b, 8); }
inline bool any(S16 a) { for (int16_t x : a.v) if (x) return true; return false; }

inline S32 all32(int32_t x) { return make32([&](int) { return x; }); }
inline S32 operator+(S32 a, S32 b) { return make32([&](int i) { return static_cast<uint32_t>(a.v[i]) + static_cast<uint32_t>(b.v[i]); }); }
inline S32 operator-(S32 a, S32 b) { return make32([&](int i) { return static_cast<uint32_t>(a.v[i]) - static_cast<uint32_t>(b.v[i]); }); }
template <int N> S32 shr(S32 a) { return make32([&](int i) { return a.v[i] >> N; }); }
inline S32 mulAddLo(S16 a, int16_t x, S16 b, int16_t y) { return make32([&](int i) { return static_cast<uint32_t>(a.v[i] * x) + static_cast<uint32_t>(b.v[i] * y); }); }
inline S32 mulAddHi(S16 a, int16_t x, S16 b, int16_t y) { return make32([&](int i) { return static_cast<uint32_t>(a.v[i + 4] * x) + static_cast<uint32_t>(b.v[i + 4] * y); }); }
template <int N> S32 widenShlLo(S16 a) { return make32([&](int i) { return a.v[i] * (1 << N); }); }
template <int N> S32 widenShlHi(S16 a) { return make32([&](int i) { return a.v[i + 4] * (1 << N); }); }
inline S16 narrow(S32 a, S32 b) { return make16([&](int i) { return within(i < 4 ? a.v[i] : b.v[i - 4], -32768, 32767); }); }

#endif

inline U8 invert(U8 a) { return a ^ all8(255); }

} // namespace broimage::simd
