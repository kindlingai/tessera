#include <metal_stdlib>
using namespace metal;
static inline float rf_ue4m3(uint e) {
    if (e > 0x7Eu) return 0.0f;
    uint exp = e >> 3u, man = e & 7u;
    return exp == 0u ? float(man) * 0.0009765625f : as_type<float>(((exp + 119u) << 23u) | (man << 20u));
}
static inline float rf4_code(uint c) {
    uint m = c & 7u;
    int v = int(m > 4u ? (m * 2u - 4u) : m);
    return float((c & 8u) ? -v : v);
}
static inline float rf2_code(uint c) {
    uint q = c & 3u;
    return float((int(q & 2u) - 1) * (((q ^ (q >> 1u)) & 1u) ? 1 : 4));
}
