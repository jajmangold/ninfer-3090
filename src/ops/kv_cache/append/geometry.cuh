#pragma once

namespace ninfer::ops {

inline constexpr int kKVCacheAppendFullHeadDim = 256;

template <int KVHeadsValue, int HeadDimValue = kKVCacheAppendFullHeadDim>
struct KVCacheAppendFullGeometry {
    static_assert((KVHeadsValue == 4 || KVHeadsValue == 2) ||
                  (KVHeadsValue == 8 && HeadDimValue == 128));
    static constexpr int KVHeads = KVHeadsValue;
    static constexpr int HeadDim = HeadDimValue;
};

using KVCacheAppendD256Kv4 = KVCacheAppendFullGeometry<4>;
using KVCacheAppendD256Kv2 = KVCacheAppendFullGeometry<2>;
using KVCacheAppendD128Kv8 = KVCacheAppendFullGeometry<8, 128>; // Nanbeige (BF16 only)

} // namespace ninfer::ops
