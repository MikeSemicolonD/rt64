//
// RT64
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace RT64 {
    // Unpacks block compressed (BC) replacement textures to RGBA8 for devices that can't sample them.
    struct BCUnpack {
        // Textures bigger than this drop their largest mipmaps, as RGBA8 takes four times the memory of BC7.
        static constexpr uint32_t MaxDimension = 512;

        static bool isCompressedDDS(const uint8_t *bytes, size_t byteCount);

        // Writes an RGBA8 DDS file. Fails on truncated files and on formats other than BC1, BC2, BC3 and BC7.
        static bool unpackDDS(const uint8_t *bytes, size_t byteCount, std::vector<uint8_t> &dstBytes);

        // Writes a low mipmap cache with the BC textures as RGBA8 and the rest unchanged. Textures it can't unpack are left out. Fails on truncated files.
        static bool unpackLowMipCache(const uint8_t *bytes, size_t byteCount, std::vector<uint8_t> &dstBytes);
    };
};
