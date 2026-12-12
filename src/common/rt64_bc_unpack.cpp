//
// RT64
//

#include "rt64_bc_unpack.h"

#include <algorithm>
#include <cstring>

#include "ddspp/ddspp.h"

#include "rt64_replacement_database.h"

#define BCDEC_STATIC
#define BCDEC_IMPLEMENTATION
#include "bcdec/bcdec.h"

namespace RT64 {
    static const uint32_t CachePitchAlignment = 256;
    static const uint32_t CachePlacementAlignment = 512;

    typedef void (*BlockDecoder)(const void *, void *, int);

    static BlockDecoder blockDecoderFor(ddspp::DXGIFormat format) {
        switch (format) {
        case ddspp::BC1_TYPELESS:
        case ddspp::BC1_UNORM:
        case ddspp::BC1_UNORM_SRGB:
            return &bcdec_bc1;
        case ddspp::BC2_TYPELESS:
        case ddspp::BC2_UNORM:
        case ddspp::BC2_UNORM_SRGB:
            return &bcdec_bc2;
        case ddspp::BC3_TYPELESS:
        case ddspp::BC3_UNORM:
        case ddspp::BC3_UNORM_SRGB:
            return &bcdec_bc3;
        case ddspp::BC7_TYPELESS:
        case ddspp::BC7_UNORM:
        case ddspp::BC7_UNORM_SRGB:
            return &bcdec_bc7;
        default:
            return nullptr;
        }
    }

    static bool isBlockCompressed(ddspp::DXGIFormat format) {
        return ((format >= ddspp::BC1_TYPELESS) && (format <= ddspp::BC5_SNORM)) || ((format >= ddspp::BC6H_TYPELESS) && (format <= ddspp::BC7_UNORM_SRGB));
    }

    static size_t alignTo(size_t value, size_t alignment) {
        return ((value + alignment - 1) / alignment) * alignment;
    }

    static size_t blockSizeFor(ddspp::DXGIFormat format) {
        return ddspp::get_bits_per_pixel_or_block(format) / 8;
    }

    // Decodes one mipmap. Partial blocks on the right and bottom edges are cropped.
    static void unpackMip(BlockDecoder decoder, size_t blockSize, const uint8_t *src, size_t srcRowPitch, uint32_t width, uint32_t height, uint8_t *dst, size_t dstRowPitch) {
        uint8_t pixels[4 * 4 * 4];
        for (uint32_t y = 0; y < height; y += 4) {
            const uint32_t rows = std::min(height - y, 4U);
            for (uint32_t x = 0; x < width; x += 4) {
                const uint32_t columns = std::min(width - x, 4U);
                decoder(&src[(y / 4) * srcRowPitch + (x / 4) * blockSize], pixels, 4 * 4);
                for (uint32_t row = 0; row < rows; row++) {
                    memcpy(&dst[(y + row) * dstRowPitch + x * 4], &pixels[row * 4 * 4], columns * 4);
                }
            }
        }
    }

    static bool decodeHeader(const uint8_t *bytes, size_t byteCount, ddspp::Descriptor &descriptor) {
        // Zero padding keeps the reads in bounds for files shorter than the longest header.
        uint8_t headerBytes[ddspp::MAX_HEADER_SIZE] = {};
        memcpy(headerBytes, bytes, std::min(byteCount, sizeof(headerBytes)));
        return (ddspp::decode_header(headerBytes, descriptor) == ddspp::Success) && (descriptor.headerSize <= byteCount);
    }

    bool BCUnpack::isCompressedDDS(const uint8_t *bytes, size_t byteCount) {
        ddspp::Descriptor descriptor;
        return decodeHeader(bytes, byteCount, descriptor) && isBlockCompressed(descriptor.format);
    }

    bool BCUnpack::unpackDDS(const uint8_t *bytes, size_t byteCount, std::vector<uint8_t> &dstBytes) {
        ddspp::Descriptor descriptor;
        if (!decodeHeader(bytes, byteCount, descriptor)) {
            return false;
        }

        const BlockDecoder decoder = blockDecoderFor(descriptor.format);
        const bool validSize = (descriptor.width > 0) && (descriptor.height > 0) && (descriptor.width <= 16384) && (descriptor.height <= 16384) && (descriptor.numMips > 0) && (descriptor.numMips <= 15);
        if ((decoder == nullptr) || (descriptor.type != ddspp::Texture2D) || (descriptor.arraySize != 1) || !validSize) {
            return false;
        }

        uint32_t firstMip = 0;
        while (((firstMip + 1) < descriptor.numMips) && ((std::max(descriptor.width, descriptor.height) >> firstMip) > MaxDimension)) {
            firstMip++;
        }

        const uint32_t dstWidth = std::max(descriptor.width >> firstMip, 1U);
        const uint32_t dstHeight = std::max(descriptor.height >> firstMip, 1U);
        const uint32_t dstMips = descriptor.numMips - firstMip;
        ddspp::Header header;
        ddspp::HeaderDXT10 headerDXT10;
        ddspp::encode_header(ddspp::R8G8B8A8_UNORM, dstWidth, dstHeight, 1, ddspp::Texture2D, dstMips, 1, header, headerDXT10);

        dstBytes.resize(ddspp::MAX_HEADER_SIZE);
        memcpy(&dstBytes[0], &ddspp::DDS_MAGIC, sizeof(ddspp::DDS_MAGIC));
        memcpy(&dstBytes[sizeof(ddspp::DDS_MAGIC)], &header, sizeof(header));
        memcpy(&dstBytes[sizeof(ddspp::DDS_MAGIC) + sizeof(header)], &headerDXT10, sizeof(headerDXT10));

        const size_t blockSize = blockSizeFor(descriptor.format);
        size_t srcOffset = descriptor.headerSize;
        for (uint32_t mip = 0; mip < descriptor.numMips; mip++) {
            const uint32_t width = std::max(descriptor.width >> mip, 1U);
            const uint32_t height = std::max(descriptor.height >> mip, 1U);
            const size_t srcRowPitch = ((width + 3) / 4) * blockSize;
            const size_t srcSize = srcRowPitch * ((height + 3) / 4);
            if ((srcOffset + srcSize) > byteCount) {
                return false;
            }

            if (mip >= firstMip) {
                const size_t dstOffset = dstBytes.size();
                dstBytes.resize(dstOffset + size_t(width) * height * 4);
                unpackMip(decoder, blockSize, &bytes[srcOffset], srcRowPitch, width, height, &dstBytes[dstOffset], size_t(width) * 4);
            }

            srcOffset += srcSize;
        }

        return true;
    }

    bool BCUnpack::unpackLowMipCache(const uint8_t *bytes, size_t byteCount, std::vector<uint8_t> &dstBytes) {
        dstBytes.clear();

        auto append = [&dstBytes](const void *data, size_t size) {
            const uint8_t *dataBytes = reinterpret_cast<const uint8_t *>(data);
            dstBytes.insert(dstBytes.end(), dataBytes, dataBytes + size);
        };

        size_t cursor = 0;
        while (cursor < byteCount) {
            ReplacementMipmapCacheHeader header;
            if ((byteCount - cursor) < sizeof(header)) {
                return false;
            }

            memcpy(&header, &bytes[cursor], sizeof(header));
            cursor += sizeof(header);

            const bool validHeader = (header.magic == ReplacementMipmapCacheHeaderMagic) && (header.version <= ReplacementMipmapCacheHeaderVersion);
            const bool validSize = (header.width > 0) && (header.height > 0) && (header.width <= 16384) && (header.height <= 16384) && (header.mipCount > 0) && (header.mipCount <= 15);
            const size_t mipTableSize = size_t(header.mipCount) * sizeof(uint32_t);
            if (!validHeader || !validSize || ((byteCount - cursor) < (mipTableSize * 2 + header.pathLength))) {
                return false;
            }

            std::vector<uint32_t> mipSizes(header.mipCount);
            std::vector<uint32_t> mipRowPitches(header.mipCount);
            memcpy(mipSizes.data(), &bytes[cursor], mipTableSize);
            memcpy(mipRowPitches.data(), &bytes[cursor + mipTableSize], mipTableSize);
            const uint8_t *path = &bytes[cursor + mipTableSize * 2];
            cursor += mipTableSize * 2 + header.pathLength;

            std::vector<size_t> mipOffsets(header.mipCount);
            for (uint32_t i = 0; i < header.mipCount; i++) {
                cursor = alignTo(cursor, CachePlacementAlignment);
                mipOffsets[i] = cursor;
                cursor += mipSizes[i];
                if (cursor > byteCount) {
                    return false;
                }
            }

            const ddspp::DXGIFormat format = ddspp::DXGIFormat(header.dxgiFormat);
            const bool compressed = isBlockCompressed(format);
            const BlockDecoder decoder = blockDecoderFor(format);
            if (compressed && (decoder == nullptr)) {
                continue;
            }

            std::vector<uint32_t> dstMipSizes = mipSizes;
            std::vector<uint32_t> dstMipRowPitches = mipRowPitches;
            if (compressed) {
                header.dxgiFormat = ddspp::R8G8B8A8_UNORM;

                for (uint32_t i = 0; i < header.mipCount; i++) {
                    const uint32_t width = std::max(header.width >> i, 1U);
                    const uint32_t height = std::max(header.height >> i, 1U);
                    dstMipRowPitches[i] = uint32_t(alignTo(size_t(width) * 4, CachePitchAlignment));
                    dstMipSizes[i] = dstMipRowPitches[i] * height;
                }
            }

            append(&header, sizeof(header));
            append(dstMipSizes.data(), mipTableSize);
            append(dstMipRowPitches.data(), mipTableSize);
            append(path, header.pathLength);

            for (uint32_t i = 0; i < header.mipCount; i++) {
                const size_t dstOffset = alignTo(dstBytes.size(), CachePlacementAlignment);
                dstBytes.resize(dstOffset + dstMipSizes[i]);

                if (!compressed) {
                    memcpy(&dstBytes[dstOffset], &bytes[mipOffsets[i]], mipSizes[i]);
                    continue;
                }

                // The cache rounds the first mipmap up to whole blocks, so a smaller one can be stored with fewer blocks than its size here suggests.
                const size_t blockSize = blockSizeFor(format);
                const uint32_t storedWidth = (mipRowPitches[i] / uint32_t(blockSize)) * 4;
                const uint32_t storedHeight = (mipRowPitches[i] > 0) ? (mipSizes[i] / mipRowPitches[i]) * 4 : 0;
                const uint32_t width = std::min(std::max(header.width >> i, 1U), storedWidth);
                const uint32_t height = std::min(std::max(header.height >> i, 1U), storedHeight);
                unpackMip(decoder, blockSize, &bytes[mipOffsets[i]], mipRowPitches[i], width, height, &dstBytes[dstOffset], dstMipRowPitches[i]);
            }
        }

        return true;
    }
};
