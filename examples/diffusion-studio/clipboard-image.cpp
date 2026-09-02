// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#include "clipboard-image.h"

#include "core/slang-platform.h"

#if SLANG_WINDOWS_FAMILY

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

bool hasClipboardImage()
{
    return IsClipboardFormatAvailable(CF_DIB) != 0;
}

bool readClipboardImage(std::vector<uint8_t>& rgbaOut, int& width, int& height)
{
    width = 0;
    height = 0;
    rgbaOut.clear();

    if (!OpenClipboard(nullptr))
        return false;

    if (!IsClipboardFormatAvailable(CF_DIB))
    {
        CloseClipboard();
        return false;
    }

    HANDLE hData = GetClipboardData(CF_DIB);
    if (!hData)
    {
        CloseClipboard();
        return false;
    }

    void* data = GlobalLock(hData);
    if (!data)
    {
        CloseClipboard();
        return false;
    }

    // Parse BITMAPINFOHEADER
    auto* bih = static_cast<BITMAPINFOHEADER*>(data);
    int w = bih->biWidth;
    int h = bih->biHeight;
    bool bottomUp = (h > 0); // Positive height = bottom-up DIB
    if (h < 0)
        h = -h;
    int bitCount = bih->biBitCount;
    DWORD compression = bih->biCompression;

    if (w <= 0 || h <= 0 || (compression != BI_RGB && compression != BI_BITFIELDS))
    {
        GlobalUnlock(hData);
        CloseClipboard();
        return false;
    }

    // Determine pixel data offset (after header + optional color masks)
    size_t headerSize = bih->biSize;
    size_t maskSize = 0;
    if (compression == BI_BITFIELDS)
        maskSize = 3 * sizeof(DWORD);
    const uint8_t* pixels = static_cast<const uint8_t*>(data) + headerSize + maskSize;

    // Row stride (rows are padded to 4-byte boundaries)
    int bytesPerPixel = bitCount / 8;
    int rowStride = ((w * bytesPerPixel + 3) / 4) * 4;

    // Only support 24-bit and 32-bit
    if (bitCount != 24 && bitCount != 32)
    {
        GlobalUnlock(hData);
        CloseClipboard();
        return false;
    }

    // Convert to RGBA8
    width = w;
    height = h;
    rgbaOut.resize((size_t)w * h * 4);

    for (int y = 0; y < h; y++)
    {
        int srcY = bottomUp ? (h - 1 - y) : y;
        const uint8_t* srcRow = pixels + (size_t)srcY * rowStride;
        uint8_t* dstRow = rgbaOut.data() + (size_t)y * w * 4;

        for (int x = 0; x < w; x++)
        {
            const uint8_t* src = srcRow + (size_t)x * bytesPerPixel;
            uint8_t* dst = dstRow + (size_t)x * 4;
            dst[0] = src[2]; // R (DIB is BGR)
            dst[1] = src[1]; // G
            dst[2] = src[0]; // B
            dst[3] = (bytesPerPixel == 4) ? src[3] : 255; // A
        }
    }

    GlobalUnlock(hData);
    CloseClipboard();
    return true;
}

bool writeClipboardImage(const uint8_t* rgba, int width, int height)
{
    if (!rgba || width <= 0 || height <= 0)
        return false;

    if (!OpenClipboard(nullptr))
        return false;

    EmptyClipboard();

    // Build a 32-bit top-down DIB (BITMAPINFOHEADER + BGRA pixels)
    int rowStride = width * 4; // 32-bit rows are already 4-byte aligned
    size_t pixelBytes = (size_t)rowStride * height;
    size_t totalSize = sizeof(BITMAPINFOHEADER) + pixelBytes;

    HGLOBAL hMem = GlobalAlloc(GMEM_MOVEABLE, totalSize);
    if (!hMem)
    {
        CloseClipboard();
        return false;
    }

    void* mem = GlobalLock(hMem);
    if (!mem)
    {
        GlobalFree(hMem);
        CloseClipboard();
        return false;
    }

    // Fill BITMAPINFOHEADER (negative height = top-down)
    auto* bih = static_cast<BITMAPINFOHEADER*>(mem);
    memset(bih, 0, sizeof(BITMAPINFOHEADER));
    bih->biSize = sizeof(BITMAPINFOHEADER);
    bih->biWidth = width;
    bih->biHeight = -height; // top-down
    bih->biPlanes = 1;
    bih->biBitCount = 32;
    bih->biCompression = BI_RGB;
    bih->biSizeImage = (DWORD)pixelBytes;

    // Convert RGBA -> BGRA
    uint8_t* dst = static_cast<uint8_t*>(mem) + sizeof(BITMAPINFOHEADER);
    for (int y = 0; y < height; y++)
    {
        const uint8_t* srcRow = rgba + (size_t)y * width * 4;
        uint8_t* dstRow = dst + (size_t)y * rowStride;
        for (int x = 0; x < width; x++)
        {
            const uint8_t* s = srcRow + (size_t)x * 4;
            uint8_t* d = dstRow + (size_t)x * 4;
            d[0] = s[2]; // B
            d[1] = s[1]; // G
            d[2] = s[0]; // R
            d[3] = s[3]; // A
        }
    }

    GlobalUnlock(hMem);
    SetClipboardData(CF_DIB, hMem);
    CloseClipboard();
    return true;
}

#else // !SLANG_WINDOWS_FAMILY

bool hasClipboardImage()
{
    return false;
}

bool readClipboardImage(std::vector<uint8_t>& rgbaOut, int& width, int& height)
{
    (void)rgbaOut;
    (void)width;
    (void)height;
    return false;
}

bool writeClipboardImage(const uint8_t* rgba, int width, int height)
{
    (void)rgba;
    (void)width;
    (void)height;
    return false;
}

#endif
