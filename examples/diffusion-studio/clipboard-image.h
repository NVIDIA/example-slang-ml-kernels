// Copyright 2026 NVIDIA CORPORATION & AFFILIATES
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

// Check if the system clipboard contains an image (lightweight, no data read).
// Only implemented on Windows. Returns false on other platforms.
bool hasClipboardImage();

// Read an image from the system clipboard.
// Returns true if an image was successfully read.
// rgbaOut: RGBA8 pixel data (width * height * 4 bytes)
// width/height: image dimensions
// Only implemented on Windows (CF_DIB). Returns false on other platforms.
bool readClipboardImage(std::vector<uint8_t>& rgbaOut, int& width, int& height);

// Write an RGBA8 image to the system clipboard.
// Returns true if the image was successfully placed on the clipboard.
// rgba: RGBA8 pixel data (width * height * 4 bytes)
// width/height: image dimensions
// Only implemented on Windows (CF_DIB). Returns false on other platforms.
bool writeClipboardImage(const uint8_t* rgba, int width, int height);
