#!/bin/bash
# Run all tests for Slang Machine Learning Kernel Library

set -e  # Exit on any error

BUILD_DIR="build"

echo "=== Running unit tests ==="
"$BUILD_DIR/unit-test"

echo ""
echo "=== Running Stable Diffusion 1.5 end-to-end test ==="
"$BUILD_DIR/diffusion" --model sd15 --test

echo ""
echo "=== Running Flux 2 end-to-end test ==="
"$BUILD_DIR/diffusion" --model flux2 --test

echo ""
echo "=== All tests passed! ==="
