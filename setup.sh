#!/bin/bash
# Setup script for Slang Machine Learning Kernel Library
# This script initializes the required Git submodules

set -e  # Exit on any error

echo "Setting up project dependencies..."

# Check if we're in a git repository
if ! git status &>/dev/null; then
    echo "Error: This is not a Git repository"
    echo "Please make sure you're in the correct directory"
    exit 1
fi

# Initialize and update submodules. Non-recursive on purpose: none of MLKL's
# submodules need nested submodules, and recursing into external/slang would
# pull Slang's bundled third-party (glslang, spirv-tools, imgui, glm, lua, ...)
# that MLKL does not build.
echo "Initializing and updating submodules..."
git submodule update --init

# Restrict the Slang checkout to the sources MLKL compiles (core +
# compiler-core + public headers). Keeps the rest of the Slang tree
# (tests/, tools/, docs/, bundled third-party) out of the working tree.
# Submodule sparse config is not tracked by the superproject, so this must
# run on every fresh checkout.
echo "Configuring sparse checkout for external/slang..."
git -C external/slang sparse-checkout set --no-cone '/include/' '/source/core/' '/source/compiler-core/'

echo "Setup completed successfully!"
echo "You can now run build.sh to build the project."
