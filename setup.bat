@echo off
REM Setup script for Slang Machine Learning Kernel Library
REM This script initializes the required Git submodules

echo Setting up project dependencies...

REM Check if we're in a git repository
git status >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo Error: This is not a Git repository
    echo Please make sure you're in the correct directory
    pause
    exit /b 1
)

REM Initialize and update submodules. Non-recursive on purpose: none of MLKL's
REM submodules need nested submodules, and recursing into external/slang would
REM pull Slang's bundled third-party (glslang, spirv-tools, imgui, glm, lua, ...)
REM that MLKL does not build.
echo Initializing and updating submodules...
git submodule update --init
if %ERRORLEVEL% neq 0 (
    echo Failed to update submodules
    pause
    exit /b %ERRORLEVEL%
)

REM Restrict the Slang checkout to the sources MLKL compiles (core +
REM compiler-core + public headers). Keeps the rest of the Slang tree
REM (tests/, tools/, docs/, bundled third-party) out of the working tree.
REM Submodule sparse config is not tracked by the superproject, so this must
REM run on every fresh checkout.
echo Configuring sparse checkout for external/slang...
git -C external/slang sparse-checkout set --no-cone "/include/" "/source/core/" "/source/compiler-core/"
if %ERRORLEVEL% neq 0 (
    echo Failed to configure sparse checkout for external/slang
    pause
    exit /b %ERRORLEVEL%
)

echo Setup completed successfully!
echo You can now run build.bat to build the project.
