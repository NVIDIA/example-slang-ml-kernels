@echo off
REM Run all tests for Slang Machine Learning Kernel Library

set BUILD_DIR=build\Release

echo === Running unit tests ===
%BUILD_DIR%\unit-test.exe
if %ERRORLEVEL% neq 0 (
    echo unit-test FAILED with exit code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo === Running Stable Diffusion 1.5 end-to-end test ===
%BUILD_DIR%\diffusion.exe --model sd15 --test
if %ERRORLEVEL% neq 0 (
    echo Stable Diffusion test FAILED with exit code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo === Running Flux 2 end-to-end test ===
%BUILD_DIR%\diffusion.exe --model flux2 --test
if %ERRORLEVEL% neq 0 (
    echo Flux 2 test FAILED with exit code %ERRORLEVEL%
    exit /b %ERRORLEVEL%
)

echo.
echo === All tests passed! ===
