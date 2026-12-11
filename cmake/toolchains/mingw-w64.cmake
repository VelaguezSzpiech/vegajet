# SPDX-License-Identifier: AGPL-3.0-only
# VJ-216: MinGW-w64 cross-compile toolchain for the remote-node client, producing a single static
# vegajet.exe from the same tree. Used by .github/workflows/windows.yml; the local box does not ship this
# compiler (documented in docs/archive/plan/TECH_UI_WINDOWS_DOCKING.md §2.7), so nothing installs it system-wide.
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

set(VJ_MINGW_TRIPLE x86_64-w64-mingw32 CACHE STRING "MinGW-w64 target triple")
set(CMAKE_C_COMPILER "${VJ_MINGW_TRIPLE}-gcc")
set(CMAKE_CXX_COMPILER "${VJ_MINGW_TRIPLE}-g++")
set(CMAKE_RC_COMPILER "${VJ_MINGW_TRIPLE}-windres")

# Debian/Ubuntu install the target sysroot at /usr/<triple>. The compilers also embed their own search
# paths, so a different prefix still works; this only steers find_* to the Windows sysroot.
set(VJ_MINGW_ROOT "/usr/${VJ_MINGW_TRIPLE}" CACHE PATH "MinGW-w64 sysroot prefix")
if(EXISTS "${VJ_MINGW_ROOT}")
    set(CMAKE_FIND_ROOT_PATH "${VJ_MINGW_ROOT}")
endif()

set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

# Release artifact: no mingw runtime DLLs next to the .exe.
set(CMAKE_EXE_LINKER_FLAGS_INIT "-static -static-libgcc -static-libstdc++")
