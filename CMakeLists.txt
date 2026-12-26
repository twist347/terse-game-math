cmake_minimum_required(VERSION 3.23)
project(terse-game-math
        VERSION 0.2.0
        DESCRIPTION "Single-header C++23 mathematics for games and graphics"
        LANGUAGES CXX
)

if (PROJECT_IS_TOP_LEVEL)
    if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
    endif ()
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
endif ()

option(TGM_BUILD_TEST "Build TGM unit tests" ${PROJECT_IS_TOP_LEVEL})

add_library(tgm INTERFACE)
add_library(tgm::tgm ALIAS tgm)

target_compile_features(tgm INTERFACE cxx_std_23)
target_sources(tgm INTERFACE
    FILE_SET HEADERS
        BASE_DIRS include
        FILES include/tgm/tgm.h
)

if (TGM_BUILD_TEST)
    enable_testing()
    add_subdirectory(test)
endif ()
