add_executable(tgm_test
    main.cpp
    test_circle_contact.cpp
    test_geometry.cpp
    test_intersection.cpp
    test_mat.cpp
    test_motion.cpp
    test_scalar.cpp
    test_vec.cpp
)

target_include_directories(tgm_test SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/thirdparty")
target_link_libraries(tgm_test PRIVATE tgm::tgm)
set_target_properties(tgm_test PROPERTIES CXX_EXTENSIONS OFF)
if (MSVC)
    target_compile_options(tgm_test PRIVATE /W4)
else ()
    target_compile_options(tgm_test PRIVATE -Wall -Wextra -Wpedantic -Wshadow -Wconversion)
endif ()

add_test(NAME tgm_test COMMAND tgm_test)
