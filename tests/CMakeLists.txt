function(broimage_add_test name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE broimage)
    if(MSVC)
        target_compile_options(${name} PRIVATE /W4)
    else()
        target_compile_options(${name} PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME ${name} COMMAND ${name})
endfunction()

broimage_add_test(broimage_test_smoke           test_smoke.cpp)
broimage_add_test(broimage_test_decode_encode   test_decode_encode.cpp)
broimage_add_test(broimage_test_png_write       test_png_write.cpp)
target_link_libraries(broimage_test_png_write PRIVATE stb_image)
broimage_add_test(broimage_test_decode_bounded  test_decode_bounded.cpp)
broimage_add_test(broimage_test_decode_ico      test_decode_ico.cpp)
broimage_add_test(broimage_test_decode_gif      test_decode_gif.cpp)
broimage_add_test(broimage_test_decode_webp     test_decode_webp.cpp)
target_compile_definitions(broimage_test_decode_webp PRIVATE BROIMAGE_TEST_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
broimage_add_test(broimage_test_decode_jpeg     test_decode_jpeg.cpp)
target_include_directories(broimage_test_decode_jpeg PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_compile_definitions(broimage_test_decode_jpeg PRIVATE BROIMAGE_TEST_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
broimage_add_test(broimage_test_codec_registry  test_codec_registry.cpp)
broimage_add_test(broimage_test_decode_tiff     test_decode_tiff.cpp)
broimage_add_test(broimage_test_geotiff         test_geotiff.cpp)
target_link_libraries(broimage_test_geotiff PRIVATE stb_image)
broimage_add_test(broimage_test_jxl             test_jxl.cpp)
target_include_directories(broimage_test_jxl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
broimage_add_test(broimage_test_exr             test_exr.cpp)
target_include_directories(broimage_test_exr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(broimage_test_exr PRIVATE stb_image)
broimage_add_test(broimage_test_psd             test_psd.cpp)
broimage_add_test(broimage_test_formats         test_formats.cpp)
broimage_add_test(broimage_test_colour          test_colour.cpp)
broimage_add_test(broimage_test_gain_map        test_gain_map.cpp)
broimage_add_test(broimage_test_dng             test_dng.cpp)
target_include_directories(broimage_test_dng PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
broimage_add_test(broimage_test_animation       test_animation.cpp)
broimage_add_test(broimage_test_jpeg_write      test_jpeg_write.cpp)
broimage_add_test(broimage_test_png_small       test_png_small.cpp)
broimage_add_test(broimage_test_webp_lossy      test_webp_lossy.cpp)
broimage_add_test(broimage_test_optimize        test_optimize.cpp)
broimage_add_test(broimage_test_jxl_lossy       test_jxl_lossy.cpp)
broimage_add_test(broimage_test_exr_dwa         test_exr_dwa.cpp)
target_include_directories(broimage_test_exr_dwa PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(broimage_test_exr_dwa PRIVATE stb_image)
broimage_add_test(broimage_test_jxl_splines     test_jxl_splines.cpp)
target_include_directories(broimage_test_jxl_splines PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
broimage_add_test(broimage_test_exif            test_exif.cpp)
broimage_add_test(broimage_test_heif            test_heif.cpp)
broimage_add_test(broimage_test_heif_os         test_heif_os.cpp)
target_include_directories(broimage_test_heif_os PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_compile_definitions(broimage_test_heif_os PRIVATE BROIMAGE_TEST_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")
if(WIN32)
    target_link_libraries(broimage_test_heif_os PRIVATE windowscodecs ole32)
elseif(UNIX AND NOT APPLE)
    # The machine without libheif: the library name is made not to open.
    add_test(NAME broimage_test_heif_os_absent COMMAND broimage_test_heif_os --expect-absent)
    set_tests_properties(broimage_test_heif_os_absent PROPERTIES ENVIRONMENT "BROIMAGE_LIBHEIF=libheif-absent.so.0")
endif()
broimage_add_test(broimage_test_png_text        test_png_text.cpp)
broimage_add_test(broimage_test_color           test_color.cpp)
broimage_add_test(broimage_test_geometric       test_geometric.cpp)
broimage_add_test(broimage_test_align           test_align.cpp)
broimage_add_test(broimage_test_sharpness       test_sharpness.cpp)
broimage_add_test(broimage_test_compare         test_compare.cpp)
broimage_add_test(broimage_test_motion          test_motion.cpp)
broimage_add_test(broimage_test_alpha           test_alpha.cpp)
broimage_add_test(broimage_test_normalize       test_normalize.cpp)
broimage_add_test(broimage_test_preproc         test_preproc.cpp)
broimage_add_test(broimage_test_kernels         test_kernels.cpp)
broimage_add_test(broimage_test_tiling          test_tiling.cpp)
broimage_add_test(broimage_test_decode_scaled   test_decode_scaled.cpp)
target_link_libraries(broimage_test_decode_scaled PRIVATE stb_image)

# Not a test: it times decodes of the photos it is pointed at.
add_executable(broimage_bench_jpeg bench_jpeg.cpp)
target_link_libraries(broimage_bench_jpeg PRIVATE broimage stb_image)

add_executable(broimage_compare_files compare_files.cpp)
target_link_libraries(broimage_compare_files PRIVATE broimage)

if(TARGET basisu_transcoder)
    broimage_add_test(broimage_test_ktx2        test_ktx2.cpp)
endif()
if(BROIMAGE_WITH_TENSOR)
    broimage_add_test(broimage_test_tensor_adapter  test_tensor_adapter.cpp)
endif()
if(BROIMAGE_WITH_JIT AND TARGET brass)
    broimage_add_test(test_image_jit test_image_jit.cpp)
    broimage_add_test(broimage_test_mir_image_kernels test_mir_image_kernels.cpp)
endif()
if(BROIMAGE_HAS_BROKERNEL)
    broimage_add_test(broimage_test_kernel_filter test_kernel_filter.cpp)
endif()

if(BROIMAGE_ENABLE_API)
    add_executable(broimage_test_api
        test_image_api.cpp
        test_image_api_restored.cpp
        test_image_api_ops.cpp
        test_image_api_paths.cpp
        test_image_api_frames.cpp
        test_image_api_formats.cpp
        test_image_api_small.cpp
        test_image_api_gate.cpp)
    target_include_directories(broimage_test_api PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../src/api
    )
    target_link_libraries(broimage_test_api PRIVATE
        broimage_api
        bronze_runtime_shared
    )
    if(MSVC)
        target_compile_options(broimage_test_api PRIVATE /W4)
    else()
        target_compile_options(broimage_test_api PRIVATE -Wall -Wextra)
    endif()
    # bronze's shared runtime is built into BRONZE_SHARED_RUNTIME_DIR, not
    # beside this executable, and the PE loader only looks beside the .exe
    # (0xc0000135 + a modal "dll was not found" otherwise). Stage it next to
    # the test as a post-build step and put both dirs on ctest's PATH.
    if(WIN32)
        add_custom_command(TARGET broimage_test_api POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broimage_test_api>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_LINKER_FILE:bronze_runtime_shared>
                $<TARGET_FILE_DIR:broimage_test_api>
        )
    endif()
    # It runs JavaScript, which brass compiles to machine code for the target;
    # on one brass has no code generator for (BRASS_HOST_BACKEND, decided in
    # brass's CMakeLists; x86_64 and AArch64 have one) that code cannot run. The
    # executable still builds there, which is the check that the embed links;
    # the test is not registered rather than registered to bus-error.
    if(NOT BRASS_HOST_BACKEND)
        message(STATUS "broimage: broimage_test_api not registered (brass has no code generator for this target)")
    else()
        add_test(NAME broimage_test_api COMMAND broimage_test_api)
        # The same run under bronze's GC-stress oracle: collect on every
        # allocation and poison from-space, so a native that holds a typed
        # array's data pointer (or any raw Value) across an allocating embed
        # call reads poison instead of passing by luck.
        add_test(NAME broimage_test_api_gc_stress COMMAND broimage_test_api)
        set_tests_properties(broimage_test_api_gc_stress PROPERTIES
            ENVIRONMENT "BRONZE_GC_STRESS=1;BRONZE_GC_POISON=1")
        if(WIN32)
            set_tests_properties(broimage_test_api PROPERTIES
                ENVIRONMENT "PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:broimage_test_api>;$ENV{PATH}")
            set_property(TEST broimage_test_api_gc_stress APPEND PROPERTY
                ENVIRONMENT "PATH=$<TARGET_FILE_DIR:bronze_runtime_shared>;$<TARGET_FILE_DIR:broimage_test_api>;$ENV{PATH}")
        endif()
    endif()
endif()
