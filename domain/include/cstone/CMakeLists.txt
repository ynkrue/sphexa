add_subdirectory(cuda)
add_subdirectory(focus)
add_subdirectory(halos)
add_subdirectory(primitives)
add_subdirectory(sfc)
add_subdirectory(traversal)
add_subdirectory(tree)

if (CSTONE_WITH_CUDA OR CSTONE_WITH_HIP)
    add_library(cstone_gpu $<TARGET_OBJECTS:gather_halos_obj>
                           $<TARGET_OBJECTS:octree_obj>
                           $<TARGET_OBJECTS:primitives_gpu_obj>
                           $<TARGET_OBJECTS:sfc_obj>
                           $<TARGET_OBJECTS:traversal_obj>
                           $<TARGET_OBJECTS:source_center_gpu_obj>
                           $<TARGET_OBJECTS:gpu_utils_obj>)

    if (CSTONE_WITH_GPU_AWARE_MPI)
        target_compile_definitions(cstone_gpu INTERFACE CSTONE_HAVE_GPU_AWARE_MPI)
    endif()
    if (CSTONE_WITH_NVSHMEM)
        # code calling NVSHMEM init or device functions needs a device link with nvshmem_device,
        # so it goes into this separate library and the rest of cstone keeps whole program compilation
        add_library(cstone_nvshmem STATIC cuda/nvshmem_scope.cu)
        set_target_properties(cstone_nvshmem PROPERTIES CUDA_SEPARABLE_COMPILATION ON
                                                        CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        target_include_directories(cstone_nvshmem PRIVATE ${PROJECT_SOURCE_DIR}/include)
        target_link_libraries(cstone_nvshmem PRIVATE nvshmem::nvshmem_device MPI::MPI_CXX
                                             PUBLIC nvshmem::nvshmem_host)
        target_link_libraries(cstone_gpu INTERFACE cstone_nvshmem)
        target_compile_definitions(cstone_gpu INTERFACE CSTONE_HAVE_NVSHMEM)
    endif()
    target_include_directories(cstone_gpu INTERFACE ${PROJECT_SOURCE_DIR}/include)
endif ()
