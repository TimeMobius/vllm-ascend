add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        rwkv7_alt_recurrent_def.cpp
    )
endif()

# 310P's scalar kernel needs manual synchronisation (with auto-sync on the built
# kernel could not be initialised at runtime), while 910B relies on the compiler
# inserting those barriers, so the switch is chosen per SoC and the common options
# are repeated in both branches: add_ops_compile_options replaces, it does not append.
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend310p")
    add_ops_compile_options(
        OP_NAME RWKV7AltRecurrent
        OPTIONS
            --cce-auto-sync=off
            -Wno-deprecated-declarations
            -Werror
    )
else()
    add_ops_compile_options(
        OP_NAME RWKV7AltRecurrent
        OPTIONS
            --cce-auto-sync=on
            -Wno-deprecated-declarations
            -Werror
    )
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE rwkv7_alt_recurrent ACLNNTYPE aclnn_exclude)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
endif()