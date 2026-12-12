add_op_to_compiled_list()

if (BUILD_OPEN_PROJECT)
    target_sources(op_host_aclnnExc PRIVATE
        rwkv7_alt_recurrent_def.cpp
    )
endif()

add_ops_compile_options(
    OP_NAME RWKV7AltRecurrent
    OPTIONS
        -Wno-deprecated-declarations
        -Werror
)

# 310P's scalar kernel needs manual synchronisation: with auto-sync on, the built
# kernel could not be initialised at runtime (EZ1013/EZ9999). The 910B path relies
# on the compiler inserting those barriers, so the switch stays per-SoC and 910B
# keeps the upstream setting verbatim.
if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend310p")
    add_ops_compile_options(
        OP_NAME RWKV7AltRecurrent
        OPTIONS --cce-auto-sync=off
    )
else()
    add_ops_compile_options(
        OP_NAME RWKV7AltRecurrent
        OPTIONS --cce-auto-sync=on
    )
endif()

if (NOT BUILD_OPS_RTY_KERNEL)
    add_modules_sources(OPTYPE rwkv7_alt_recurrent ACLNNTYPE aclnn_exclude)
    target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
endif()