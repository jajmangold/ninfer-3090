find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Before any test is declared: a host-only tree builds only these.
include(cmake/HostOnlyTests.cmake)
include(cmake/NinferTests.cmake)
include(cmake/CoreTests.cmake)
include(artifact/tests.cmake)
include(cmake/RuntimeTests.cmake)
include(cmake/ProductTests.cmake)
include(cmake/BenchSupportTests.cmake)
include(models/qwen3_5/tests.cmake)
include(models/qwen4_exp/tests.cmake)
include(models/dsv4/tests.cmake)
include(models/inkling2/tests.cmake)
include(ops/tests.cmake)

ninfer_finalize_bundle(ninfer_tests)

# After every test above exists: label each one cpu or gpu (see the file for what that means).
include(cmake/TestGpuClasses.cmake)

# Standalone CUDA perf harness (not a ctest: needs an idle GPU, pin by UUID). Mirrors
# chonk's moe_relu2_perf_check.cu method for the fork's MXFP4 relu2 experts (#77 S4).
if(NOT NINFER_HOST_ONLY)
  add_executable(moe_situ_mxfp4_perf_check "${CMAKE_CURRENT_LIST_DIR}/moe_situ_mxfp4_perf_check.cu")
  ninfer_test_includes(moe_situ_mxfp4_perf_check)
  target_link_libraries(moe_situ_mxfp4_perf_check PRIVATE ninfer_ops)
endif()
