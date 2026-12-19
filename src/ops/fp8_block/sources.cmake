target_sources(ninfer_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/fp8_blockwise.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/fp8_blockwise.cu"
)
