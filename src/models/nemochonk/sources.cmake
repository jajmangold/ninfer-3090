# NemoChonk (nemochonk): text config and the hybrid layer pattern binding
# (docs/maintainer/nemochonk-model.md), plus the MXFP4 expert-bank binding (load.cpp, #77 S4).
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
)
