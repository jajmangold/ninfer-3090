# NemoChonk (nemochonk): text config and the hybrid layer pattern binding
# (docs/maintainer/nemochonk-model.md). Parameter binding (load.cpp) follows
# once the converter slice lands.
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
)
