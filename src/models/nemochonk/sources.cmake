# NemoChonk (nemochonk): text config, the hybrid layer pattern binding
# (docs/maintainer/nemochonk-model.md), and parameter binding (slice S7a,
# load.cpp: census + Binder references; no materialization or forward yet).
target_sources(ninfer_model_loading PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/config.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/load.cpp"
)
