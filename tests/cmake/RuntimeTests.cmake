ninfer_add_test(ninfer_scheduler_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_scheduler.cpp"
  LIBRARIES ninfer_runtime_support)

# Host half of the numeric tripwire: record codec, naive oracle, site names, log line, throttle.
ninfer_add_test(ninfer_numeric_tripwire_host_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_numeric_tripwire.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_prefill_pacing_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_prefill_pacing.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_shared_prefix_scan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_shared_prefix_scan.cpp"
  LIBRARIES ninfer_runtime_support)

# DeepSeek-V4.1-Flash's Engine options, memory fit arithmetic and host token selection (header only).
ninfer_add_test(ninfer_dsv4_engine_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_dsv4_plan.cpp"
  LIBRARIES ninfer_runtime_support)

# Inkling-2's prefill partition: a resumed prompt runs a cold one's forward calls (header only).
ninfer_add_test(ninfer_inkling2_prefill_plan_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_inkling2_prefill_plan.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_prefill_yield_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_prefill_yield.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_engine_scheduling_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_engine_scheduling.cpp"
  LIBRARIES ninfer_runtime_support ninfer_engine ninfer::json)

ninfer_add_test(ninfer_worker_recovery_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_worker_recovery.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_context_cost_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_context_cost.cpp"
  LIBRARIES ninfer_runtime_support ninfer::json)

ninfer_add_test(ninfer_resource_manager_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_resource_manager.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_recovery_loss_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_recovery_loss.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_context_store_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_context_store.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_context_store_binding_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_context_store_binding.cpp"
  LIBRARIES ninfer_engine ninfer_core)

ninfer_add_test(ninfer_kv_capacity_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_kv_capacity.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_vcc_projector_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_vcc_projector.cpp"
  LIBRARIES ninfer_runtime_support ninfer::json)

ninfer_add_test(ninfer_summary_strategy_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_summary_strategy.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_host_cache_test SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_host_cache.cpp"
  LIBRARIES ninfer_runtime_support ninfer_engine ninfer::json)

ninfer_add_test(ninfer_sampling_defaults_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_sampling_defaults.cpp"
  LIBRARIES ninfer_engine ninfer_core)

ninfer_add_test(ninfer_effective_thinking_budget_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_effective_thinking_budget.cpp")
ninfer_add_test(ninfer_grammar_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_grammar.cpp"
  LIBRARIES ninfer_grammar)
# NemoChonk's config and hybrid layer pattern grouping; host only.
# STANDALONE: it compiles config.cpp itself, which the bundled ninfer_tests also links via the model loading.
ninfer_add_test(ninfer_nemochonk_config_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_nemochonk_config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/nemochonk/config.cpp"
  LIBRARIES ninfer_artifact)

# NemoChonk python->C++ config round-trip (slice S5, #79): the converter-emitted
# text-config fixture (tests/fixtures/nemochonk/) under parse_config; host only.
# STANDALONE like the config test above; NEEDS_SOURCE_DIR for the fixture path.
ninfer_add_test(ninfer_nemochonk_config_roundtrip_test
  STANDALONE
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_nemochonk_config_roundtrip.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/nemochonk/config.cpp"
  LIBRARIES ninfer_artifact)

# NemoChonk parameter binding (slice S7a, #79): census vs converter fixture + Binder
# bind/refusals over a fake artifact; host only. STANDALONE like the round-trip test.
ninfer_add_test(ninfer_nemochonk_load_test
  STANDALONE
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_nemochonk_load.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/nemochonk/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/nemochonk/load.cpp"
  LIBRARIES ninfer_artifact)

# NemoChonk Engine dispatch recognition (slice S7b, #79): is_nemochonk(Reader)
# + registry pair resolution over a fake artifact; host only. STANDALONE.
ninfer_add_test(ninfer_nemochonk_dispatch_test
  STANDALONE
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_nemochonk_dispatch.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/nemochonk/config.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/nemochonk/load.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/registry.cpp"
  LIBRARIES ninfer_artifact)
# NemoChonk MXFP4 expert-bank binding (slice S4, #77): one converter-fixture layer's
# mxfp4_planes_v1 banks through Reader+Binder into moe_situ_experts vs the FP64 oracle fed
# from artifact bytes. GPU (default label, so on neither the cpu nor host-only list);
# takes the fixture .ninfer entry as argv[1] and skips (77) without it, like materialization.
ninfer_add_test(ninfer_nemochonk_mxfp4_bind_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_nemochonk_mxfp4_bind.cpp"
  LIBRARIES ninfer_model_loading)
set_tests_properties(ninfer_nemochonk_mxfp4_bind_test PROPERTIES SKIP_RETURN_CODE 77)

# Inkling-2's constraint frame (models/inkling2/frontend/constraint.cpp) over the shared grammar; host only.
# STANDALONE: it compiles constraint.cpp itself, which the bundled ninfer_tests also links via the model runtime.
ninfer_add_test(ninfer_inkling2_constraint_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../runtime/test_inkling2_constraint.cpp"
          "${PROJECT_SOURCE_DIR}/src/models/inkling2/frontend/constraint.cpp"
  LIBRARIES ninfer_grammar)

# The Python oracles drive these probes by executable path, so they stay STANDALONE.
ninfer_add_test(ninfer_regex_choice_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_regex_choice.cpp"
  LIBRARIES ninfer_grammar ninfer::json)

add_test(NAME ninfer_regex_choice_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "PYTHONUTF8=1" "NINFER_REGEX_PROBE=$<TARGET_FILE:ninfer_regex_choice_test>"
    ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_regex_choice.py)

ninfer_add_test(ninfer_json_schema_test
  STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../text/test_json_schema.cpp"
  LIBRARIES ninfer_grammar ninfer::json)

add_test(NAME ninfer_json_schema_oracle_test
  COMMAND ${CMAKE_COMMAND} -E env
    "PYTHONUTF8=1" "NINFER_SCHEMA_PROBE=$<TARGET_FILE:ninfer_json_schema_test>"
    ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/text/test_json_schema.py)
