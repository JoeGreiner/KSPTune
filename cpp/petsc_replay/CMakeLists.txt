add_executable(ksptune-petsc-replay petsc_replay.cpp replay_cache.cpp)
target_compile_features(ksptune-petsc-replay PRIVATE cxx_std_17)
ksptune_use_petsc(ksptune-petsc-replay PRIVATE)
target_link_libraries(ksptune-petsc-replay PRIVATE ksptune-json ksptune-snapshot-io)

install(TARGETS ksptune-petsc-replay RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  find_package(Python3 3.10 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME ksptune-true-residual
      COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${PROJECT_SOURCE_DIR}/src"
        ${Python3_EXECUTABLE} -B ${PROJECT_SOURCE_DIR}/tests/petsc_replay_check.py
        $<TARGET_FILE:ksptune-petsc-snapshot-check> $<TARGET_FILE:ksptune-petsc-replay>)
    set_tests_properties(ksptune-true-residual PROPERTIES TIMEOUT 90)
  endif()
endif()
