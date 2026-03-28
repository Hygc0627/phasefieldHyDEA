cmake_minimum_required(VERSION 3.16)
project(ding_nsch_reproduction LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(phase1_core
  src/phase1/config.cpp
  src/phase1/operators.cpp
  src/phase1/solver.cpp
  src/phase1/io.cpp
)

target_include_directories(phase1_core PRIVATE src)
target_compile_options(phase1_core PRIVATE -O2 -Wall -Wextra -Wpedantic)

add_library(phase2_core
  src/phase2/config.cpp
  src/phase2/operators.cpp
  src/phase2/solver.cpp
  src/phase2/io.cpp
)

target_include_directories(phase2_core PRIVATE src)
target_compile_options(phase2_core PRIVATE -O2 -Wall -Wextra -Wpedantic)

add_library(phase3_core
  src/phase3/config.cpp
  src/phase3/solver.cpp
  src/phase3/io.cpp
)

target_include_directories(phase3_core PRIVATE src)
target_link_libraries(phase3_core PRIVATE phase1_core phase2_core)
target_compile_options(phase3_core PRIVATE -O2 -Wall -Wextra -Wpedantic)

add_executable(ding_nsch
  src/main.cpp
  src/solver.cpp
)

target_include_directories(ding_nsch PRIVATE src)
target_compile_options(ding_nsch PRIVATE -O2 -Wall -Wextra -Wpedantic)

add_executable(run_phase1_ns
  src/app/run_phase1_ns.cpp
)
target_include_directories(run_phase1_ns PRIVATE src)
target_link_libraries(run_phase1_ns PRIVATE phase1_core)
target_compile_options(run_phase1_ns PRIVATE -O2 -Wall -Wextra -Wpedantic)

add_executable(phase1_unit_tests
  src/tests/phase1_unit_tests.cpp
)
target_include_directories(phase1_unit_tests PRIVATE src)
target_link_libraries(phase1_unit_tests PRIVATE phase1_core)
target_compile_options(phase1_unit_tests PRIVATE -O2 -Wall -Wextra -Wpedantic)

add_executable(run_phase2_ch
  src/app/run_phase2_ch.cpp
)
target_include_directories(run_phase2_ch PRIVATE src)
target_link_libraries(run_phase2_ch PRIVATE phase2_core)
target_compile_options(run_phase2_ch PRIVATE -O2 -Wall -Wextra -Wpedantic)

add_executable(phase2_unit_tests
  src/tests/phase2_unit_tests.cpp
)
target_include_directories(phase2_unit_tests PRIVATE src)
target_link_libraries(phase2_unit_tests PRIVATE phase2_core)
target_compile_options(phase2_unit_tests PRIVATE -O2 -Wall -Wextra -Wpedantic)

add_executable(run_phase3_coupled
  src/app/run_phase3_coupled.cpp
)
target_include_directories(run_phase3_coupled PRIVATE src)
target_link_libraries(run_phase3_coupled PRIVATE phase3_core)
target_compile_options(run_phase3_coupled PRIVATE -O2 -Wall -Wextra -Wpedantic)

add_executable(phase3_unit_tests
  src/tests/phase3_unit_tests.cpp
)
target_include_directories(phase3_unit_tests PRIVATE src)
target_link_libraries(phase3_unit_tests PRIVATE phase3_core)
target_compile_options(phase3_unit_tests PRIVATE -O2 -Wall -Wextra -Wpedantic)

add_executable(phase4_unit_tests
  src/tests/phase4_unit_tests.cpp
  src/solver.cpp
)
target_include_directories(phase4_unit_tests PRIVATE src)
target_compile_options(phase4_unit_tests PRIVATE -O2 -Wall -Wextra -Wpedantic)
