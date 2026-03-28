cmake_minimum_required(VERSION 3.20)
project(petibm-navierstokesHyDEA)

# Find python
find_package(PythonLibs 3.8 REQUIRED)

message(STATUS "PYTHON_INCLUDE_DIRS: ${PYTHON_INCLUDE_DIRS}")
message(STATUS "PYTHON_LIBRARIES: ${PYTHON_LIBRARIES}")

#Find numpy
set(NUMPY_INCLUDE_DIR "/home/xxx/lib/python3.8/site-packages/numpy/core/include")

#Find pybind11
set(pybind11_INCLUDE_DIR "/home/xxx/lib/python3.8/site-packages/pybind11/include")

#Find json
set(nlohmann_json_INCLUDE_DIRS "/usr/local/include")
#find_package(nlohmann_json REQUIRED)


#加入头文件搜索路径
include_directories(${PYTHON_INCLUDE_DIRS} ${pybind11_INCLUDE_DIRS} ${nlohmann_json_INCLUDE_DIRS})
include_directories("/usr/include")

link_directories("/home/xxx/lib/python3.8/config-3.8-x86_64-linux-gnu")

add_executable(petibm-navierstokesHyDEA navierstokesHyDEA.h navierstokesHyDEA.cpp mainHyDEA.cpp)

set_target_properties(petibm-navierstokesHyDEA PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    INSTALL_RPATH "${PETIBM_RPATH}"
)

target_compile_options(petibm-navierstokesHyDEA
    PRIVATE -Wno-deprecated-declarations
)

target_compile_definitions(petibm-navierstokesHyDEA
    PRIVATE $<$<BOOL:${PETIBM_USE_AMGX}>:HAVE_AMGX>
)

target_link_libraries(petibm-navierstokesHyDEA
    PRIVATE MPI::MPI_CXX
    PRIVATE PkgConfig::PETSC
    PRIVATE yaml-cpp
    PRIVATE petibm
    PRIVATE ${PYTHON_LIBRARIES}
)

target_link_options(petibm-navierstokesHyDEA
    PRIVATE "-Wl,--as-needed"
    PRIVATE "-Wl,--no-allow-shlib-undefined"
    PRIVATE "-Wl,--no-undefined"
)

install(
    TARGETS petibm-navierstokesHyDEA
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
