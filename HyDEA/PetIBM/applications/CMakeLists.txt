cmake_minimum_required(VERSION 3.20)
project(petibmapps)

# Find python
find_package(PythonLibs 3.8 REQUIRED)

message(STATUS "PYTHON_INCLUDE_DIRS: ${PYTHON_INCLUDE_DIRS}")
message(STATUS "PYTHON_LIBRARIES: ${PYTHON_LIBRARIES}")

#Find numpy
set(NUMPY_INCLUDE_DIR "/home/xxx/mambaforge/envs/hhh/lib/python3.8/site-packages/numpy/core/include")

#Find pybind11
set(pybind11_INCLUDE_DIR "/home/xxx/mambaforge/envs/hhh/lib/python3.8/site-packages/pybind11/include")

#Find json
set(nlohmann_json_INCLUDE_DIRS "/usr/local/include")
#find_package(nlohmann_json REQUIRED)


include_directories(${PYTHON_INCLUDE_DIRS} ${pybind11_INCLUDE_DIRS} ${nlohmann_json_INCLUDE_DIRS})

link_directories("/home/xxx/mambaforge/envs/hhh/lib/python3.8/config-3.8-x86_64-linux-gnu")

# library of developing applications
add_library(petibmapps
    navierstokesHyDEA/navierstokesHyDEA.cpp
    navierstokesHyDEA/navierstokesHyDEA.h
    navierstokesICPCG/navierstokesICPCG.cpp
    navierstokesICPCG/navierstokesICPCG.h
    navierstokes/navierstokes.cpp
    navierstokes/navierstokes.h
    ibpm/ibpm.cpp
    ibpm/ibpm.h
    decoupledibpm/decoupledibpm.cpp
    decoupledibpm/decoupledibpm.h
    decoupledibpmICPCG/decoupledibpmICPCG.cpp
    decoupledibpmICPCG/decoupledibpmICPCG.h
    decoupledibpmHyDEA/decoupledibpmHyDEA.cpp
    decoupledibpmHyDEA/decoupledibpmHyDEA.h
)

set_target_properties(petibmapps PROPERTIES
    POSITION_INDEPENDENT_CODE ${BUILD_SHARED_LIBS}
    INSTALL_RPATH "${PETIBM_RPATH}"
)

target_include_directories(petibmapps
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_compile_options(petibmapps
    PRIVATE -Wno-deprecated-declarations
)

target_compile_definitions(petibmapps
    PRIVATE $<$<BOOL:${PETIBM_USE_AMGX}>:HAVE_AMGX>
)

target_link_libraries(petibmapps
    PRIVATE MPI::MPI_CXX
    PUBLIC PkgConfig::PETSC
    PUBLIC yaml-cpp
    PUBLIC petibm
    PUBLIC ${PYTHON_LIBRARIES}
)

target_link_options(petibmapps
    PRIVATE "-Wl,--as-needed"
    PRIVATE "-Wl,--no-allow-shlib-undefined"
    PRIVATE "-Wl,--no-undefined"
)

install(
    TARGETS petibmapps
    EXPORT petibmapps-target
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(
    DIRECTORY
        ${CMAKE_CURRENT_SOURCE_DIR}/navierstokesHyDEA
        ${CMAKE_CURRENT_SOURCE_DIR}/navierstokesICPCG
        ${CMAKE_CURRENT_SOURCE_DIR}/navierstokes
        ${CMAKE_CURRENT_SOURCE_DIR}/ibpm
        ${CMAKE_CURRENT_SOURCE_DIR}/decoupledibpm
        ${CMAKE_CURRENT_SOURCE_DIR}/decoupledibpmICPCG
        ${CMAKE_CURRENT_SOURCE_DIR}/decoupledibpmHyDEA

    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/petibm
    FILES_MATCHING PATTERN "*.h"
)

install(
    EXPORT petibmapps-target NAMESPACE petibm::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/petibm
)

# executables
add_subdirectory(createxdmf)
add_subdirectory(writemesh)
add_subdirectory(vorticity)
add_subdirectory(navierstokesICPCG)
add_subdirectory(navierstokesHyDEA)
add_subdirectory(navierstokes)
add_subdirectory(ibpm)
add_subdirectory(decoupledibpm)
add_subdirectory(decoupledibpmICPCG)
add_subdirectory(decoupledibpmHyDEA)


