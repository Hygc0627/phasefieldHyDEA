add_executable(petibm-decoupledibpmHyDEA decoupledibpmHyDEA.h decoupledibpmHyDEA.cpp maindibpmHyDEA.cpp)

set_target_properties(petibm-decoupledibpmHyDEA PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    INSTALL_RPATH "${PETIBM_RPATH}"
)

target_compile_options(petibm-decoupledibpmHyDEA
    PRIVATE -Wno-deprecated-declarations
)

target_compile_definitions(petibm-decoupledibpmHyDEA
    PRIVATE $<$<BOOL:${PETIBM_USE_AMGX}>:HAVE_AMGX>
)

target_link_libraries(petibm-decoupledibpmHyDEA
    PRIVATE MPI::MPI_CXX
    PRIVATE PkgConfig::PETSC
    PRIVATE yaml-cpp
    PRIVATE petibm
    PRIVATE petibmapps
)

target_link_options(petibm-decoupledibpmHyDEA
    PRIVATE "-Wl,--as-needed"
    PRIVATE "-Wl,--no-allow-shlib-undefined"
    PRIVATE "-Wl,--no-undefined"
)

install(
    TARGETS petibm-decoupledibpmHyDEA
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
