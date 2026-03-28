add_executable(petibm-decoupledibpmICPCG decoupledibpmICPCG.h decoupledibpmICPCG.cpp maindibpmICPCG.cpp)

set_target_properties(petibm-decoupledibpmICPCG PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    INSTALL_RPATH "${PETIBM_RPATH}"
)

target_compile_options(petibm-decoupledibpmICPCG
    PRIVATE -Wno-deprecated-declarations
)

target_compile_definitions(petibm-decoupledibpmICPCG
    PRIVATE $<$<BOOL:${PETIBM_USE_AMGX}>:HAVE_AMGX>
)

target_link_libraries(petibm-decoupledibpmICPCG
    PRIVATE MPI::MPI_CXX
    PRIVATE PkgConfig::PETSC
    PRIVATE yaml-cpp
    PRIVATE petibm
    PRIVATE petibmapps
)

target_link_options(petibm-decoupledibpmICPCG
    PRIVATE "-Wl,--as-needed"
    PRIVATE "-Wl,--no-allow-shlib-undefined"
    PRIVATE "-Wl,--no-undefined"
)

install(
    TARGETS petibm-decoupledibpmICPCG
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
