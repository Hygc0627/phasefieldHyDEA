/**
 * \file decoupledibpm/main.cpp
 * \brief Main function of decoupled IBPM solver (Li et. al. 2016).
 * \copyright Copyright (c) 2016-2018, Barba group. All rights reserved.
 * \license BSD 3-Clause License.
 * \see decoupledibpm
 * \ingroup decoupledibpm
 */

#include <petscsys.h>
#include <yaml-cpp/yaml.h>

#include <petibm/parser.h>

#include <Python.h>

#include <pybind11/pybind11.h>
#include <pybind11/embed.h>
#include <pybind11/numpy.h>

#include <iostream>
#include <vector>

#include <fstream>
#include <nlohmann/json.hpp>   //用于JSON操作的库

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION


#include "decoupledibpmHyDEA.h"

/**
 * \defgroup decoupledibpm Decoupled IBPM solver (Li et. al. 2016)
 * \brief Implementation of parallel decoupled IBPM solver (Li et. al. 2016).
 *
 * This is an example of using PetIBM to build a parallel incompressible flow
 * solver with the immersed-boundary method proposed by Li et. al. 2016. We name
 * this solver \a decoupled \a IBPM".
 *
 * If readers are interested in using this solver instead of coding,
 * please refer to
 * \ref md_doc_markdowns_runpetibm "Running PetIBM",
 * \ref md_doc_markdowns_examples2d "2D Examples", and
 * \ref md_doc_markdowns_examples3d "3D Examples".
 *
 * \b Reference: \n
 * \li Li, R. Y., Xie, C. M., Huang, W. X., & Xu, C. X. (2016). An efficient
 * immersed boundary projection method for flow over complex/moving boundaries.
 * Computers & Fluids, 140, 122-135.
 *
 * \see nssolver, ibpm
 * \ingroup apps
 */

namespace py = pybind11;
using json = nlohmann::json;

int main(int argc, char **argv)
{
    PetscErrorCode ierr;
    YAML::Node config;
    DecoupledIBPMSolverHyDEA solver;

    ierr = PetscInitialize(&argc, &argv, nullptr, nullptr); CHKERRQ(ierr);
    ierr = PetscLogDefaultBegin(); CHKERRQ(ierr);

    // parse configuration files; store info in YAML node
    ierr = petibm::parser::getSettings(config); CHKERRQ(ierr);

    // initialize the decoupled IBPM solver
    ierr = solver.init(PETSC_COMM_WORLD, config); CHKERRQ(ierr);
    ierr = solver.ioInitialData(); CHKERRQ(ierr);
    ierr = PetscPrintf(PETSC_COMM_WORLD,
                       "Completed initialization stage\n"); CHKERRQ(ierr);

    py::scoped_interpreter guard{}; //guard被创建后，Python解释器被启动，guard生命周期结束后，Python解释器关闭

    // integrate the solution in time
    while (!solver.finished())
    {
        // compute the solution at the next time step
        ierr = solver.advanceHybrid(); CHKERRQ(ierr);
        // output data to files
        ierr = solver.write(); CHKERRQ(ierr);
    }

    //循环结束后，把rnorm_list的结果导出
    std::ofstream outfile("rnorm_output_dipbmHyDEA.json");
    outfile << rnorm_dipbmHyDEA_results.dump(4);

    //循环结束，将统计时间的list输出到json文件中
    std::ofstream outfile1("time_list_dipbmHyDEA.json");
    outfile1 << time_dipbmHyDEA_b.dump(4);

    //循环结束，将rArray_list输出到json文件中
    std::ofstream outfile2("rArray_list_dipbmHyDEA.json");
    outfile2 << rArray_dipbmHyDEA_results.dump(4);


    // destroy the decoupled IBPM solver
    ierr = solver.destroy(); CHKERRQ(ierr);

    ierr = PetscFinalize(); CHKERRQ(ierr);

    return 0;
}  // main
