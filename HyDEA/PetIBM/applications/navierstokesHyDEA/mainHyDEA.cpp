/**
 * \file navierstokes/main.cpp
 * \brief Main function of the Navier-Stokes solver.
 * \copyright Copyright (c) 2016-2018, Barba group. All rights reserved.
 * \license BSD 3-Clause License.
 * \see nssolver
 * \ingroup nssolver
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
#include <nlohmann/json.hpp>   //����JSON�����Ŀ�

#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION

#include "navierstokesHyDEA.h"

/**
 * \defgroup apps Flow solvers and utilities
 * \brief Flow solvers and utilities.
 */

/**
 * \defgroup nssolver Navier-Stokes solver
 * \brief Implementation of parallel Navier-Stokes solver
 *
 * This is an example of using PetIBM to build a parallel incompressible flow
 * solver. The scheme used can be found in Perot (1993) and Chang et. al.
 * (2002). This example is a good starting point to learn how to use PetIBM to
 * build an immersed-boundary solver under Perot's framework.
 *
 * If readers are interested in using the Navier-Stokes solver instead of
 * coding, please refer to \ref md_doc_markdowns_runpetibm "Running PetIBM",
 * \ref md_doc_markdowns_examples2d "2D Examples", and
 * \ref md_doc_markdowns_examples3d "3D Examples".
 *
 * \b Reference: \n
 * \li Perot, J. B. (1993). An analysis of the fractional step method. Journal
 * of Computational Physics, 108(1), 51-58.
 * \li Chang, W., Giraldo, F., & Perot, B. (2002). Analysis of an exact
 * fractional step method. Journal of Computational Physics, 180(1), 183-199.
 *
 * \ingroup apps
 */


namespace py = pybind11;
using json = nlohmann::json;


int main(int argc, char **argv)
{
    PetscErrorCode ierr;
    YAML::Node config;
    NavierStokesSolverHyDEA solver;

    ierr = PetscInitialize(&argc, &argv, nullptr, nullptr); CHKERRQ(ierr);
    ierr = PetscLogDefaultBegin(); CHKERRQ(ierr);

    // parse configuration files; store info in YAML node
    ierr = petibm::parser::getSettings(config); CHKERRQ(ierr);

    // initialize the Navier-Stokes solver
    ierr = solver.init(PETSC_COMM_WORLD, config); CHKERRQ(ierr);
    ierr = solver.ioInitialData(); CHKERRQ(ierr);
    ierr = PetscPrintf(PETSC_COMM_WORLD,
                       "Completed initialization stage\n"); CHKERRQ(ierr);

    py::scoped_interpreter guard{}; //guard��������Python��������������guard�������ڽ�����Python�������ر�
       //json rnorm_all_results=json::array();

    // integrate the solution in time，计算核心
    while (!solver.finished())
    {
        // compute the solution at the next time step
        ierr = solver.advanceHybrid(); CHKERRQ(ierr);
        // output data to files
        ierr = solver.write(); CHKERRQ(ierr);
    }

    //ѭ�������󣬰�rnorm_list�Ľ������
    std::ofstream outfile("rnorm_output_HyDEA.json");
    outfile << rnorm_HyDEA_results.dump(4);

    //ѭ����������ͳ��ʱ���list�����json�ļ���
    std::ofstream outfile1("time_list_HyDEA.json");
    outfile1 << time_HyDEA_b.dump(4);

    //ѭ����������rArray_list�����json�ļ���
    std::ofstream outfile2("rArray_list_HyDEA.json");
    outfile2 << rArray_HyDEA_results.dump(4);


    // destroy the Navier-Stokes solver
    ierr = solver.destroy(); CHKERRQ(ierr);

    ierr = PetscFinalize(); CHKERRQ(ierr);

    return 0;
}  // main
