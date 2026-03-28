/**
 * \file decoupledibpm.h
 * \brief Definition of the class \c DecoupledIBPMSolver.
 * \copyright Copyright (c) 2016-2018, Barba group. All rights reserved.
 * \license BSD 3-Clause License.
 * \see decoupledibpm
 * \ingroup decoupledibpm
 */

#pragma once

#include <petibm/bodypack.h>

#include <Python.h>

#include <pybind11/pybind11.h>
#include <pybind11/embed.h>
#include <pybind11/numpy.h>

#include "../navierstokesHyDEA/navierstokesHyDEA.h"

/**
 * \class DecoupledIBPMSolver
 * \brief Immersed-boundary method proposed by Li et. al. (2016).
 * \see decoupledibpm, NavierStokesSolver
 * \ingroup decoupledibpm
 */

namespace py = pybind11;
using json = nlohmann::json;

extern json rnorm_dipbmHyDEA_results;
extern json time_dipbmHyDEA_b;
extern json rArray_dipbmHyDEA_results;


class DecoupledIBPMSolverHyDEA : protected NavierStokesSolverHyDEA
{
public:
    /** \brief Default constructor. */
    DecoupledIBPMSolverHyDEA() = default;

    /** \brief Constructor; Initialize the decoupled IBPM solver.
     *
     * \param world [in] MPI communicator
     * \param node [in] YAML configuration settings
     */
    DecoupledIBPMSolverHyDEA(const MPI_Comm &world, const YAML::Node &node);

    /** \brief Default destructor. */
    ~DecoupledIBPMSolverHyDEA();

    /** \brief Manually destroy data. */
    PetscErrorCode destroy();

    /** \brief Initialize the decoupled IBPM solver.
     *
     * \param world [in] MPI communicator
     * \param node [in] YAML configuration settings
     */
    PetscErrorCode init(const MPI_Comm &world, const YAML::Node &node);

    using NavierStokesSolverHyDEA::ioInitialData;

    /** \brief Advance the solution by one time step. */
    PetscErrorCode advance();

    //
    PetscErrorCode advanceHybrid();

    /** \brief Write solution and solver info to files. */
    PetscErrorCode write();

    using NavierStokesSolverHyDEA::finished;

protected:
    /** \brief Pack of immersed bodies. */
    petibm::type::BodyPack bodies;

    /** \brief Linear solver for the Lagrangian forces. */
    petibm::type::LinSolver fSolver;

    /** \brief Spreading operator. */
    Mat H;

    /** \brief Regularization operator. */
    Mat E;

    /** \brief Left-hand side operator of the system for the forces. */
    Mat EBNH;

    /** \brief Projection operator for the forces. */
    Mat BNH;

    /** \brief Vector to hold the forces at time step n. */
    Vec f;

    /** \brief Force-increment vector. */
    Vec df;

    /** \brief Right-hand side of the forces system. */
    Vec rhsf;

    /** \brief Log stage for assembling the RHS of the forces system. */
    PetscLogStage stageRHSForces;

    /** \brief Log stage for solving the forces system. */
    PetscLogStage stageSolveForces;

    /** \brief Log stage for integrating the Lagrangian forces. */
    PetscLogStage stageIntegrateForces;

    /** \brief ASCII PetscViewer object to output the forces. */
    PetscViewer forcesViewer;

    /** \brief Assemble the RHS vector of the velocity system. */
    virtual PetscErrorCode assembleRHSVelocity();

    /** \brief Assemble the RHS vector of the system for the Lagrangian forces. */
    virtual PetscErrorCode assembleRHSForces();

    /** \brief Solve the system for the boundary forces. */
    virtual PetscErrorCode solveForces();

    /** \brief Update the velocity to satisfy the no-slip condition. */
    virtual PetscErrorCode applyNoSlip();

    /** \brief Update the Lagrangian forces. */
    virtual PetscErrorCode updateForces();

    /** \brief Assemble additional operators. */
    virtual PetscErrorCode createExtraOperators();

    /** \brief Create additional vectors. */
    virtual PetscErrorCode createExtraVectors();

    //
    virtual PetscErrorCode solvePoissonHybrid();

    virtual PetscErrorCode applyDivergenceFreeVelocity();

    /** \brief Write data required to restart a simulation into a HDF5 file.
     *
     * \param filePath [in] Path of the file to write in
     * \return PetscErrorCode
     */
    virtual PetscErrorCode writeRestartDataHDF5(const std::string &filePath);

    /** \brief Read data required to restart a simulation from a HDF5 file.
     *
     * \param filePath [in] Path of the file to read from
     * \return PetscErrorCode
     */
    virtual PetscErrorCode readRestartDataHDF5(const std::string &filePath);

    /** \brief Write numbers of iterations and residuals of solvers to file. */
    virtual PetscErrorCode writeLinSolversInfo();

    /** \brief Write the forces acting on the bodies into an ASCII file. */
    virtual PetscErrorCode writeForcesASCII();

};  // DecoupledIBPMSolverICPCG
