#pragma once

#include "replay_cache.hpp"
#include <cmath>

namespace ksptune {

struct true_residual_target {
  double rtol = -1.0;
  double atol = 0.0;

  bool enabled() const { return rtol >= 0.0; }

  PetscErrorCode read_options()
  {
    PetscReal values[3] = {};
    PetscInt count = 3;
    PetscBool set = PETSC_FALSE;
    PetscCall(PetscOptionsGetRealArray(nullptr, nullptr, "-replay_true_residual",
                                       values, &count, &set));
    if(!set) return 0;
    PetscCheck(count == 2 && std::isfinite(values[0]) && std::isfinite(values[1]) &&
                   values[0] >= 0 && values[1] >= 0 && (values[0] > 0 || values[1] > 0),
               PETSC_COMM_WORLD, PETSC_ERR_ARG_WRONG,
               "Expected -replay_true_residual RTOL,ATOL with finite nonnegative tolerances, at least one positive");
    rtol = values[0];
    atol = values[1];
    return 0;
  }
};

// Work vectors live for one snapshot, including its warmups and repeats.
struct true_residual_test {
  true_residual_target target;
  petsc_vector iterate, residual, projected_rhs;
  Vec effective_rhs = nullptr;
  double rhs_norm = 0.0;
  PetscInt last_iteration = -1;

  PetscErrorCode prepare(KSP ksp, Vec x, Vec b)
  {
    const MPI_Comm comm = PetscObjectComm((PetscObject)ksp);
    PetscBool gmres, cg, scaled;
    PetscCall(PetscObjectTypeCompare((PetscObject)ksp, KSPGMRES, &gmres));
    PetscCall(PetscObjectTypeCompare((PetscObject)ksp, KSPCG, &cg));
    PetscCall(KSPGetDiagonalScale(ksp, &scaled));
    PCSide side;
    PetscCall(KSPGetPCSide(ksp, &side));
    PetscCheck((gmres || cg) && side == PC_LEFT && !scaled, comm, PETSC_ERR_SUP,
               "True residual stopping requires left GMRES or CG without KSP diagonal scaling");

    PetscCall(VecDuplicate(x, iterate.ptr()));
    PetscCall(VecDuplicate(b, residual.ptr()));
    // KSPSolve projects a temporary RHS and restores b before the final check.
    Mat pmat;
    MatNullSpace transpose = nullptr;
    PetscCall(KSPGetOperators(ksp, nullptr, &pmat));
    PetscCall(MatGetTransposeNullSpace(pmat, &transpose));
    effective_rhs = b;
    if(transpose) {
      PetscCall(VecDuplicate(b, projected_rhs.ptr()));
      PetscCall(VecCopy(b, projected_rhs));
      PetscCall(MatNullSpaceRemove(transpose, projected_rhs));
      effective_rhs = projected_rhs;
    }
    return 0;
  }

  PetscErrorCode check(KSP ksp, PetscInt iteration, KSPConvergedReason* reason)
  {
    // Preserve divergence and PC failures, replace positive PETSc stops.
    if(*reason < 0) return 0;
    *reason = KSP_CONVERGED_ITERATING;
    if(iteration == last_iteration) return 0; // GMRES restarts revisit the same x.
    last_iteration = iteration;

    // Force b - A*x even for methods such as CG with a recursive residual.
    Vec r;
    PetscCall(KSPBuildResidualDefault(ksp, iterate, residual, &r));
    if(*reason < 0) return 0; // GMRES solution reconstruction can break down.
    PetscReal norm;
    PetscCall(VecNorm(r, NORM_2, &norm));
    if(PetscIsInfOrNanReal(norm)) *reason = KSP_DIVERGED_NANORINF;
    else if(norm <= target.atol) *reason = KSP_CONVERGED_ATOL;
    else if(norm <= target.rtol * rhs_norm) *reason = KSP_CONVERGED_RTOL;
    return 0;
  }
};

} // namespace ksptune
