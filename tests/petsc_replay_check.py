"""CTest integration check with the real PETSc writer and replay executable."""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from ksptune.replay_results import evaluate_replay
from ksptune.snapshot_collections import create_snapshot_collection_from_directory


def check_replay(writer: str, replay: str, directory: Path) -> None:
    subprocess.run(
        [writer],
        env=dict(os.environ, KSP_EXPORT_ENABLE="1", KSPTUNE_SNAPSHOT_DIR=str(directory),
                 KSPTUNE_SNAPSHOT_SOLVES="0,2", KSPTUNE_SNAPSHOT_PREFIX="check"),
        check=True,
    )
    collection = create_snapshot_collection_from_directory(directory)
    output = directory / "result.json"

    def solve(*options: str, method: str = "gmres") -> dict:
        restart = ["-ksp_gmres_restart", "3"] if method == "gmres" else []
        subprocess.run(
            [replay, "-snapshot_collection", str(collection), "-replay_json_out", str(output),
             "-ksp_type", method, "-ksp_pc_side", "left", "-pc_type", "jacobi",
             *restart, "-ksp_norm_type", "preconditioned", *options],
            check=True,
        )
        return json.loads(output.read_text())

    # The 12-row tridiagonal fixture crosses 1e-3 at step 5, after one restart.
    before = solve("-ksp_max_it", "4", "-ksp_rtol", "1e-12")
    assert "solve_time_sec_adjusted_mean" not in before
    assert before["steps"][0]["final_true_relative_residual"] > 1e-3
    for native_rtol in ("0.9", "1e-12"):
        result = solve("-replay_true_residual", "1e-3,1e-8", "-ksp_rtol", native_rtol,
                       "-replay_repeat", "2", "-replay_warmup", "1",
                       "-replay_soft_timeout_sec", "60")
        assert len(result["steps"]) == 4
        for step in result["steps"]:
            assert step["iterations"] == 5
            assert step["final_true_residual_norm"] <= 1e-3 * step["rhs_norm"]
            assert 0 <= step["true_residual_check_time_sec"] <= step["solve_time_sec"]
            # On one rank the local subtraction is also the global maximum.
            assert math.isclose(step["solve_time_sec_adjusted"],
                                step["solve_time_sec"] - step["true_residual_check_time_sec"])
        adjusted = sum(s["solve_time_sec_adjusted"] for s in result["steps"]) / len(result["steps"])
        score = evaluate_replay({"returncode": 0, "replay_result": result},
                                true_residual=(1e-3, 1e-8), bad_cost=1e6,
                                objective_name="solve_time_sec_adjusted_mean")
        assert score.status == "success", score
        assert math.isclose(score.objective_value, adjusted)

    initial = solve("-replay_true_residual", "0,4")
    assert initial["steps"][0]["iterations"] == 0
    assert initial["steps"][0]["reason"] == "KSP_CONVERGED_ATOL"

    cg = solve("-replay_true_residual", "1e-3,1e-8", "-ksp_rtol", "0.9", method="cg")
    assert cg["converged"] and cg["steps"][0]["final_true_relative_residual"] <= 1e-3

    interrupted = solve("-replay_true_residual", "1e-3,1e-8", "-replay_soft_timeout_sec", "0")
    assert interrupted["soft_timeout_triggered"] and not interrupted["converged"]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        check_replay(sys.argv[1], sys.argv[2], Path(work))
