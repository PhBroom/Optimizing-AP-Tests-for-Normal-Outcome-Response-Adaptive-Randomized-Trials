"""Matched-budget optimizer adapters for the pointwise AP objective."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable

import numpy as np
from bayes_opt import BayesianOptimization
from bayes_opt.acquisition import UpperConfidenceBound
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from scipy.stats.qmc import LatinHypercube

from workflow import Budget


Evaluation = dict[str, Any]
EvaluateFn = Callable[[np.ndarray, int, str], Evaluation]


def run_optimizer(
    method: str,
    budget: Budget,
    evaluate: EvaluateFn,
    *,
    algorithm_seed: int,
    gp_kappa: float = 2.576,
) -> list[Evaluation]:
    records: list[Evaluation] = []

    def take(point: Any, phase: str) -> Evaluation:
        unit = np.clip(np.asarray(point, dtype=float), 0.0, 1.0)
        record = evaluate(unit, len(records) + 1, phase)
        records.append(record)
        return record

    if method == "random_search":
        rng = np.random.default_rng(algorithm_seed)
        for index in range(budget.total_evals):
            phase = "initial" if index < budget.initial_evals else "followup"
            take(rng.random(3), phase)

    elif method == "latin_hypercube":
        initial = LatinHypercube(d=3, seed=algorithm_seed).random(budget.initial_evals)
        for point in initial:
            take(point, "initial")
        if budget.followup_evals:
            follow_seed = int(np.random.default_rng(algorithm_seed).integers(1, 2**31 - 1))
            followup = LatinHypercube(d=3, seed=follow_seed).random(
                budget.followup_evals
            )
            for point in followup:
                take(point, "followup")

    elif method == "hyperopt_tpe":
        space = {
            "u_m0": hp.uniform("u_m0", 0.0, 1.0),
            "u_n": hp.uniform("u_n", 0.0, 1.0),
            "u_c": hp.uniform("u_c", 0.0, 1.0),
        }
        trials = Trials()

        def objective(point: dict[str, float]) -> dict[str, Any]:
            phase = "initial" if len(records) < budget.initial_evals else "followup"
            result = take([point["u_m0"], point["u_n"], point["u_c"]], phase)
            return {"loss": float(result["loss"]), "status": STATUS_OK}

        fmin(
            fn=objective,
            space=space,
            algo=partial(
                tpe.suggest,
                n_startup_jobs=budget.initial_evals,
                verbose=False,
            ),
            max_evals=budget.total_evals,
            trials=trials,
            rstate=np.random.default_rng(algorithm_seed),
            show_progressbar=False,
        )

    elif method == "gp_ucb":
        acquisition = UpperConfidenceBound(
            kappa=float(gp_kappa), random_state=int(algorithm_seed)
        )

        def objective(u_m0: float, u_n: float, u_c: float) -> float:
            phase = "initial" if len(records) < budget.initial_evals else "followup"
            result = take([u_m0, u_n, u_c], phase)
            return float(result["target"])

        optimizer = BayesianOptimization(
            f=objective,
            pbounds={"u_m0": (0.0, 1.0), "u_n": (0.0, 1.0), "u_c": (0.0, 1.0)},
            acquisition_function=acquisition,
            random_state=int(algorithm_seed),
            allow_duplicate_points=True,
            verbose=0,
        )
        optimizer.maximize(
            init_points=budget.initial_evals,
            n_iter=budget.followup_evals,
        )

    else:
        raise ValueError(f"unsupported method: {method}")

    if len(records) != budget.total_evals:
        raise RuntimeError(
            f"{method} completed {len(records)} evaluations; "
            f"expected {budget.total_evals}"
        )
    return records


def select_candidate(records: list[Evaluation]) -> tuple[Evaluation | None, bool]:
    valid = [record for record in records if not record.get("crashed", False)]
    if not valid:
        return None, False
    feasible = [record for record in valid if bool(record["feasible"])]
    if feasible:
        return max(feasible, key=lambda record: float(record["p_star"])), True
    return max(
        valid,
        key=lambda record: (float(record["power"]), float(record["p_star"])),
    ), False
