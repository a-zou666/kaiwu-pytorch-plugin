"""Regression tests for resource handling in the qdiffusion examples."""

import numpy  # noqa: F401
import torch  # noqa: F401

import ast
import sys
from pathlib import Path

sys.path.append(r"B:\school\huanjin\conda\Lib\site-packages")


def _function_body(source_path: Path, function_name: str) -> list[ast.stmt]:
    module = ast.parse(source_path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function_name
    )
    return function.body


def test_esm2_generation_releases_models_before_loading_the_next() -> None:
    workflow_dir = (
        Path(__file__).resolve().parents[1]
        / "example"
        / "qdiffusion"
        / "dplm"
        / "workflows"
    )
    body = _function_body(workflow_dir / "esm2_eval.py", "generate_candidate_fastas")
    baseline_release = next(
        index
        for index, statement in enumerate(body)
        if isinstance(statement, ast.Delete)
        and any(isinstance(target, ast.Name) and target.id == "baseline_generator" for target in statement.targets)
    )
    guided_build = next(
        index
        for index, statement in enumerate(body)
        if isinstance(statement, ast.Assign)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Name)
        and statement.value.func.id == "build_generator_for_eval"
        and index > baseline_release
    )
    assert baseline_release < guided_build


def test_training_releases_training_and_baseline_models_before_inference() -> None:
    workflow_dir = (
        Path(__file__).resolve().parents[1]
        / "example"
        / "qdiffusion"
        / "dplm"
        / "workflows"
    )
    body = _function_body(workflow_dir / "train.py", "main")
    training_release = next(
        index
        for index, statement in enumerate(body)
        if isinstance(statement, ast.Delete)
        and {target.id for target in statement.targets if isinstance(target, ast.Name)}
        >= {"train_generator", "train_loader", "val_loader", "optimizer", "scheduler"}
    )
    generation_builds = [
        index
        for index, statement in enumerate(body)
        if isinstance(statement, ast.Assign)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Name)
        and statement.value.func.id == "build_generator_from_config"
    ]
    assert len(generation_builds) >= 4
    assert training_release < generation_builds[2]
    baseline_release = next(
        index
        for index, statement in enumerate(body)
        if isinstance(statement, ast.Delete)
        and any(isinstance(target, ast.Name) and target.id == "baseline_generator" for target in statement.targets)
    )
    assert baseline_release < generation_builds[3]
