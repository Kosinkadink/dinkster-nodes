"""Pack declarations reuse the helper library instead of forking its definitions."""

from __future__ import annotations

import ast
from pathlib import Path

from dinkster_pack_helpers import declaration_types, declarations


def test_packs_do_not_redefine_shared_declaration_helpers() -> None:
    helper_root = Path(declaration_types.__file__).parent
    shared_types = {
        ast.unparse(node.value)
        for node in ast.parse((helper_root / "declaration_types.py").read_text()).body
        if isinstance(node, ast.Assign)
    }
    shared_functions = {
        node.name
        for node in ast.parse(Path(declarations.__file__).read_text()).body
        if isinstance(node, ast.FunctionDef)
    }
    violations = []
    for path in sorted(Path("packages").glob("dinkster-nodes-*/src/**/*.py")):
        for node in ast.parse(path.read_text()).body:
            duplicate = False
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                duplicate = ast.unparse(node.value) in shared_types
            elif isinstance(node, ast.FunctionDef):
                duplicate = node.name in shared_functions or (
                    node.name == "_integer"
                    and node.returns is not None
                    and ast.unparse(node.returns) == "Input"
                )
                if path.name == "latent_model_specific.py":
                    duplicate |= node.name in {"_schema", "_image_inputs", "_runtime"}
            if duplicate:
                violations.append(f"{path}:{node.lineno}")
    assert not violations, (
        "Import declarations from dinkster_pack_helpers instead of redefining them:\n"
        + "\n".join(violations)
    )
