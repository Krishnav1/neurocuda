"""
Packaging and import tests.

- Importing neurocuda must not change sys.path or claim the generic top-level
  module name ``models`` (earlier versions did both).
- Every third-party package imported at module level inside neurocuda/ must be a
  declared core dependency (earlier versions imported snntorch without declaring it).
"""
import ast
import os
import subprocess
import sys
import textwrap
from importlib import metadata
from pathlib import Path

import pytest

import neurocuda

PKG_DIR = Path(neurocuda.__file__).resolve().parent


def _run_python(code, cwd, isolated=True):
    cmd = [sys.executable] + (["-I"] if isolated else []) + ["-c", textwrap.dedent(code)]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=300)


def test_import_from_outside_repository_has_no_global_side_effects(tmp_path):
    proc = _run_python(
        """
        import sys
        before = list(sys.path)
        import neurocuda
        assert sys.path == before, "import neurocuda modified sys.path"
        assert "models" not in sys.modules, "import neurocuda imported a top-level 'models' module"
        print(neurocuda.__file__)
        """,
        cwd=tmp_path,
    )
    assert proc.returncode == 0, proc.stderr


def test_user_models_module_is_not_shadowed(tmp_path):
    (tmp_path / "models.py").write_text("USER_MODELS = True\n")
    proc = _run_python(
        """
        import neurocuda
        import models
        assert getattr(models, "USER_MODELS", False), models.__file__
        """,
        cwd=tmp_path,
        isolated=False,  # cwd on sys.path, like a user's project
    )
    assert proc.returncode == 0, proc.stderr


def _module_level_third_party_imports():
    stdlib = set(sys.stdlib_module_names)
    found = {}
    for path in PKG_DIR.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:  # module level only; try/except-guarded imports are optional deps
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            for name in names:
                root = name.split(".")[0]
                if root not in stdlib and root != "neurocuda":
                    found.setdefault(root, []).append(f"{path.relative_to(PKG_DIR.parent)}:{node.lineno}")
    return found


def _declared_core_requirements():
    try:
        reqs = metadata.requires("neurocuda") or []
    except metadata.PackageNotFoundError:
        pytest.skip("neurocuda is not installed (pip install -e .); distribution metadata unavailable")
    core = set()
    for req in reqs:
        if "extra ==" in req:
            continue
        name = req.split(";")[0]
        for sep in "<>=!~[ (":
            name = name.split(sep)[0]
        core.add(name.strip().lower().replace("-", "_"))
    return core


def test_module_level_imports_are_declared_core_dependencies():
    core = _declared_core_requirements()
    imports = _module_level_third_party_imports()
    undeclared = {mod: where for mod, where in imports.items() if mod.lower() not in core}
    assert not undeclared, f"imported at module level but not a core dependency: {undeclared}"
