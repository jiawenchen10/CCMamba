"""Simplicial2Cell liftings with automated exports."""

import inspect
from importlib import util
from pathlib import Path
from typing import Any

from .base import Simplicial2CellLifting


class ModuleExportsManager:
    """Manages automatic discovery and registration of Simplicial2Cell liftings."""

    @classmethod
    def discover_liftings(cls, package_path: str) -> dict[str, type]:
        """Dynamically discover all Simplicial2Cell lifting classes."""
        liftings = {}
        package_dir = Path(package_path).parent
        for file_path in package_dir.glob("*.py"):
            if file_path.stem == "__init__":
                continue
            module_name = f"{Path(package_path).stem}.{file_path.stem}"
            spec = util.spec_from_file_location(module_name, file_path)
            if spec and spec.loader:
                module = util.module_from_spec(spec)
                spec.loader.exec_module(module)
                new_liftings = {
                    name: obj
                    for name, obj in inspect.getmembers(module)
                    if (
                        inspect.isclass(obj)
                        and obj.__module__ == module.__name__
                        and not name.startswith("_")
                        and issubclass(obj, Simplicial2CellLifting)
                        and obj != Simplicial2CellLifting
                    )
                }
                liftings.update(new_liftings)
        return liftings


manager = ModuleExportsManager()
SIMPLICIAL2CELL_LIFTINGS = manager.discover_liftings(__file__)

__all__ = [
    *SIMPLICIAL2CELL_LIFTINGS.keys(),
    "Simplicial2CellLifting",
    "SIMPLICIAL2CELL_LIFTINGS",
]

locals().update(**SIMPLICIAL2CELL_LIFTINGS)
