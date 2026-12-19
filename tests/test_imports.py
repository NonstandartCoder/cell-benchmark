"""Guard against broken modules: every package module must import cleanly."""
from __future__ import annotations

import importlib
import pkgutil
import unittest


class ImportAllModulesTest(unittest.TestCase):
    def test_all_package_modules_import(self):
        import cellbench
        for module in pkgutil.walk_packages(cellbench.__path__, cellbench.__name__ + "."):
            importlib.import_module(module.name)
