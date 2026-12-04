"""The table refresh must hand the rare-on variants to Python (an exported Bash array arrives empty)."""

from __future__ import annotations

import re
import shutil
import subprocess
import unittest
from pathlib import Path

SBATCH = Path(__file__).resolve().parents[1] / "slurm" / "refresh_rare_off_own_model_tables.sbatch"


class RefreshExportTest(unittest.TestCase):
    def test_no_exported_name_is_a_bash_array(self) -> None:
        text = SBATCH.read_text(encoding="utf-8")
        arrays = set(re.findall(r"(?m)^\s*([A-Za-z_][A-Za-z0-9_]*)=\(", text))
        exported = set(re.findall(r"(?m)^\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=", text))
        self.assertFalse(arrays & exported, f"exported arrays reach child processes empty: {arrays & exported}")
        self.assertIn("RARE_ON_VARIANTS", exported)

    @unittest.skipUnless(shutil.which("bash"), "needs bash")
    def test_the_fragment_passes_the_list_to_a_child(self) -> None:
        text = SBATCH.read_text(encoding="utf-8")
        fragment = "\n".join(line for line in text.splitlines()
                             if re.match(r"\s*(RARE_ON=\(\)|export RARE_ON_VARIANTS=)", line))
        script = fragment.replace("RARE_ON=()", "RARE_ON=(rare_on_best_val rare_on_content_best_val)")
        result = subprocess.run(["bash", "-c", script + '\nprintenv RARE_ON_VARIANTS'],
                                capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.split(), ["rare_on_best_val", "rare_on_content_best_val"])


if __name__ == "__main__":
    unittest.main()
