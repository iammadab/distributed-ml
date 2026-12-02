import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from profiling import ProfileMode, Profiler


class DDPProfilingTest(unittest.TestCase):
    def test_rank_trace_directory_is_rank_scoped(self):
        profiler = Profiler(Path("traces/rank-3"), torch.device("cpu"))
        self.assertEqual(profiler.output_dir, Path("traces/rank-3"))

    def test_profile_metadata_contains_rank_configuration(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            profiler = Profiler(
                output_dir,
                torch.device("cpu"),
                metadata={
                    "rank": 1,
                    "local_rank": 0,
                    "world_size": 2,
                    "backend": "gloo",
                    "batch_size": 2,
                    "sequence_length": 128,
                    "activation_recomputation": "full",
                },
            )
            profiler.write_metadata()

            metadata = json.loads((profiler.output_dir / "metadata.json").read_text())

        self.assertEqual(metadata["rank"], 1)
        self.assertEqual(metadata["local_rank"], 0)
        self.assertEqual(metadata["world_size"], 2)
        self.assertEqual(metadata["backend"], "gloo")
        self.assertEqual(metadata["device"], "cpu")
        self.assertEqual(metadata["activation_recomputation"], "full")

    def test_memory_profile_runs_configured_number_of_steps(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            profiler = Profiler(
                output_dir,
                torch.device("cpu"),
                capture_memory=True,
                profiled_steps=3,
            )
            calls = 0

            def step():
                nonlocal calls
                calls += 1
                return torch.ones(1) + 1

            result = profiler.profile_memory(step)

            self.assertEqual(calls, 3)
            self.assertTrue(result.trace_path.exists())
            self.assertTrue(result.memory_timeline_path.exists())
            self.assertEqual(result.trace_path.name, "memory.json")
            self.assertEqual(result.memory_timeline_path.name, "memory_timeline.json")

    def test_profiled_steps_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "profiled_steps must be positive"):
            Profiler(Path("traces"), torch.device("cpu"), profiled_steps=0)

    def test_communication_mode_exports_trace_without_memory_timeline(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            profiler = Profiler(
                Path(temporary_directory),
                torch.device("cpu"),
                modes={ProfileMode.COMMUNICATION},
                profiled_steps=2,
            )
            calls = 0

            def step():
                nonlocal calls
                calls += 1
                return torch.ones(1) + 1

            result = profiler.profile_communication(step)

            self.assertEqual(calls, 2)
            self.assertTrue(result.trace_path.exists())
            self.assertIsNone(result.memory_timeline_path)
            trace = json.loads(result.trace_path.read_text())
            event_names = {event.get("name") for event in trace["traceEvents"]}
            self.assertIn("aten::add", event_names)

    def test_profile_modes_environment_selects_modes(self):
        with patch.dict(os.environ, {"PROFILE_MODES": "timing,communication"}, clear=True):
            profiler = Profiler.from_environment(Path("traces"), torch.device("cpu"))

        self.assertEqual(
            profiler.modes,
            frozenset({ProfileMode.TIMING, ProfileMode.COMMUNICATION}),
        )


if __name__ == "__main__":
    unittest.main()
