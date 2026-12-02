from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch


@dataclass(frozen=True)
class ProfileArtifacts:
    trace_path: Path
    memory_timeline_path: Path | None
    device: str
    peak_allocated_bytes: int | None
    peak_reserved_bytes: int | None


def collect_memory_profile(
    step_fn: Callable[[], object],
    output_dir: Path,
    device: torch.device,
    profiled_steps: int = 1,
    trace_name: str = "gpt_memory.json",
    memory_timeline_name: str = "gpt_memory_timeline.json",
) -> ProfileArtifacts:
    """Profile training steps and export trace and memory artifacts."""
    return collect_profile(
        step_fn=step_fn,
        output_dir=output_dir,
        device=device,
        profiled_steps=profiled_steps,
        trace_name=trace_name,
        memory_timeline_name=memory_timeline_name,
        capture_memory=True,
    )


def collect_communication_profile(
    step_fn: Callable[[], object],
    output_dir: Path,
    device: torch.device,
    profiled_steps: int = 1,
    trace_name: str = "communication.json",
) -> ProfileArtifacts:
    """Capture per-rank CPU collective and device activity in a trace."""
    return collect_profile(
        step_fn=step_fn,
        output_dir=output_dir,
        device=device,
        profiled_steps=profiled_steps,
        trace_name=trace_name,
        capture_memory=False,
    )


def collect_profile(
    step_fn: Callable[[], object],
    output_dir: Path,
    device: torch.device,
    profiled_steps: int,
    trace_name: str,
    capture_memory: bool,
    memory_timeline_name: str = "gpt_memory_timeline.json",
) -> ProfileArtifacts:
    """Capture CPU/device activities, optionally including memory timelines."""
    if profiled_steps <= 0:
        raise ValueError("profiled_steps must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / trace_name
    memory_timeline_path = output_dir / memory_timeline_name if capture_memory else None

    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
        if capture_memory:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

    with torch.profiler.profile(
        activities=activities,
        profile_memory=capture_memory,
        record_shapes=True,
        with_stack=True,
    ) as profiler:
        for _ in range(profiled_steps):
            step_fn()
            profiler.step()

    if device.type == "cuda" and capture_memory:
        torch.cuda.synchronize(device)
        peak_allocated_bytes = torch.cuda.max_memory_allocated(device)
        peak_reserved_bytes = torch.cuda.max_memory_reserved(device)
    else:
        peak_allocated_bytes = None
        peak_reserved_bytes = None

    profiler.export_chrome_trace(str(trace_path))
    memory_device = str(device)
    if device.type == "cuda":
        memory_device = f"cuda:{device.index or 0}"
    if memory_timeline_path is not None:
        profiler.export_memory_timeline(
            str(memory_timeline_path),
            device=memory_device,
        )

    return ProfileArtifacts(
        trace_path=trace_path,
        memory_timeline_path=memory_timeline_path,
        device=str(device),
        peak_allocated_bytes=peak_allocated_bytes,
        peak_reserved_bytes=peak_reserved_bytes,
    )
