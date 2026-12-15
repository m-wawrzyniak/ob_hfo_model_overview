"""
vivo07_batch_pipeline.py

Batch orchestrator for cleaned in vivo Intan (.rhd) directory trees:
  <input_root>/RAT<id>/RAT_<id>_KET<n>/*.rhd  -->  <output_root>/<RAT>_<EPISODE>_<SEGMENT>/
"""

from __future__ import annotations

import logging
import re
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from vivo01_rhd_converter import convert_rhd_to_nwb
from vivo03_map_probe import CHANNEL_MAP, apply_probe_mapping_to_nwb
from vivo04_invivoprocessor import InVivoProcessor
from vivo05_invivovisualizer import InVivoVisualizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecordingJob:
    session_id: str      # e.g. "RAT443_KET4_G"
    rat_id: str          # e.g. "RAT443"
    episode_id: str      # e.g. "KET4"
    segment_id: str      # e.g. "G"
    rhd_path: Path


def _extract_segment(stem: str) -> str | None:
    """Extracts leading segment letter (A-I) before 'SmartboxRecording', or None if unlabeled."""
    prefix = stem.split("SmartboxRecording", 1)[0]
    return prefix[0].upper() if prefix and prefix[0].isalpha() else None


def discover_rhd_jobs(
    input_root: str | Path,
    rats: Sequence[str] | None = None,
    episodes: Sequence[str] | None = None,
    segments: Sequence[str] | None = None,
) -> list[RecordingJob]:
    """
    Discovers all `.rhd` files in `<input_root>/RAT<id>/RAT_<id>_KET<n>/` and
    resolves each to `<RAT>_<EPISODE>_<SEGMENT>` (assigning sequential letters
    chronologically for unlabeled `SmartboxRecording_*` files like `RAT_445_KET12`).
    """
    root = Path(input_root)
    rat_filter = {r.upper() if r.upper().startswith("RAT") else f"RAT{r}" for r in rats} if rats else None
    ep_filter = {e.upper() for e in episodes} if episodes else None
    seg_filter = {s.upper() for s in segments} if segments else None

    jobs: list[RecordingJob] = []

    for rat_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        m_rat = re.match(r"^RAT(\d+)$", rat_dir.name, flags=re.IGNORECASE)
        if not m_rat:
            continue
        rat_id = f"RAT{m_rat.group(1)}"
        if rat_filter and rat_id not in rat_filter:
            continue

        for ep_dir in sorted(p for p in rat_dir.iterdir() if p.is_dir()):
            m_ep = re.match(r"^RAT_\d+_(KET\d+)$", ep_dir.name, flags=re.IGNORECASE)
            if not m_ep:
                continue
            episode_id = m_ep.group(1).upper()
            if ep_filter and episode_id not in ep_filter:
                continue

            rhd_files = sorted(ep_dir.glob("*.rhd"))
            used_segments: set[str] = set()
            unlabeled_files: list[Path] = []
            resolved: list[tuple[str, Path]] = []

            for f in rhd_files:
                seg = _extract_segment(f.stem)
                if seg:
                    used_segments.add(seg)
                    resolved.append((seg, f))
                else:
                    unlabeled_files.append(f)

            # Fill any unlabeled SmartboxRecording_* files (e.g. RAT_445_KET12 B..H) in chronological order
            if unlabeled_files:
                remaining_letters = iter(ch for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if ch not in used_segments)
                for f in sorted(unlabeled_files, key=lambda p: p.name):
                    resolved.append((next(remaining_letters), f))

            for seg_id, f in sorted(resolved, key=lambda item: item[0]):
                if seg_filter and seg_id not in seg_filter:
                    continue
                jobs.append(
                    RecordingJob(
                        session_id=f"{rat_id}_{episode_id}_{seg_id}",
                        rat_id=rat_id,
                        episode_id=episode_id,
                        segment_id=seg_id,
                        rhd_path=f,
                    )
                )

    return jobs


def run_batch_invivo_pipeline(
    input_root: str | Path,
    output_root: str | Path,
    *,
    rats: Sequence[str] | None = None,
    episodes: Sequence[str] | None = None,
    segments: Sequence[str] | None = None,
    skip_existing: bool = True,
    target_fs: float = 2000.0,
    dx_pitch_um: float = 200.0,
    dz_pitch_um: float = 200.0,
    bottom_left_xyz_um: tuple[float, float, float] = (0.0, 500.0, -400.0),
    channel_map_2d: Sequence[Sequence[int]] = CHANNEL_MAP,
    t_range_s: tuple[float, float] | None = None,
    hp_freq: float = 2.0,
    lp_freq: float = 250.0,
    notch_freq: float | None = 50.0,
    compute_wavelet: bool = False,
    x_limit: tuple[float, float] = (0.0, 250.0),
) -> dict[str, list[str]]:
    """
    Runs Convert -> Map Probe -> Process -> LFP Explorer across all discovered
    recordings, saving each session to `<output_root>/<RAT>_<EPISODE>_<SEGMENT>/`.
    """
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    jobs = discover_rhd_jobs(input_root, rats=rats, episodes=episodes, segments=segments)
    logger.info(f"Discovered {len(jobs)} recording(s) under {input_root}")

    summary: dict[str, list[str]] = {"completed": [], "skipped": [], "failed": []}

    for idx, job in enumerate(jobs, start=1):
        session_dir = out_root / job.session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        nwb_path = session_dir / f"{job.session_id}.nwb"
        explorer_filename = f"{job.session_id}_explorer.html"
        explorer_path = session_dir / explorer_filename

        if skip_existing and nwb_path.exists() and explorer_path.exists():
            logger.info(f"[{idx}/{len(jobs)}] Skipping {job.session_id} (already exists).")
            summary["skipped"].append(job.session_id)
            continue

        logger.info(f"[{idx}/{len(jobs)}] Processing {job.session_id} <- {job.rhd_path.name}")
        try:
            if not (skip_existing and nwb_path.exists()):
                convert_rhd_to_nwb(
                    input_rhd=job.rhd_path,
                    output_nwb=nwb_path,
                    target_fs=target_fs,
                )

            apply_probe_mapping_to_nwb(
                nwb_path=nwb_path,
                dx_pitch_um=dx_pitch_um,
                dz_pitch_um=dz_pitch_um,
                bottom_left_xyz_um=bottom_left_xyz_um,
                channel_map_2d=channel_map_2d,
            )

            InVivoProcessor(
                nwb_path=nwb_path,
                t_range_s=t_range_s,
                hp_freq=hp_freq,
                lp_freq=lp_freq,
                notch_freq=notch_freq,
                compute_wavelet=compute_wavelet,
            ).main_process()

            InVivoVisualizer(
                nwb_path=nwb_path,
                vis_dir=session_dir,
                session_label=job.session_id,
                x_limit=x_limit,
            ).build_decomposition_explorer(output_filename=explorer_filename)

            summary["completed"].append(job.session_id)

        except Exception as exc:
            summary["failed"].append(job.session_id)
            logger.error(f"[{idx}/{len(jobs)}] FAILED {job.session_id}: {exc}")
            logger.debug(traceback.format_exc())

    logger.info(
        f"Done | Completed: {len(summary['completed'])} | "
        f"Skipped: {len(summary['skipped'])} | Failed: {len(summary['failed'])}"
    )
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    INPUT_DATA_ROOT = Path("/mnt/nfs/neuroinflab_NAS414-F11A/home/mwawrzyniak/invivo_hfo_data")
    OUTPUT_MAIN_DIR = Path("/home/mwawrzyniak/PycharmProjects/HFO_OB_generator/invivo_handling/invivo_data")
    run_batch_invivo_pipeline(
        input_root=INPUT_DATA_ROOT,
        output_root=OUTPUT_MAIN_DIR,
        rats=None,          # Set e.g. ["RAT443"] to run a single rat, or None for all 377 files
        episodes=None,
        segments=None,
        skip_existing=True,
        target_fs=2000.0,
        dx_pitch_um=200.0,
        dz_pitch_um=200.0,
        bottom_left_xyz_um=(0.0, 500.0, -400.0),
        t_range_s=None,
        hp_freq=10.0,
        lp_freq=250.0,
        notch_freq=None,
        compute_wavelet=False,
        x_limit=(0.0, 250.0),
    )

