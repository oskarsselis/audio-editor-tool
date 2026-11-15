"""Download the audio of a web video (YouTube and other sites) with yt-dlp.

yt-dlp is a separate program. This module finds it, runs
`yt-dlp -x --audio-format mp3|wav URL` with progress output, and turns its
errors into clear messages. Use: `audio-editor-tool-download URL -o FOLDER`.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

FORMATS = ("mp3", "wav")

YTDLP_HINT = ("yt-dlp is not installed or not found. Install it, then start the editor again.\n"
              "Windows: winget install yt-dlp.yt-dlp\n"
              "macOS: brew install yt-dlp\n"
              "Other: pip install -U \"yt-dlp[default]\"")
FFMPEG_HINT = ("ffmpeg is not installed or not found. yt-dlp needs it to make MP3 or WAV files.\n"
               "Windows: winget install -e --id Gyan.FFmpeg (then start the editor again)\n"
               "macOS: brew install ffmpeg")
UPDATE_HINT = "Update yt-dlp and try again (Windows: winget upgrade yt-dlp.yt-dlp, other: yt-dlp -U)."

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class DownloadError(Exception):
    """A problem the user can fix; the message says how."""


def _winget_link(name: str) -> str | None:
    """winget puts command links here; the folder may be missing from PATH until a restart."""
    if os.name != "nt":
        return None
    p = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / f"{name}.exe"
    return str(p) if p.is_file() else None


def find_ytdlp() -> list[str] | None:
    """The command that runs yt-dlp, or None if it is not installed."""
    exe = shutil.which("yt-dlp") or _winget_link("yt-dlp")
    if exe:
        return [exe]
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    return None


def find_ffmpeg() -> str | None:
    return shutil.which("ffmpeg") or _winget_link("ffmpeg")


def check_url(url: str) -> str:
    url = (url or "").strip()
    if not url:
        raise DownloadError("Paste a web address (URL) first.")
    if not re.match(r"^https?://[^\s/]+\.[^\s]+$", url) or len(url) > 2048:
        raise DownloadError("This is not a valid web address. It must start with https://")
    return url


def check_folder(folder: str) -> Path:
    path = Path(os.path.expanduser((folder or "").strip()))
    if not str(folder or "").strip():
        raise DownloadError("Choose the folder to save the audio in.")
    if not path.is_dir():
        raise DownloadError(f"Folder not found: {path}")
    if not os.access(path, os.W_OK):
        raise DownloadError(f"No permission to write in this folder: {path}")
    return path


def build_command(ytdlp: list[str], url: str, folder: Path, fmt: str, ffmpeg: str) -> list[str]:
    """yt-dlp -x --audio-format FMT URL, plus progress lines and the final file path."""
    return [*ytdlp,
            "--extract-audio", "--audio-format", fmt, "--audio-quality", "0",
            "--no-playlist", "--newline", "--encoding", "utf-8",
            "--ffmpeg-location", ffmpeg,
            "--paths", str(folder),
            "--progress", "--progress-template", "download:[progress] %(progress._percent_str)s",
            "--print", "after_move:[file] %(filepath)s", "--no-simulate",
            "--", url]                      # "--": the URL can never be read as an option


def explain(lines: list[str], code: int) -> str:
    """Turn yt-dlp's output into a short message with a fix."""
    errors = [ln.split("ERROR:", 1)[1].strip() for ln in lines if "ERROR:" in ln]
    text = errors[-1] if errors else ""
    err, everything = text.lower(), " ".join(lines[-30:]).lower()
    if "unsupported url" in err:
        return "This web address is not supported. Copy the address of the video page."
    if ("ffmpeg" in err or "ffprobe" in err) and "not found" in err:
        return FFMPEG_HINT
    if "postprocessing" in err:          # the file is not audio, or ffmpeg cannot read it
        return ("The address gave a file without usable audio. "
                "Copy the address of the video page itself.")
    if "sign in to confirm" in err or "not a bot" in err or "http error 403" in err:
        return f"YouTube refused the download. {UPDATE_HINT}\nDetails: {text}"
    if any(k in err for k in ("private video", "video unavailable", "has been removed",
                              "not available in your country", "members-only")):
        return f"The video is not available: {text}"
    if any(k in err for k in ("getaddrinfo", "timed out", "network is unreachable",
                              "connection refused", "failed to resolve", "urlopen error",
                              "connection reset")):
        return "Network problem: check the internet connection and try again."
    # Without a JavaScript runtime, YouTube gives yt-dlp no audio formats.
    if ("javascript runtime" in everything or "js runtime" in everything) and \
            (not err or "format" in err or "challenge" in err):
        return ("yt-dlp needs a JavaScript runtime (Deno) for YouTube.\n"
                "Windows: winget install DenoLand.Deno (then start the editor again)\n"
                "Other: see https://deno.com" + (f"\nDetails: {text}" if text else ""))
    if text:
        return f"yt-dlp: {text}"
    tail = "\n".join(lines[-5:])
    return f"yt-dlp stopped with exit code {code}." + (f"\n{tail}" if tail else "")


@dataclass
class Job:
    url: str
    folder: Path
    fmt: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    state: str = "running"           # running | done | error | cancelled
    stage: str = "Starting"
    percent: float = 0.0
    path: str = ""
    error: str = ""
    lines: list[str] = field(default_factory=list)
    proc: subprocess.Popen | None = None
    cancelled: bool = False

    def status(self) -> dict:
        return {"id": self.id, "state": self.state, "stage": self.stage,
                "percent": round(self.percent, 1), "path": self.path, "error": self.error}


JOBS: dict[str, Job] = {}


def start(url: str, folder: str, fmt: str = "mp3") -> Job:
    """Check everything that can be checked, then download in a background thread."""
    url = check_url(url)
    if fmt not in FORMATS:
        raise DownloadError(f"Format must be one of: {', '.join(FORMATS)}")
    path = check_folder(folder)
    ytdlp = find_ytdlp()
    if not ytdlp:
        raise DownloadError(YTDLP_HINT)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise DownloadError(FFMPEG_HINT)
    job = Job(url, path, fmt)
    cmd = build_command(ytdlp, url, path, fmt, ffmpeg)
    JOBS[job.id] = job
    while len(JOBS) > 20:                    # forget old finished jobs
        old = next(iter(JOBS))
        if JOBS[old].state == "running":
            break
        JOBS.pop(old)
    threading.Thread(target=_run, args=(job, cmd), daemon=True).start()
    return job


def _new_files(folder: Path, before: set[str]) -> list[Path]:
    """Files yt-dlp made in this run (its names end in '[id].ext', plus .part/.ytdl)."""
    try:
        now = {p.name for p in folder.iterdir() if p.is_file()}
    except OSError:
        return []
    return [folder / n for n in now - before
            if re.search(r"\[[^\]]+\]\.", n) or n.endswith((".part", ".ytdl"))]


def _run(job: Job, cmd: list[str]) -> None:
    try:
        before = {p.name for p in job.folder.iterdir() if p.is_file()}
    except OSError:
        before = set()
    kw: dict = {}
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW   # no console window flashes up
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    try:
        job.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, text=True, encoding="utf-8",
                                    errors="replace", env=env, **kw)
    except OSError as e:
        job.state, job.error = "error", f"Could not start yt-dlp: {e}\n{YTDLP_HINT}"
        return
    job.stage = "Downloading"
    for raw in job.proc.stdout:
        line = ANSI.sub("", raw).strip()
        if not line:
            continue
        if line.startswith("[progress]"):
            m = re.search(r"([\d.]+)%", line)
            if m:
                job.percent = min(100.0, float(m.group(1)))
                job.stage = f"Converting to {job.fmt.upper()}" if job.percent >= 100 else "Downloading"
            continue
        if line.startswith("[file]"):
            job.path = line[len("[file]"):].strip()
            continue
        job.lines.append(line)
        del job.lines[:-50]
    code = job.proc.wait()
    ok = code == 0 and not job.cancelled and job.path and Path(job.path).is_file()
    if not ok:                               # remove partial and unusable files
        for f in _new_files(job.folder, before):
            try:
                f.unlink()
            except OSError:
                pass
    if job.cancelled:
        job.state, job.stage = "cancelled", "Cancelled"
    elif ok:
        job.state, job.stage, job.percent = "done", "Done", 100.0
    else:
        job.state, job.stage = "error", "Failed"
        job.error = explain(job.lines, code) if code else (
            "yt-dlp finished, but the audio file was not found. " + UPDATE_HINT)


def cancel(job_id: str) -> None:
    job = JOBS.get(job_id)
    if job and job.state == "running" and job.proc:
        job.cancelled = True
        job.proc.terminate()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="audio-editor-tool-download",
                                 description="Download the audio of a web video with yt-dlp.")
    ap.add_argument("url", help="web address of the video, e.g. a YouTube link")
    ap.add_argument("-o", "--output", default=".", help="folder to save in (default: current folder)")
    ap.add_argument("-f", "--format", choices=FORMATS, default="mp3", help="audio format (default mp3)")
    args = ap.parse_args(argv)
    try:
        job = start(args.url, args.output, args.format)
    except DownloadError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    try:
        while job.state == "running":
            print(f"\r{job.stage}: {job.percent:5.1f}%", end="", flush=True)
            time.sleep(0.3)
    except KeyboardInterrupt:
        cancel(job.id)
        while job.state == "running":
            time.sleep(0.1)
    print()
    if job.state == "done":
        print(f"Saved {job.path}")
        return 0
    print(f"Error: {job.error or job.stage}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
