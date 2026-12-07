"""Render the 3Blue1Brown-style Manim explainer video on Modal (CPU-only, 1080p)."""
import modal

app = modal.App("nope-tree-manim-render")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "ffmpeg",
        "libcairo2-dev",
        "libpango1.0-dev",
        "pkg-config",
        "texlive-latex-base",
        "texlive-latex-extra",
        "texlive-fonts-recommended",
        "dvisvgm",
    )
    .pip_install("manim==0.19.0", "numpy")
    .add_local_file("/Users/hareshk/dev/myllm/hssa/video/nope_tree_scene.py", "/work/nope_tree_scene.py")
)


@app.function(image=image, cpu=4, memory=8192, timeout=900)
def render_video() -> bytes:
    import subprocess
    from pathlib import Path

    cmd = ["manim", "-qh", "--fps", "30", "/work/nope_tree_scene.py", "NoPETreeExplainer"]
    r = subprocess.run(cmd, cwd="/work", capture_output=True, text=True)
    print(r.stdout[-1500:])
    if r.returncode != 0:
        print(r.stderr[-1500:])
        raise RuntimeError(f"Manim failed (rc={r.returncode})")

    mp4s = list(Path("/work/media").rglob("NoPETreeExplainer.mp4"))
    assert mp4s, "NoPETreeExplainer.mp4 not found"
    return mp4s[0].read_bytes()


@app.local_entrypoint()
def main():
    from pathlib import Path

    mp4_bytes = render_video.remote()
    out = Path("/Users/hareshk/dev/myllm/hssa/video/nope_tree_explainer.mp4")
    out.write_bytes(mp4_bytes)
    print(f"Rendered 1080p 3B1B-style video saved to {out} ({len(mp4_bytes) / 1e6:.2f} MB)")
