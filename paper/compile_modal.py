"""Compile paper.tex + references.bib + figures/ into paper.pdf on Modal (CPU-only)."""
import modal

app = modal.App("hssa-latex-compile")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "texlive-latex-base",
        "texlive-latex-recommended",
        "texlive-latex-extra",
        "texlive-fonts-recommended",
        "texlive-bibtex-extra",
    )
    .add_local_dir("/Users/hareshk/dev/myllm/hssa/paper", "/work")
)


@app.function(image=image, timeout=300)
def compile_pdf() -> tuple[bytes, str]:
    import subprocess
    from pathlib import Path

    work = Path("/work")
    cmds = [
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
        ["bibtex", "paper"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"],
    ]
    logs = []
    for cmd in cmds:
        r = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
        logs.append(f"$ {' '.join(cmd)} (rc={r.returncode})\n{r.stdout[-1200:]}\n{r.stderr[-400:]}")
        if r.returncode != 0:
            raise RuntimeError("\n".join(logs))

    pdf_bytes = (work / "paper.pdf").read_bytes()
    return pdf_bytes, "\n".join(logs[-1:])


@app.local_entrypoint()
def main():
    from pathlib import Path

    pdf_bytes, log = compile_pdf.remote()
    out = Path("/Users/hareshk/dev/myllm/hssa/paper/paper.pdf")
    out.write_bytes(pdf_bytes)
    print(f"Compiled PDF saved to {out} ({len(pdf_bytes):,} bytes)")
    print(log)
