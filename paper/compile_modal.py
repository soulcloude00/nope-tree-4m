"""Compile paper.tex + references.bib + figures/ into paper.pdf on Modal (CPU-only)."""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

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
    .add_local_file(root / "paper.tex", "/work/paper.tex")
    .add_local_file(root / "references.bib", "/work/references.bib")
    .add_local_dir(root / "figures", "/work/figures")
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
    # Page breaks may still shift when citations and cross-references appear.
    cmds.append(cmds[-1])
    for cmd in cmds:
        r = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
        logs.append(f"$ {' '.join(cmd)} (rc={r.returncode})\n{r.stdout[-1200:]}\n{r.stderr[-400:]}")
        if r.returncode != 0:
            raise RuntimeError("\n".join(logs))

    pdf_bytes = (work / "paper.pdf").read_bytes()
    warnings = [s for s in r.stdout.splitlines() if "Warning" in s or "Overfull" in s]
    if any("undefined" in s or "Rerun" in s for s in warnings):
        raise RuntimeError("\n".join(warnings))
    return pdf_bytes, "\n".join([*warnings, *logs[-1:]])


@app.local_entrypoint()
def main():
    pdf_bytes, log = compile_pdf.remote()
    out = root / "paper.pdf"
    out.write_bytes(pdf_bytes)
    print(f"Compiled PDF saved to {out} ({len(pdf_bytes):,} bytes)")
    print(log)
