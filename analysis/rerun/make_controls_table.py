"""Write the LaTeX body rows of the controls table (tab:controls) from revision_controls.csv."""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
d = pd.read_csv(ROOT / "outputs/analysis/revision_controls.csv")
d = d[d.target == "CQI"]
levels = ["100%", "50%", "25%", "10%"]
arms = ["Copy", "Jitter", "cVAE-A mean", "cVAE-A", "cVAE-B"]


def sgn(x, nd):
    s = f"{x:+.{nd}f}"
    return s.replace("-", "$-$")


def cell(r):
    s = f"{sgn(r.rel_pct, 1)} ({int(r.better)})"
    if r.p_holm_cqi < 0.05:
        return r"\textbf{" + s + "}"
    if r.p < 0.05:
        return s + "$^{*}$"
    return s


rows = []
for a in arms:
    rows.append(a + " & " + " & ".join(cell(d[(d.level == lv) & (d.arm == a)].iloc[0]) for lv in levels) + r" \\")
rows.append(r"\midrule")
for a, lab in [("cVAE-A vs Copy", "cVAE-A $-$ Copy"), ("cVAE-A vs cVAE-A mean", "cVAE-A $-$ mean")]:
    cs = []
    for lv in levels:
        r = d[(d.level == lv) & (d.arm == a)].iloc[0]
        s = f"{sgn(r.delta, 3)} ({int(r.better)})"
        cs.append(s + ("$^{*}$" if r.p < 0.05 else ""))
    rows.append(lab + " & " + " & ".join(cs) + r" \\")
base = [d[(d.level == lv) & (d.arm == "Copy")].iloc[0].base for lv in levels]
out = ROOT / "outputs/analysis/revision_controls_table.tex"
out.write_text("% baseline CQI RMSE (control run): " + ", ".join(f"{lv} {b:.3f}" for lv, b in zip(levels, base)) + "\n" + "\n".join(rows) + "\n")
print(out.read_text())
