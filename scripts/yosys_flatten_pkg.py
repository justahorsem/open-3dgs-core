"""Inline o3dgs_pkg into each module for tools without SV package support (Yosys 0.3x).

usage: python scripts/yosys_flatten_pkg.py OUTDIR  -> OUTDIR/<module>.sv (estimation only)
"""
import os
import re
import sys

root = os.path.join(os.path.dirname(__file__), "..", "rtl")
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
pkg = open(os.path.join(root, "o3dgs_pkg.sv")).read()
body = pkg[pkg.index("package o3dgs_pkg;") + len("package o3dgs_pkg;"):pkg.index("endpackage")]
for f in ["o3dgs_bank.sv", "o3dgs_loader.sv", "o3dgs_sorter.sv", "o3dgs_pe.sv", "o3dgs_raster.sv", "o3dgs_top.sv"]:
    s = open(os.path.join(root, f)).read()
    s = s.replace("import o3dgs_pkg::*;\n", "")
    s = s.replace("o3dgs_pkg::", "")
    # typedef must precede the port list that uses it: emit it at file scope
    s = "// --- inlined o3dgs_pkg (estimation build) ---\n" + body + "\n" + s
    open(os.path.join(out, f), "w").write(s)
print("ok")
