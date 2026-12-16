import os, py_compile
D = os.path.expanduser("~/xarm6_lab/diagnostico/")
ORI, NUE = D + "diagnostico_fallos.py", D + "diagnostico_fallos_alturas.py"
s = open(ORI).read()
CAMBIOS = [
("        z0 = tomate.data.root_pos_w.torch[:, 2].clone()\n",
 "        z0 = tomate.data.root_pos_w.torch[:, 2].clone()\n"
 "        banda = z0 > 0.08\n"
 "        tm = torch.full((n,), -1, dtype=torch.long, device=dev)\n"),
("            vivo &= ~(term | trunc)\n",
 "            tm = torch.where(vivo & (term | trunc), torch.full_like(tm, t), tm)\n"
 "            vivo &= ~(term | trunc)\n"),
("C=cierra_ok.any(0))\n", "C=cierra_ok.any(0), banda=banda, tm=tm)\n"),
("    q = torch.tensor([0.1, 0.5, 0.9])\n",
 "    for nom_s, ms in ((\"BANDA\", d[\"banda\"]), (\"MESA\", ~d[\"banda\"])):\n"
 "        vs = v & ms\n"
 "        print(f\"[F] {nom_s}: episodios {int(ms.sum())} | vivos {int(vs.sum())} | levantados {int((vs & d['lev']).sum())} | cierran sin levantar {int((vs & d['hay'] & ~d['lev']).sum())} | nunca cierran {int((vs & ~d['hay']).sum())}\")\n"
 "    muertos = torch.nonzero(~v).flatten()\n"
 "    print(f\"[F] NO vivos (terminaron antes de tiempo): {len(muertos)} | sup | dy | ang | r0 | paso en que terminaron\")\n"
 "    for i in muertos.tolist():\n"
 "        print(f\"[F]   {'B' if bool(d['banda'][i]) else 'M'} | {float(d['dy'][i]):+.1f} | {float(d['ang'][i]):+.0f} | {float(d['r0'][i]):.1f} | {int(d['tm'][i])}\")\n"
 "    q = torch.tensor([0.1, 0.5, 0.9])\n"),
("): dy | ang | r0 | paso cierre", "): sup | dy | ang | r0 | paso cierre"),
("print(f\"[F]   {float(d['dy'][i]):+.1f} | ", "print(f\"[F]   {'B' if bool(d['banda'][i]) else 'M'} | {float(d['dy'][i]):+.1f} | "),
]
for a, b in CAMBIOS:
    assert s.count(a) == 1, "ancla no unica o ausente: " + a[:60]
    s = s.replace(a, b)
open(NUE, "w").write(s)
py_compile.compile(NUE, doraise=True)
print("listo:", NUE)
