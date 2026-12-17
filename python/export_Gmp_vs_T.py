"""
Export the production G_mp(T) of bcc Fe and fcc Ni (N = 40, sigma = 0.2 meV, relativistic bare, T_mag = T_phon = T, T <= T_C) to one csv.
Standard library only (runs on the cluster without pandas):

    python3 python/export_Gmp_vs_T.py [--out Outputs/Gmp_vs_T_production.csv]

Production set (one source folder per material/temperature, never mixed):
    Fe: Tscan_rel_20261112 (100-1000 K) + Tscan_rel_low (30-250 K);   Ni: Tscan_rel_NEW (100-600 K) + Tscan_rel_low (30-250 K)
G_mp = (1/N_q) sum_{phonons, E>0.2 meV} E (gamma_exch+gamma_rel) dn_BE/dT  [meV K^-1 ps^-1 per cell] -> W m^-3 K^-1 with the primitive cell volume.
Same formula as python/plot_Gmp_rel_paper.py (gmp_SI, channel mp).
"""
import argparse, csv, glob, math, os

KB, TOSI, E_MIN = 0.08617333262, 1.602176634e-10 * 1e30, 0.2
VOL = {"bccFe": 2.8665 ** 3 / 2.0, "fccNi": 3.516822176 ** 3 / 4.0}
TC = {"bccFe": 1043.0, "fccNi": 627.0}
SRC = {"bccFe": ["Tscan_rel_20261112", "Tscan_rel_low"], "fccNi": ["Tscan_rel_NEW", "Tscan_rel_low"]}
RUN = {"bccFe": "bccFe", "fccNi": "fccNi"}            # run-folder prefix <RUN>_N40_s0.2_T<T>K
# NI_SET=jxc: fcc Ni from the SPR-KKR exchange + SLC set (python/convert_Ni_JXC.py, convention A), one scan, never mixed with the old one
if os.environ.get("NI_SET", "old").lower() == "jxc":
    SRC["fccNi"], RUN["fccNi"] = ["Tscan_rel_JXC_20261207"], "fccNi_JXC"


def dn_dT(E, T):
    x = E / (KB * T)
    return (x / T) / (4.0 * math.sinh(0.5 * x) ** 2) if 0 < x < 700 else 0.0


def gmp(path, T, vol):
    G, nq, qs = {"mp": 0.0, "exch": 0.0, "rel": 0.0}, set(), None
    for r in csv.DictReader(l for l in open(path) if not l.startswith("#")):
        nq.add(r["q_idx"])
        if r["particle"] != "phonon": continue
        E = float(r["energy_meV"])
        if E <= E_MIN: continue
        ex, rl = (float(r.get("gamma_exch_ps-1") or 0.0), float(r.get("gamma_rel_ps-1") or 0.0))
        ex, rl = (ex if math.isfinite(ex) else 0.0), (rl if math.isfinite(rl) else 0.0)
        w = E * dn_dT(E, T)
        G["exch"] += w * ex; G["rel"] += w * rl; G["mp"] += w * (ex + rl)
    return {k: v / len(nq) for k, v in G.items()}, TOSI / vol


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="Outputs/convergence_rel"); ap.add_argument("--out", default="Outputs/Gmp_vs_T_production.csv")
    a = ap.parse_args(); rows, seen = [], set()
    for m in ("bccFe", "fccNi"):
        for s in SRC[m]:
            for d in sorted(glob.glob(os.path.join(a.root, s, f"{RUN[m]}_N40_s0.2_T*K"))):
                f = os.path.join(d, "path_lifetimes.csv")
                if not os.path.exists(f): continue
                p = dict(l.strip().split("=", 1) for l in open(os.path.join(d, "params.txt")) if "=" in l)
                T = float(p["T"])
                if T > TC[m] or (m, T) in seen: continue
                seen.add((m, T)); g, k = gmp(f, T, VOL[m])
                rows.append(dict(material=m, T_K=T, T_over_Tc=round(T / TC[m], 5), N=40, sigma_meV=0.2, Gmp_W_m3K=g["mp"] * k, Gmp_exch_W_m3K=g["exch"] * k, Gmp_rel_W_m3K=g["rel"] * k,
                                 Gmp_meV_psK_cell=g["mp"], source=os.path.join(s, os.path.basename(d)), git_commit=p.get("git_commit", "")))
    rows.sort(key=lambda r: (r["material"], r["T_K"]))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader()
        for r in rows: w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{len(rows)} rows -> {a.out}")
    for r in rows: print(f"{r['material']:6s} {r['T_K']:6.0f} K  G_mp = {r['Gmp_W_m3K']:.4e} W/m3/K   {r['source']}")


if __name__ == "__main__":
    main()
