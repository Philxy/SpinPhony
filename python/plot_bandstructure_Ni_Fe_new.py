"""
Magnon + phonon dispersions of fcc Ni (left) and bcc Fe (right), layout of python/plot_bandstructure_Ni_Fe.py, with the CURRENT inputs:
  fcc Ni  phonons  Inputs/fccNi/path.h5 (Gamma-X-W-Gamma-L)
          magnons  Inputs/fccNi/Ni_JXC_Jij.csv (SPR-KKR, convention A, python/convert_Ni_JXC.py), S_code = 0.3 (0.6 mu_B mesh), K = 0
  bcc Fe  phonons  Plots/../bandFe_acc.yaml (phonopy, Gamma-H-P-Gamma-N)
          magnons  Inputs/bccFe/Fe_Jij_scaled.csv (cluster production input), S_code = 1.1 (2.2 mu_B mesh), K = 0.005 meV
Magnons are evaluated on the phonon q-points with SpinPhony's formula eps(q) = S_code sum_j J [1 - cos(q.R_j)] + 2 S_code K.
Each path segment has unit width on the x axis (as the equidistant layout of the original script).
Experimental points (strings of python/plot_bandstructure_Ni_Fe.py), placed by their fraction t of the segment:
  Ni magnons Gamma-X: t = |q| (2pi/a);  Gamma-L: t = |q| / (sqrt(3)/2)   ( |q| in units of 2pi/a )
  Ni phonons Gamma-L: t = xi;  X-W: t = x measured from X
  Fe magnons Gamma-H, Gamma-N: t = x
  Fe phonons: Inputs/bccFe/bccFe_phonon_disp_exp_{GH,HP,PG,GN}.txt, t = x (2 x 2 figure only)
    python3 python/plot_bandstructure_Ni_Fe_new.py [--twin]     (default: 2 x 2 panels -> Outputs/paper/bandstructure_Ni_Fe_2x2.pdf)
"""
import json, os, sys
import h5py, yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scienceplots  # noqa: F401
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

sys.path.insert(0, os.path.dirname(__file__))
from plot_bandstructure_Ni_Fe import GammaX, GammaL, GammaL_phonon, W_X_phonon, Gamma_H_magnons, Gamma_N_magnons, parse_xy

plt.style.use(["science", "no-latex"])
MAG_LEFT = True
MAGNON_COLOR, PHONON_COLOR = "#C85A32", "#1D4E89"      # magnons / phonons as in the heat-capacity figure
THZ_TO_MEV = 4.135667
OUT = "Outputs/paper/bandstructure_Ni_Fe"

NI = dict(band="Inputs/fccNi/path.h5", jij="Inputs/fccNi/Ni_JXC_Jij.csv", a=3.524, S=0.3, K=0.0)
FE = dict(band="../Plots/bandFe_acc.yaml", jij="Inputs/bccFe/Fe_Jij_scaled.csv", a=2.8665, S=1.1, K=0.005)


def magnons(q_cart, m):
    d = np.loadtxt(m["jij"], delimiter=",", skiprows=1)
    R, J = d[:, :3] * m["a"], d[:, 3]
    return m["S"] * ((1 - np.cos(q_cart @ R.T)) * J).sum(1) + 2 * m["S"] * m["K"]


def seg_x(nseg):
    """x of each point: segment k spans [k, k+1]."""
    return np.concatenate([k + np.linspace(0, 1, n) for k, n in enumerate(nseg)])


def load_ni():
    with h5py.File(NI["band"]) as h:
        qr, B, f = h["q_positions"][:], h["reciprocal_lattice"][:], h["frequencies"][:]
        nseg, labels = h["segment_nqpoint"][:], json.loads(h["labels_json"][()])
    return seg_x(nseg), f * THZ_TO_MEV, magnons(qr @ B * 2 * np.pi, NI), labels


def load_fe():
    d = yaml.safe_load(open(FE["band"]))
    qr = np.array([p["q-position"] for p in d["phonon"]])
    f = np.array([[b["frequency"] for b in p["band"]] for p in d["phonon"]])
    B = np.array(d["reciprocal_lattice"])
    return seg_x(d["segment_nqpoint"]), f * THZ_TO_MEV, magnons(qr @ B * 2 * np.pi, FE), d["labels"]


def frame(ax, x, labels, title):
    ticks = np.arange(len(labels) + 1)
    names = [labels[0][0]] + [p[1] for p in labels]
    ax.set_xlim(0, len(labels)); ax.set_xticks(ticks); ax.set_xticks([], minor=True)
    ax.set_xticklabels([r"$\Gamma$" if n in ("G", "GAMMA") else n for n in names])
    for t in ticks[1:-1]:
        ax.axvline(t, color="k", lw=0.5, alpha=0.25, zorder=0)
    if title:
        ax.set_title(title)


def main_twin():
    """Original layout: one panel per material, magnons and phonons on twin y axes (python3 ... --twin)."""
    fig, (ax1_ni, ax1_fe) = plt.subplots(1, 2, sharey=True, figsize=(12 / 2.52, 7 / 2.52))
    ax2_ni, ax2_fe = ax1_ni.twinx(), ax1_fe.twinx()
    ax2_fe.sharey(ax2_ni)
    ni_mag, ni_ph, fe_mag, fe_ph = (ax1_ni, ax2_ni, ax1_fe, ax2_fe) if MAG_LEFT else (ax2_ni, ax1_ni, ax2_fe, ax1_fe)

    ms = dict(s=14, facecolor="none", lw=0.8)
    # ---- Ni
    x, ph, mg, lab = load_ni()
    ni_ph.plot(x, ph, color=PHONON_COLOR, lw=1.2); ni_mag.plot(x, mg, color=MAGNON_COLOR, lw=1.6)
    gx, gl, glp, wx = parse_xy(GammaX), parse_xy(GammaL), parse_xy(GammaL_phonon), parse_xy(W_X_phonon)
    ni_mag.scatter(gx[:, 0], gx[:, 1], edgecolor=MAGNON_COLOR, marker="o", **ms)
    ni_mag.scatter(3 + np.abs(gl[:, 0]) / (np.sqrt(3) / 2), gl[:, 1], edgecolor=MAGNON_COLOR, marker="o", **ms)
    ni_ph.scatter(3 + glp[:, 0], glp[:, 1], color=PHONON_COLOR, marker="x", s=14, lw=0.8)
    ni_ph.scatter(1 + wx[:, 0], wx[:, 1], color=PHONON_COLOR, marker="x", s=14, lw=0.8)
    frame(ax1_ni, x, lab, "fcc Ni")
    lim_ph, lim_mag = ph.max(), max(mg.max(), gx[:, 1].max())
    # ---- Fe
    x, ph, mg, lab = load_fe()
    fe_ph.plot(x, ph, color=PHONON_COLOR, lw=1.2); fe_mag.plot(x, mg, color=MAGNON_COLOR, lw=1.6)
    gh, gn = parse_xy(Gamma_H_magnons), parse_xy(Gamma_N_magnons)
    fe_mag.scatter(gh[:, 0], gh[:, 1], edgecolor=MAGNON_COLOR, marker="o", **ms)
    fe_mag.scatter(3 + gn[:, 0], gn[:, 1], edgecolor=MAGNON_COLOR, marker="o", **ms)
    frame(ax1_fe, x, lab, "bcc Fe")
    lim_ph, lim_mag = max(lim_ph, ph.max()), max(lim_mag, mg.max())
    print(f"max magnon energy: Ni {load_ni()[2].max():.0f} meV, Fe {mg.max():.0f} meV; max phonon {lim_ph:.1f} meV")

    ni_ph.set_ylim(0, 2.1 * lim_ph)          # phonons in the lower half, as in the original script
    ni_mag.set_ylim(0, 1.05 * lim_mag)
    lc, rc = (MAGNON_COLOR, PHONON_COLOR) if MAG_LEFT else (PHONON_COLOR, MAGNON_COLOR)
    ll, rl = ("Magnon energy (meV)", "Phonon energy (meV)") if MAG_LEFT else ("Phonon energy (meV)", "Magnon energy (meV)")
    ax1_ni.set_ylabel(ll, color=lc); ax1_ni.tick_params(axis="y", which="both", labelcolor=lc)
    ax2_fe.set_ylabel(rl, color=rc); ax2_fe.tick_params(axis="y", which="both", labelcolor=rc)
    ax2_ni.tick_params(axis="y", which="both", labelright=False, right=False)
    ax1_fe.tick_params(axis="y", which="both", labelleft=False, left=False)
    for a in (ax1_ni, ax1_fe):
        a.tick_params(axis="y", which="both", right=False)

    h_cross = Line2D([0], [0], marker="x", color=PHONON_COLOR, ls="None", ms=5)
    h_circ = Line2D([0], [0], marker="o", mfc="none", color=MAGNON_COLOR, ls="None", ms=5)
    h_mag, h_ph = Line2D([0], [0], color=MAGNON_COLOR, lw=2), Line2D([0], [0], color=PHONON_COLOR, lw=2)
    ax2_fe.legend([(h_cross, h_circ), (h_ph, h_mag)], ["Experiment", "ab initio"],
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.75)}, frameon=False, loc="upper center", fontsize=7)
    fig.tight_layout(); fig.subplots_adjust(wspace=0.12)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=300)


def main():
    """2 x 2 panels: phonons (top row) and magnons (bottom row) of fcc Ni (left) and bcc Fe (right); x shared within each column,
    y shared within each row; tick labels and axis labels only on the outer axes."""
    import plot_Gmp_rel_paper as P
    plt.rcdefaults(); P.style()                       # same style as the other paper figures (serif, 8 pt, ticks in)
    plt.rcParams.update({"axes.titlesize": 8})
    fig, axs = plt.subplots(2, 2, sharex="col", sharey="row", figsize=(3.375, 2.7),
                            gridspec_kw=dict(height_ratios=[1, 1]))
    ms = dict(s=10, facecolor="none", lw=0.7)
    mx = dict(s=10, lw=0.7, marker="x", color=PHONON_COLOR, alpha=0.7)
    # ---- Ni
    x, ph, mg, lab = load_ni()
    axs[0, 0].plot(x, ph, color=PHONON_COLOR, lw=1.0); axs[1, 0].plot(x, mg, color=MAGNON_COLOR, lw=1.2)
    gx, gl, glp, wx = parse_xy(GammaX), parse_xy(GammaL), parse_xy(GammaL_phonon), parse_xy(W_X_phonon)
    axs[1, 0].scatter(gx[:, 0], gx[:, 1], edgecolor=MAGNON_COLOR, marker="o", **ms)
    axs[1, 0].scatter(3 + np.abs(gl[:, 0]) / (np.sqrt(3) / 2), gl[:, 1], edgecolor=MAGNON_COLOR, marker="o", **ms)
    axs[0, 0].scatter(3 + glp[:, 0], glp[:, 1], **mx); axs[0, 0].scatter(1 + wx[:, 0], wx[:, 1], **mx)
    frame(axs[0, 0], x, lab, "fcc Ni"); frame(axs[1, 0], x, lab, None)
    lim_ph, lim_mag = ph.max(), mg.max()
    # ---- Fe
    x, ph, mg, lab = load_fe()
    axs[0, 1].plot(x, ph, color=PHONON_COLOR, lw=1.0); axs[1, 1].plot(x, mg, color=MAGNON_COLOR, lw=1.2)
    gh, gn = parse_xy(Gamma_H_magnons), parse_xy(Gamma_N_magnons)
    axs[1, 1].scatter(gh[:, 0], gh[:, 1], edgecolor=MAGNON_COLOR, marker="o", **ms)
    axs[1, 1].scatter(3 + gn[:, 0], gn[:, 1], edgecolor=MAGNON_COLOR, marker="o", **ms)
    for k, seg in enumerate(("GH", "HP", "PG", "GN")):          # x = fraction of the segment (as in the original script)
        e = np.loadtxt(f"Inputs/bccFe/bccFe_phonon_disp_exp_{seg}.txt", delimiter=",")
        axs[0, 1].scatter(k + e[:, 0], e[:, 1], **mx)
    frame(axs[0, 1], x, lab, "bcc Fe"); frame(axs[1, 1], x, lab, None)
    lim_ph, lim_mag = max(lim_ph, ph.max()), max(lim_mag, mg.max())

    axs[0, 0].set_ylim(0, 1.12 * lim_ph); axs[1, 0].set_ylim(0, 1.05 * lim_mag)
    axs[0, 0].set_ylabel("Phonon energy\n" r"$\epsilon^{\mathrm{ph}}_{\lambda\mathbf{q}}$ (meV)"); axs[1, 0].set_ylabel("Magnon energy\n" r"$\epsilon^{\mathrm{m}}_{\mathbf{k}}$ (meV)")
    for a in axs.flat:
        a.tick_params(axis="x", which="both", top=False)
    h_exp = (Line2D([0], [0], marker="x", color=PHONON_COLOR, ls="None", ms=4),
             Line2D([0], [0], marker="o", mfc="none", color=MAGNON_COLOR, ls="None", ms=4))
    h_th = (Line2D([0], [0], color=PHONON_COLOR, lw=1.2), Line2D([0], [0], color=MAGNON_COLOR, lw=1.2))
    axs[1, 1].legend([h_exp, h_th], ["Experiment", "ab initio"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
                     frameon=False, loc="upper center", fontsize=6.5, handlelength=2.4)
    fig.tight_layout(pad=0.2); fig.subplots_adjust(wspace=0.14, hspace=0.06); fig.align_ylabels(axs[:, 0])
    P.save(fig, os.path.dirname(OUT), os.path.basename(OUT) + "_2x2")


if __name__ == "__main__":
    main_twin() if "--twin" in sys.argv else main()
