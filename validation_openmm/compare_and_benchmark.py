import os
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

KB = 0.008314462618


def flyvbjerg_petersen(x: np.ndarray):
    """Correlated time-series standard error and autocorrelation estimate."""
    data = np.asarray(x, dtype=float)
    n0 = len(data)
    var0 = np.var(data, ddof=1)
    best_se = np.sqrt(var0 / n0)
    arr = data.copy()
    while len(arr) >= 16:
        m = (len(arr) // 2) * 2
        arr = 0.5 * (arr[:m:2] + arr[1:m:2])
        se = np.sqrt(np.var(arr, ddof=1) / len(arr))
        if se > best_se:
            best_se = se
    tau_int = 0.5 * (best_se ** 2) * n0 / max(var0, 1e-15)
    return float(np.mean(data)), float(best_se), float(tau_int)


def run_cpp(exe: str, args: list):
    cmd = [exe] + [str(a) for a in args]
    subprocess.run(cmd, check=True)


def experiment_nve_convergence(exe: str, pdb_path: str, out_root: str):
    dts = [0.00025, 0.0005, 0.001, 0.002]
    verlet_sigma, rk4_drift = [], []
    for dt in dts:
        steps = int(round(4.0 / dt))  # Fixed 4.0 ps trajectory
        for integ in ["verlet", "rk4"]:
            sub = os.path.join(out_root, f"nve_{integ}_{dt}")
            os.makedirs(sub, exist_ok=True)
            run_cpp(exe, [
                "--pdb", pdb_path, "--out", sub, "--ensemble", "nve",
                "--integrator", integ, "--dt", dt, "--steps", steps,
                "--save-every", max(1, steps // 400), "--xyz-every", 0, "--seed", 42
            ])
            df = pd.read_csv(os.path.join(sub, "energies.csv"))
            e = df["e_tot"].values
            if integ == "verlet":
                verlet_sigma.append(float(np.std(e)))
            else:
                rk4_drift.append(float(abs(e[-1] - e[0])))

    slope, _ = np.polyfit(np.log10(dts), np.log10(verlet_sigma), 1)
    fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=300)
    ax.loglog(np.array(dts) * 1000, verlet_sigma, "o-", lw=2, label=f"Velocity Verlet RMS $\\sigma_E$ (slope={slope:.2f})")
    ax.loglog(np.array(dts) * 1000, rk4_drift, "s--", lw=2, label="RK4 Secular Drift $|\\Delta E|$")
    ref = verlet_sigma[0] * (np.array(dts) / dts[0]) ** 2
    ax.loglog(np.array(dts) * 1000, ref, ":", color="gray", label="Ideal $\\mathcal{O}(\\Delta t^2)$")
    ax.set_xlabel("Timestep $\\Delta t$ (fs)")
    ax.set_ylabel("Energy Error (kJ/mol)")
    ax.set_title("NVE Microcanonical Energy Conservation Convergence")
    ax.legend(frameon=False)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_root, "fig1_nve_convergence.png"))
    plt.close(fig)
    return slope


def experiment_thermal_and_openmm(exe: str, pdb_path: str, out_root: str, run_openmm_flag: bool = True):
    temps = [260, 300, 340, 380, 420]
    seeds = [41, 42, 43]
    rows = []

    for T in temps:
        rg_reps, q_reps, rmsd_reps = [], [], []
        for s in seeds:
            sub = os.path.join(out_root, f"cpp_T{T}_s{s}")
            os.makedirs(sub, exist_ok=True)
            run_cpp(exe, [
                "--pdb", pdb_path, "--out", sub, "--ensemble", "nvt",
                "--integrator", "baoab", "--dt", 0.002, "--steps", 20000,
                "--save-every", 40, "--xyz-every", 0, "--temp", T, "--seed", s
            ])
            df = pd.read_csv(os.path.join(sub, "energies.csv"))
            eq = df.iloc[len(df) // 5:]
            rg_m, rg_se, _ = flyvbjerg_petersen(eq["rg_nm"].values)
            q_m, q_se, _ = flyvbjerg_petersen(eq["q_native"].values)
            rmsd_m, _, _ = flyvbjerg_petersen(eq["rmsd_nm"].values)
            rg_reps.append(rg_m)
            q_reps.append(q_m)
            rmsd_reps.append(rmsd_m)

            if T == 300 and s == 42:
                # Check canonical kinetic energy variance at 300 K
                n_atoms = pd.read_csv(os.path.join(sub, "rmsf.csv")).shape[0]
                k_var_sim = float(np.var(eq["k_kin"].values, ddof=1))
                # Exact heavy-atom DOF computed from PDB line count
                n_heavy = sum(1 for ln in open(pdb_path) if ln.startswith("ATOM  ") and not ln[76:78].strip().startswith("H"))
                k_var_theory = 0.5 * (3 * n_heavy - 3) * (KB * T) ** 2
                print(f"[NVT Check 300K] Var(K) sim={k_var_sim:.2f} vs theory={k_var_theory:.2f} "
                      f"(ratio={k_var_sim / k_var_theory:.3f})")

        row = {
            "temp_k": T,
            "cpp_rg_mean": np.mean(rg_reps), "cpp_rg_se": np.std(rg_reps, ddof=1) / np.sqrt(len(seeds)),
            "cpp_q_mean": np.mean(q_reps),   "cpp_q_se": np.std(q_reps, ddof=1) / np.sqrt(len(seeds)),
            "cpp_rmsd_mean": np.mean(rmsd_reps),
        }

        if run_openmm_flag:
            omm_dir = os.path.join(out_root, f"openmm_T{T}")
            subprocess.run([
                "python", "validation_openmm/run_openmm_baseline.py",
                "--pdb-id", "1L2Y", "--out", omm_dir, "--temp", str(T),
                "--steps", "20000", "--save-every", "40", "--seed", "42"
            ], check=True)
            odf = pd.read_csv(os.path.join(omm_dir, "energies.csv"))
            oeq = odf.iloc[len(odf) // 5:]
            row["omm_rg_mean"], row["omm_rg_se"], _ = flyvbjerg_petersen(oeq["rg_nm"].values)
            row["omm_q_mean"], row["omm_q_se"], _ = flyvbjerg_petersen(oeq["q_native"].values)

        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_root, "thermal_comparison_summary.csv"), index=False)

    # Compare 300 K per-residue RMSF against OpenMM
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=300)
    axes[0].errorbar(summary["temp_k"], summary["cpp_rg_mean"], yerr=summary["cpp_rg_se"], fmt="o-", label="BioDynamics-3D")
    if run_openmm_flag:
        axes[0].errorbar(summary["temp_k"], summary["omm_rg_mean"], yerr=summary["omm_rg_se"], fmt="s--", label="OpenMM (ff14SB/OBC2)")
    axes[0].set_xlabel("Temperature (K)")
    axes[0].set_ylabel("Radius of Gyration $R_g$ (nm)")
    axes[0].set_title("Global Compactness vs. T")
    axes[0].legend(frameon=False)

    axes[1].errorbar(summary["temp_k"], summary["cpp_q_mean"], yerr=summary["cpp_q_se"], fmt="o-", label="BioDynamics-3D")
    if run_openmm_flag:
        axes[1].errorbar(summary["temp_k"], summary["omm_q_mean"], yerr=summary["omm_q_se"], fmt="s--", label="OpenMM (ff14SB/OBC2)")
    axes[1].set_xlabel("Temperature (K)")
    axes[1].set_ylabel("Native Contact Fraction $Q(T)$")
    axes[1].set_title("Thermal Melting Curve")

    cpp_rmsf = pd.read_csv(os.path.join(out_root, "cpp_T300_s42", "rmsf.csv"))
    axes[2].plot(cpp_rmsf["res_id"], cpp_rmsf["rmsf_nm"], "o-", label="BioDynamics-3D")
    if run_openmm_flag:
        omm_rmsf = pd.read_csv(os.path.join(out_root, "openmm_T300", "rmsf.csv"))
        merged = pd.merge(cpp_rmsf, omm_rmsf, on="res_id", suffixes=("_cpp", "_omm"))
        r_val, _ = pearsonr(merged["rmsf_nm_cpp"], merged["rmsf_nm_omm"])
        rho_val, _ = spearmanr(merged["rmsf_nm_cpp"], merged["rmsf_nm_omm"])
        axes[2].plot(omm_rmsf["res_id"], omm_rmsf["rmsf_nm"], "s--", label=f"OpenMM (r={r_val:.2f}, $\\rho$={rho_val:.2f})")
    axes[2].set_xlabel("Residue Index")
    axes[2].set_ylabel("RMSF (nm)")
    axes[2].set_title("Per-Residue Flexibility (300 K)")
    axes[2].legend(frameon=False)

    fig.tight_layout()
    fig.savefig(os.path.join(out_root, "fig2_openmm_validation.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    exe = os.path.join("engine_cpp", "biodynamics_md.exe" if os.name == "nt" else "biodynamics_md")

    # Ensure 1L2Y clean PDB exists via baseline script helper
    from run_openmm_baseline import download_pdb, clean_first_model_pdb
    download_pdb("1L2Y", "data/1L2Y_raw.pdb")
    clean_first_model_pdb("data/1L2Y_raw.pdb", "data/1L2Y_clean.pdb")

    # 1. Automated physics unit verification
    run_cpp(exe, ["--pdb", "data/1L2Y_clean.pdb", "--verify"])

    # 2. NVE convergence log-log test
    slope = experiment_nve_convergence(exe, "data/1L2Y_clean.pdb", "results")
    print(f"[NVE Check] Velocity Verlet log-log convergence slope = {slope:.3f} (ideal: 2.000)")

    # 3. Thermal stability + OpenMM comparison (set run_openmm_flag=False if OpenMM is not yet installed)
    experiment_thermal_and_openmm(exe, "data/1L2Y_clean.pdb", "results", run_openmm_flag=True)
    print("All benchmarks complete. Figures saved in ./results/")
