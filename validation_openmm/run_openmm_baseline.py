import argparse
import os
import urllib.request
import numpy as np
import pandas as pd
from openmm import app, unit, LangevinMiddleIntegrator, Platform


def download_pdb(pdb_id: str, out_path: str):
    if not os.path.exists(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
        urllib.request.urlretrieve(url, out_path)
        print(f"Downloaded {pdb_id.upper()} -> {out_path}")


def clean_first_model_pdb(in_pdb: str, out_pdb: str):
    lines = []
    with open(in_pdb, "r") as f:
        for line in f:
            if line.startswith("ENDMDL"):
                break
            if line.startswith(("ATOM  ", "TER   ")):
                lines.append(line)
    lines.append("END\n")
    with open(out_pdb, "w") as f:
        f.writelines(lines)


def kabsch_align(P: np.ndarray, Q: np.ndarray):
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    P_aligned = P0 @ R.T + cQ
    rmsd = np.sqrt(np.mean(np.sum((P_aligned - Q) ** 2, axis=1)))
    return P_aligned, rmsd


def compute_rg(coords_nm: np.ndarray, masses: np.ndarray):
    com = np.average(coords_nm, axis=0, weights=masses)
    d2 = np.sum((coords_nm - com) ** 2, axis=1)
    return float(np.sqrt(np.average(d2, weights=masses)))


def run_openmm(pdb_path: str, out_dir: str, temp_k: float, steps: int,
               dt_ps: float, save_every: int, ionic_m: float, seed: int):
    os.makedirs(out_dir, exist_ok=True)
    pdb = app.PDBFile(pdb_path)
    forcefield = app.ForceField("amber14-all.xml", "implicit/obc2.xml")

    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(forcefield)

    kappa = 3.29 * np.sqrt(max(0.0, ionic_m) * (300.0 / temp_k)) / unit.nanometer
    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        implicitSolventKappa=kappa,
    )

    integrator = LangevinMiddleIntegrator(
        temp_k * unit.kelvin,
        1.0 / unit.picosecond,
        dt_ps * unit.picosecond,
    )
    integrator.setRandomNumberSeed(seed)

    try:
        platform = Platform.getPlatformByName("CUDA")
    except Exception:
        platform = Platform.getPlatformByName("CPU")

    sim = app.Simulation(modeller.topology, system, integrator, platform)
    sim.context.setPositions(modeller.positions)
    sim.minimizeEnergy(maxIterations=500)
    sim.context.setVelocitiesToTemperature(temp_k * unit.kelvin, seed)

    atoms = list(modeller.topology.atoms())
    heavy_idx = [i for i, a in enumerate(atoms) if a.element is not None and a.element.symbol != "H"]
    heavy_masses = np.array([
        system.getParticleMass(i).value_in_unit(unit.dalton) for i in heavy_idx
    ])
    res_ids = [atoms[i].residue.id for i in heavy_idx]
    res_names = [atoms[i].residue.name for i in heavy_idx]

    ref_pos = sim.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    ref_heavy = ref_pos[heavy_idx].copy()

    # Build native heavy-atom contacts (|res_i - res_j| >= 3, r0 < 0.60 nm)
    native_pairs = []
    for a_i in range(len(heavy_idx)):
        for b_i in range(a_i + 1, len(heavy_idx)):
            if abs(int(res_ids[a_i]) - int(res_ids[b_i])) >= 3:
                d = np.linalg.norm(ref_heavy[a_i] - ref_heavy[b_i])
                if d < 0.60:
                    native_pairs.append((a_i, b_i, d))

    records = []
    aligned_frames = []
    n_frames = steps // save_every

    for frame in range(n_frames + 1):
        state = sim.context.getState(getPositions=True, getEnergy=True)
        pos_nm = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        heavy_pos = pos_nm[heavy_idx]
        u_pot = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        k_kin = state.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)

        aligned, rmsd = kabsch_align(heavy_pos, ref_heavy)
        rg = compute_rg(heavy_pos, heavy_masses)

        if native_pairs:
            q_vals = [
                1.0 / (1.0 + np.exp(50.0 * (np.linalg.norm(heavy_pos[i] - heavy_pos[j]) - 1.5 * r0)))
                for i, j, r0 in native_pairs
            ]
            q_nat = float(np.mean(q_vals))
        else:
            q_nat = 1.0

        records.append({
            "step": frame * save_every,
            "time_ps": frame * save_every * dt_ps,
            "u_pot": u_pot,
            "k_kin": k_kin,
            "e_tot": u_pot + k_kin,
            "rg_nm": rg,
            "rmsd_nm": rmsd,
            "q_native": q_nat,
        })

        if frame >= n_frames // 5:
            aligned_frames.append(aligned)

        if frame < n_frames:
            sim.step(save_every)

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(out_dir, "energies.csv"), index=False)

    # Per-residue RMSF
    arr = np.stack(aligned_frames, axis=0)
    mean_xyz = arr.mean(axis=0)
    atom_msd = np.mean(np.sum((arr - mean_xyz) ** 2, axis=2), axis=0)
    res_df = pd.DataFrame({"res_id": res_ids, "res_name": res_names, "msd": atom_msd})
    rmsf_df = res_df.groupby(["res_id", "res_name"], sort=False)["msd"].mean().reset_index()
    rmsf_df["rmsf_nm"] = np.sqrt(rmsf_df["msd"])
    rmsf_df[["res_id", "res_name", "rmsf_nm"]].to_csv(os.path.join(out_dir, "rmsf.csv"), index=False)
    print(f"OpenMM run complete ({temp_k} K, seed={seed}) -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdb-id", default="1L2Y")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="results/openmm_300K")
    ap.add_argument("--temp", type=float, default=300.0)
    ap.add_argument("--steps", type=int, default=25000)
    ap.add_argument("--dt", type=float, default=0.002)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--ionic", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_pdb = os.path.join(args.data_dir, f"{args.pdb_id}_raw.pdb")
    clean_pdb = os.path.join(args.data_dir, f"{args.pdb_id}_clean.pdb")
    download_pdb(args.pdb_id, raw_pdb)
    clean_first_model_pdb(raw_pdb, clean_pdb)
    run_openmm(clean_pdb, args.out, args.temp, args.steps, args.dt, args.save_every, args.ionic, args.seed)
