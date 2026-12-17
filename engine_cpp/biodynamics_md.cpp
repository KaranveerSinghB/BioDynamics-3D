#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

constexpr double KB = 0.008314462618;   // kJ / (mol * K)
constexpr double KE = 138.935458;       // kJ * nm / (mol * e^2)
constexpr double PI = 3.14159265358979323846;

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    double dot(const Vec3& o) const { return x * o.x + y * o.y + z * o.z; }
    double norm2() const { return x * x + y * y + z * z; }
    double norm() const { return std::sqrt(norm2()); }
};

struct Atom {
    int id;
    int res_id;
    std::string name;
    std::string res_name;
    std::string elem;
    bool is_ligand;
    double mass;
    double charge;
    double sigma;
    double epsilon;
};

struct Bond {
    int i, j;
    double r0, k;
};

struct NativeContact {
    int i, j;
    double r0;
};

struct Config {
    std::string pdb_path = "";
    std::string out_dir = "results";
    std::string ensemble = "nvt";       // nvt | nve
    std::string integrator = "baoab";   // baoab | verlet | rk4
    double dt = 0.002;                  // ps (2 fs)
    int steps = 25000;
    int save_every = 50;
    int xyz_every = 250;
    double temp = 300.0;                // K
    double gamma = 1.0;                 // ps^-1 (friction)
    double ionic = 0.15;                // M
    double dielectric = 78.4;           // relative permittivity
    double lj_scale = 1.0;              // scaling factor for vdW well depth
    double r_on = 0.9;                  // nm
    double r_cut = 1.2;                 // nm
    unsigned int seed = 42;
    bool verify_only = false;
    bool perturb_init = false;
};

struct EnergyTerms {
    double u_bond = 0.0;
    double u_lj = 0.0;
    double u_elec = 0.0;
    double e_bind_lj = 0.0;
    double e_bind_elec = 0.0;
    int lig_contacts = 0;
    double total_pot() const { return u_bond + u_lj + u_elec; }
};

static std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

static void assign_atom_params(Atom& a) {
    if (a.elem == "C")      { a.mass = 12.011; a.sigma = 0.340; a.epsilon = 0.360; }
    else if (a.elem == "N") { a.mass = 14.007; a.sigma = 0.325; a.epsilon = 0.711; }
    else if (a.elem == "O") { a.mass = 15.999; a.sigma = 0.296; a.epsilon = 0.879; }
    else if (a.elem == "S") { a.mass = 32.060; a.sigma = 0.356; a.epsilon = 1.046; }
    else if (a.elem == "P") { a.mass = 30.974; a.sigma = 0.374; a.epsilon = 0.837; }
    else                    { a.mass = 12.011; a.sigma = 0.340; a.epsilon = 0.360; }

    a.charge = 0.0;
    if (a.name == "O" || a.name == "OD1" || a.name == "OD2" || a.name == "OE1" || a.name == "OE2") {
        a.charge = -0.50;
    } else if (a.name == "C" || a.name == "CG" || a.name == "CD") {
        a.charge = 0.45;
    } else if (a.name == "N") {
        a.charge = -0.35;
    } else if (a.name == "NZ" || a.name == "NH1" || a.name == "NH2") {
        a.charge = 0.50;
    } else if (a.is_ligand) {
        if (a.elem == "O") a.charge = -0.45;
        else if (a.elem == "N") a.charge = 0.35;
        else if (a.elem == "C") a.charge = 0.05;
    }
}

class MDSystem {
public:
    std::vector<Atom> atoms;
    std::vector<Vec3> pos, ref_pos, vel, force;
    std::vector<Bond> bonds;
    std::vector<NativeContact> native_contacts;
    std::vector<std::pair<int, int>> nb_pairs;
    Config cfg;

    double kappa = 0.0;
    bool has_ligand = false;

    void update_debye_kappa() {
        double ratio = (78.4 / std::max(1.0, cfg.dielectric)) * (300.0 / std::max(1.0, cfg.temp));
        kappa = 3.29 * std::sqrt(std::max(0.0, cfg.ionic) * ratio);
    }

    void build_preset_helix_ligand() {
        atoms.clear();
        pos.clear();
        int n_res = 20;
        for (int r = 0; r < n_res; ++r) {
            double theta = r * (100.0 * PI / 180.0);
            double z = r * 0.15;
            double rad = 0.23;
            Vec3 ca = {rad * std::cos(theta), rad * std::sin(theta), z};
            Vec3 c_carb = {rad * std::cos(theta + 0.35), rad * std::sin(theta + 0.35), z + 0.07};
            Vec3 o_carb = {(rad + 0.12) * std::cos(theta + 0.35), (rad + 0.12) * std::sin(theta + 0.35), z + 0.07};
            Vec3 n_amide = {rad * std::cos(theta - 0.35), rad * std::sin(theta - 0.35), z - 0.06};

            auto push = [&](const std::string& nm, const std::string& el, Vec3 p) {
                Atom a;
                a.id = static_cast<int>(atoms.size()) + 1;
                a.res_id = r + 1;
                a.res_name = (r % 5 == 0) ? "ASP" : (r % 5 == 2 ? "LYS" : "ALA");
                a.name = nm;
                a.elem = el;
                a.is_ligand = false;
                assign_atom_params(a);
                atoms.push_back(a);
                pos.push_back(p);
            };
            push("N", "N", n_amide);
            push("CA", "C", ca);
            push("C", "C", c_carb);
            push("O", "O", o_carb);
        }

        // Docked 6-atom polar ligand near helix groove
        std::vector<std::tuple<std::string, std::string, Vec3>> lig_atoms = {
            {"C1", "C", {0.58, 0.00, 1.35}},
            {"C2", "C", {0.72, 0.08, 1.35}},
            {"C3", "C", {0.72, 0.22, 1.35}},
            {"C4", "C", {0.58, 0.30, 1.35}},
            {"N1", "N", {0.46, 0.15, 1.35}},
            {"O1", "O", {0.84, 0.00, 1.35}}
        };
        for (const auto& [nm, el, p] : lig_atoms) {
            Atom a;
            a.id = static_cast<int>(atoms.size()) + 1;
            a.res_id = n_res + 1;
            a.res_name = "LIG";
            a.name = nm;
            a.elem = el;
            a.is_ligand = true;
            assign_atom_params(a);
            atoms.push_back(a);
            pos.push_back(p);
        }
        finalize_topology();
    }

    bool load_pdb(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) return false;
        atoms.clear();
        pos.clear();
        std::string line;
        while (std::getline(fin, line)) {
            if (line.size() < 54) continue;
            std::string rec = trim(line.substr(0, 6));
            if (rec != "ATOM" && rec != "HETATM") continue;
            std::string resn = trim(line.substr(17, 3));
            if (resn == "HOH" || resn == "WAT") continue;

            std::string aname = trim(line.substr(12, 4));
            std::string elem = (line.size() >= 78) ? trim(line.substr(76, 2)) : "";
            if (elem.empty()) {
                for (char ch : aname) {
                    if (std::isalpha(static_cast<unsigned char>(ch))) {
                        elem = std::string(1, ch);
                        break;
                    }
                }
            }
            if (elem == "H") continue; // Heavy-atom representation

            Atom a;
            a.id = static_cast<int>(atoms.size()) + 1;
            a.name = aname;
            a.res_name = resn;
            a.res_id = std::stoi(trim(line.substr(22, 4)));
            a.elem = elem;
            a.is_ligand = (rec == "HETATM");
            assign_atom_params(a);

            double x = std::stod(line.substr(30, 8)) * 0.1; // Angstrom -> nm
            double y = std::stod(line.substr(38, 8)) * 0.1;
            double z = std::stod(line.substr(46, 8)) * 0.1;
            atoms.push_back(a);
            pos.push_back({x, y, z});
        }
        if (atoms.empty()) return false;
        finalize_topology();
        return true;
    }

    void finalize_topology() {
        int n = static_cast<int>(atoms.size());
        has_ligand = false;
        for (const auto& a : atoms) if (a.is_ligand) has_ligand = true;

        // Center coordinates
        Vec3 com{0, 0, 0};
        double tot_m = 0.0;
        for (int i = 0; i < n; ++i) {
            com += pos[i] * atoms[i].mass;
            tot_m += atoms[i].mass;
        }
        com = com * (1.0 / tot_m);
        for (int i = 0; i < n; ++i) pos[i] -= com;

        ref_pos = pos;
        vel.assign(n, {0, 0, 0});
        force.assign(n, {0, 0, 0});

        // 1-2 Covalent bonds (distance < 0.195 nm within same molecule class)
        bonds.clear();
        std::vector<std::vector<int>> adj(n);
        std::set<std::pair<int, int>> excluded;

        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (atoms[i].is_ligand != atoms[j].is_ligand) continue;
                double d = (pos[i] - pos[j]).norm();
                if (d > 0.05 && d < 0.195) {
                    bonds.push_back({i, j, d, 25000.0});
                    adj[i].push_back(j);
                    adj[j].push_back(i);
                    excluded.insert({i, j});
                }
            }
        }

        // 1-3 Urey-Bradley angle restraints
        std::set<std::pair<int, int>> added_13;
        for (int center = 0; center < n; ++center) {
            const auto& nbrs = adj[center];
            for (size_t a = 0; a < nbrs.size(); ++a) {
                for (size_t b = a + 1; b < nbrs.size(); ++b) {
                    int u = std::min(nbrs[a], nbrs[b]);
                    int v = std::max(nbrs[a], nbrs[b]);
                    if (!excluded.count({u, v}) && !added_13.count({u, v})) {
                        double d = (pos[u] - pos[v]).norm();
                        bonds.push_back({u, v, d, 4500.0});
                        added_13.insert({u, v});
                        excluded.insert({u, v});
                    }
                }
            }
        }

        // Native contacts (non-bonded pairs with |res_i - res_j| >= 3 and r0 < 0.60 nm)
        native_contacts.clear();
        nb_pairs.clear();
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                if (excluded.count({i, j})) continue;
                nb_pairs.push_back({i, j});
                if (!atoms[i].is_ligand && !atoms[j].is_ligand &&
                    std::abs(atoms[i].res_id - atoms[j].res_id) >= 3) {
                    double d = (pos[i] - pos[j]).norm();
                    if (d < 0.60) native_contacts.push_back({i, j, d});
                }
            }
        }
        update_debye_kappa();
    }

    void init_velocities(unsigned int seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> norm(0.0, 1.0);
        int n = static_cast<int>(atoms.size());

        if (cfg.perturb_init) {
            for (int i = 0; i < n; ++i) {
                pos[i].x += 0.015 * norm(rng);
                pos[i].y += 0.015 * norm(rng);
                pos[i].z += 0.015 * norm(rng);
            }
        }

        Vec3 p_tot{0, 0, 0};
        double m_tot = 0.0;
        for (int i = 0; i < n; ++i) {
            double sd = std::sqrt(KB * cfg.temp / atoms[i].mass);
            vel[i] = {sd * norm(rng), sd * norm(rng), sd * norm(rng)};
            p_tot += vel[i] * atoms[i].mass;
            m_tot += atoms[i].mass;
        }
        Vec3 v_cm = p_tot * (1.0 / m_tot);
        for (int i = 0; i < n; ++i) vel[i] -= v_cm;

        // Rescale initial velocities to exact target temperature
        double k_cur = kinetic_energy(vel);
        double dof = std::max(1.0, 3.0 * n - 3.0);
        double k_target = 0.5 * dof * KB * cfg.temp;
        if (k_cur > 1e-12) {
            double scale = std::sqrt(k_target / k_cur);
            for (int i = 0; i < n; ++i) vel[i] = vel[i] * scale;
        }
    }

    double kinetic_energy(const std::vector<Vec3>& v) const {
        double k = 0.0;
        for (size_t i = 0; i < atoms.size(); ++i) {
            k += 0.5 * atoms[i].mass * v[i].norm2();
        }
        return k;
    }

    double temperature(double k_kin) const {
        double dof = std::max(1.0, 3.0 * static_cast<double>(atoms.size()) - 3.0);
        return (2.0 * k_kin) / (dof * KB);
    }

    EnergyTerms compute_forces(const std::vector<Vec3>& x, std::vector<Vec3>& f) const {
        int n = static_cast<int>(atoms.size());
        f.assign(n, {0, 0, 0});
        EnergyTerms E;

        // Bonded + 1-3 restraints
        for (const auto& b : bonds) {
            Vec3 dr = x[b.i] - x[b.j];
            double r = dr.norm();
            if (r < 1e-12) continue;
            double diff = r - b.r0;
            E.u_bond += 0.5 * b.k * diff * diff;
            Vec3 fij = dr * (-b.k * diff / r);
            f[b.i] += fij;
            f[b.j] -= fij;
        }

        // Non-bonded C^2-switched LJ + Debye-Huckel
        double r_on = cfg.r_on;
        double r_cut = cfg.r_cut;
        double r_cut2 = r_cut * r_cut;
        double inv_span = 1.0 / (r_cut - r_on);
        double coul_pref = KE / cfg.dielectric;

        for (const auto& [i, j] : nb_pairs) {
            Vec3 dr = x[i] - x[j];
            double r2 = dr.norm2();
            if (r2 >= r_cut2 || r2 < 1e-10) continue;
            double r = std::sqrt(r2);
            double inv_r = 1.0 / r;

            double sw = 1.0, dsw_dr = 0.0;
            if (r > r_on) {
                double u = (r - r_on) * inv_span;
                double u2 = u * u;
                double u3 = u2 * u;
                sw = 1.0 - 10.0 * u3 + 15.0 * u3 * u - 6.0 * u3 * u2;
                double om = 1.0 - u;
                dsw_dr = -30.0 * u2 * om * om * inv_span;
            }

            // Lennard-Jones
            double sig = 0.5 * (atoms[i].sigma + atoms[j].sigma);
            double eps = cfg.lj_scale * std::sqrt(atoms[i].epsilon * atoms[j].epsilon);
            double sr = sig * inv_r;
            double sr2 = sr * sr;
            double sr6 = sr2 * sr2 * sr2;
            double sr12 = sr6 * sr6;
            double u_lj = 4.0 * eps * (sr12 - sr6);
            double du_lj = 4.0 * eps * (-12.0 * sr12 + 6.0 * sr6) * inv_r;

            // Debye-Huckel electrostatics
            double qq = atoms[i].charge * atoms[j].charge;
            double u_el = 0.0, du_el = 0.0;
            if (std::abs(qq) > 1e-12) {
                u_el = coul_pref * qq * inv_r * std::exp(-kappa * r);
                du_el = -u_el * (inv_r + kappa);
            }

            double u_lj_sw = sw * u_lj;
            double u_el_sw = sw * u_el;
            E.u_lj += u_lj_sw;
            E.u_elec += u_el_sw;

            if (atoms[i].is_ligand != atoms[j].is_ligand) {
                E.e_bind_lj += u_lj_sw;
                E.e_bind_elec += u_el_sw;
                if (r < 0.45) E.lig_contacts++;
            }

            double dU_dr = dsw_dr * (u_lj + u_el) + sw * (du_lj + du_el);
            Vec3 fij = dr * (-dU_dr * inv_r);
            f[i] += fij;
            f[j] -= fij;
        }
        return E;
    }

    EnergyTerms step_verlet() {
        double dt = cfg.dt;
        int n = static_cast<int>(atoms.size());
        for (int i = 0; i < n; ++i) {
            vel[i] += force[i] * (0.5 * dt / atoms[i].mass);
            pos[i] += vel[i] * dt;
        }
        EnergyTerms E = compute_forces(pos, force);
        for (int i = 0; i < n; ++i) {
            vel[i] += force[i] * (0.5 * dt / atoms[i].mass);
        }
        return E;
    }

    EnergyTerms step_baoab(std::mt19937& rng, std::normal_distribution<double>& norm) {
        double dt = cfg.dt;
        double c1 = std::exp(-cfg.gamma * dt);
        double c2 = std::sqrt(std::max(0.0, 1.0 - c1 * c1));
        int n = static_cast<int>(atoms.size());

        for (int i = 0; i < n; ++i) {
            vel[i] += force[i] * (0.5 * dt / atoms[i].mass);    // B
            pos[i] += vel[i] * (0.5 * dt);                      // A
            double s = c2 * std::sqrt(KB * cfg.temp / atoms[i].mass);
            vel[i].x = c1 * vel[i].x + s * norm(rng);           // O
            vel[i].y = c1 * vel[i].y + s * norm(rng);
            vel[i].z = c1 * vel[i].z + s * norm(rng);
            pos[i] += vel[i] * (0.5 * dt);                      // A
        }
        EnergyTerms E = compute_forces(pos, force);
        for (int i = 0; i < n; ++i) {
            vel[i] += force[i] * (0.5 * dt / atoms[i].mass);    // B
        }
        return E;
    }

    EnergyTerms step_rk4() {
        double dt = cfg.dt;
        int n = static_cast<int>(atoms.size());
        std::vector<Vec3> x_tmp(n), v_tmp(n), f_tmp(n);
        std::vector<Vec3> kx1(n), kv1(n), kx2(n), kv2(n), kx3(n), kv3(n), kx4(n), kv4(n);

        for (int i = 0; i < n; ++i) {
            kx1[i] = vel[i];
            kv1[i] = force[i] * (1.0 / atoms[i].mass);
            x_tmp[i] = pos[i] + kx1[i] * (0.5 * dt);
            v_tmp[i] = vel[i] + kv1[i] * (0.5 * dt);
        }
        compute_forces(x_tmp, f_tmp);
        for (int i = 0; i < n; ++i) {
            kx2[i] = v_tmp[i];
            kv2[i] = f_tmp[i] * (1.0 / atoms[i].mass);
            x_tmp[i] = pos[i] + kx2[i] * (0.5 * dt);
            v_tmp[i] = vel[i] + kv2[i] * (0.5 * dt);
        }
        compute_forces(x_tmp, f_tmp);
        for (int i = 0; i < n; ++i) {
            kx3[i] = v_tmp[i];
            kv3[i] = f_tmp[i] * (1.0 / atoms[i].mass);
            x_tmp[i] = pos[i] + kx3[i] * dt;
            v_tmp[i] = vel[i] + kv3[i] * dt;
        }
        compute_forces(x_tmp, f_tmp);
        for (int i = 0; i < n; ++i) {
            kx4[i] = v_tmp[i];
            kv4[i] = f_tmp[i] * (1.0 / atoms[i].mass);
            pos[i] += (kx1[i] + kx2[i] * 2.0 + kx3[i] * 2.0 + kx4[i]) * (dt / 6.0);
            vel[i] += (kv1[i] + kv2[i] * 2.0 + kv3[i] * 2.0 + kv4[i]) * (dt / 6.0);
        }
        return compute_forces(pos, force);
    }

    double radius_of_gyration() const {
        Vec3 com{0, 0, 0};
        double m_tot = 0.0;
        for (size_t i = 0; i < atoms.size(); ++i) {
            if (atoms[i].is_ligand) continue;
            com += pos[i] * atoms[i].mass;
            m_tot += atoms[i].mass;
        }
        if (m_tot <= 0.0) return 0.0;
        com = com * (1.0 / m_tot);
        double rg2 = 0.0;
        for (size_t i = 0; i < atoms.size(); ++i) {
            if (atoms[i].is_ligand) continue;
            rg2 += atoms[i].mass * (pos[i] - com).norm2();
        }
        return std::sqrt(rg2 / m_tot);
    }

    double fraction_native_contacts() const {
        if (native_contacts.empty()) return 1.0;
        double sum = 0.0;
        for (const auto& nc : native_contacts) {
            double r = (pos[nc.i] - pos[nc.j]).norm();
            double val = 1.0 / (1.0 + std::exp(50.0 * (r - 1.5 * nc.r0)));
            sum += val;
        }
        return sum / static_cast<double>(native_contacts.size());
    }

    // Exact Horn-quaternion Kabsch superposition (protein heavy atoms)
    double kabsch_rmsd(std::vector<Vec3>& aligned_out) const {
        std::vector<int> idx;
        for (size_t i = 0; i < atoms.size(); ++i) {
            if (!atoms[i].is_ligand) idx.push_back(static_cast<int>(i));
        }
        int m = static_cast<int>(idx.size());
        aligned_out = pos;
        if (m < 3) return 0.0;

        Vec3 cx{0, 0, 0}, cy{0, 0, 0};
        for (int i : idx) { cx += pos[i]; cy += ref_pos[i]; }
        cx = cx * (1.0 / m);
        cy = cy * (1.0 / m);

        double S[3][3] = {{0}};
        double x_norm2 = 0.0, y_norm2 = 0.0;
        for (int i : idx) {
            Vec3 a = pos[i] - cx;
            Vec3 b = ref_pos[i] - cy;
            x_norm2 += a.norm2();
            y_norm2 += b.norm2();
            S[0][0] += a.x * b.x; S[0][1] += a.x * b.y; S[0][2] += a.x * b.z;
            S[1][0] += a.y * b.x; S[1][1] += a.y * b.y; S[1][2] += a.y * b.z;
            S[2][0] += a.z * b.x; S[2][1] += a.z * b.y; S[2][2] += a.z * b.z;
        }

        double M[4][4] = {
            { S[0][0] + S[1][1] + S[2][2],  S[1][2] - S[2][1],             S[2][0] - S[0][2],             S[0][1] - S[1][0] },
            { S[1][2] - S[2][1],            S[0][0] - S[1][1] - S[2][2],   S[0][1] + S[1][0],             S[2][0] + S[0][2] },
            { S[2][0] - S[0][2],            S[0][1] + S[1][0],            -S[0][0] + S[1][1] - S[2][2],   S[1][2] + S[2][1] },
            { S[0][1] - S[1][0],            S[2][0] + S[0][2],             S[1][2] + S[2][1],            -S[0][0] - S[1][1] + S[2][2] }
        };
        double V[4][4] = {{1,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}};

        for (int iter = 0; iter < 50; ++iter) {
            int p = 0, q = 1;
            double max_off = std::abs(M[0][1]);
            for (int r = 0; r < 4; ++r)
                for (int c = r + 1; c < 4; ++c)
                    if (std::abs(M[r][c]) > max_off) { max_off = std::abs(M[r][c]); p = r; q = c; }
            if (max_off < 1e-13) break;
            double phi = 0.5 * std::atan2(2.0 * M[p][q], M[q][q] - M[p][p]);
            double cs = std::cos(phi), sn = std::sin(phi);
            double Mpp = M[p][p], Mqq = M[q][q], Mpq = M[p][q];
            M[p][p] = cs * cs * Mpp - 2.0 * sn * cs * Mpq + sn * sn * Mqq;
            M[q][q] = sn * sn * Mpp + 2.0 * sn * cs * Mpq + cs * cs * Mqq;
            M[p][q] = M[q][p] = 0.0;
            for (int k = 0; k < 4; ++k) {
                if (k == p || k == q) continue;
                double Mkp = M[k][p], Mkq = M[k][q];
                M[k][p] = M[p][k] = cs * Mkp - sn * Mkq;
                M[k][q] = M[q][k] = sn * Mkp + cs * Mkq;
            }
            for (int k = 0; k < 4; ++k) {
                double Vkp = V[k][p], Vkq = V[k][q];
                V[k][p] = cs * Vkp - sn * Vkq;
                V[k][q] = sn * Vkp + cs * Vkq;
            }
        }

        int best = 0;
        for (int k = 1; k < 4; ++k) if (M[k][k] > M[best][best]) best = k;
        double w = V[0][best], qx = V[1][best], qy = V[2][best], qz = V[3][best];

        double R[3][3] = {
            {1 - 2*(qy*qy + qz*qz), 2*(qx*qy - w*qz),     2*(qx*qz + w*qy)},
            {2*(qx*qy + w*qz),      1 - 2*(qx*qx + qz*qz), 2*(qy*qz - w*qx)},
            {2*(qx*qz - w*qy),      2*(qy*qz + w*qx),     1 - 2*(qx*qx + qy*qy)}
        };

        for (size_t i = 0; i < atoms.size(); ++i) {
            Vec3 a = pos[i] - cx;
            aligned_out[i] = {
                R[0][0]*a.x + R[0][1]*a.y + R[0][2]*a.z + cy.x,
                R[1][0]*a.x + R[1][1]*a.y + R[1][2]*a.z + cy.y,
                R[2][0]*a.x + R[2][1]*a.y + R[2][2]*a.z + cy.z
            };
        }
        double val = (x_norm2 + y_norm2 - 2.0 * M[best][best]) / static_cast<double>(m);
        return std::sqrt(std::max(0.0, val));
    }

    void run_verification() {
        std::cout << "=== BioDynamics-3D Automated Physics Verification ===\n";
        std::vector<Vec3> f_ana;
        compute_forces(pos, f_ana);

        // 1. Finite-difference gradient check
        double eps = 1e-6;
        double max_abs_err = 0.0, max_rel_err = 0.0;
        std::vector<Vec3> x_mod = pos, f_dummy;
        int check_n = std::min(static_cast<int>(atoms.size()), 40);
        for (int i = 0; i < check_n; ++i) {
            for (int d = 0; d < 3; ++d) {
                double& coord = (d == 0) ? x_mod[i].x : (d == 1 ? x_mod[i].y : x_mod[i].z);
                double orig = coord;
                coord = orig + eps;
                double up = compute_forces(x_mod, f_dummy).total_pot();
                coord = orig - eps;
                double um = compute_forces(x_mod, f_dummy).total_pot();
                coord = orig;

                double f_num = -(up - um) / (2.0 * eps);
                double f_val = (d == 0) ? f_ana[i].x : (d == 1 ? f_ana[i].y : f_ana[i].z);
                double err = std::abs(f_val - f_num);
                max_abs_err = std::max(max_abs_err, err);
                double denom = std::max(1.0, std::abs(f_num));
                max_rel_err = std::max(max_rel_err, err / denom);
            }
        }
        std::cout << "[1] Finite-Diff Gradient Check : max_abs=" << std::scientific << max_abs_err
                  << " kJ/(mol*nm), max_rel=" << max_rel_err
                  << (max_rel_err < 1e-5 ? " [PASS]\n" : " [FAIL]\n");

        // 2. Newton's 3rd Law (net force = 0)
        Vec3 net_f{0, 0, 0};
        for (const auto& fi : f_ana) net_f += fi;
        std::cout << "[2] Net Force Conservation     : ||sum F||=" << net_f.norm()
                  << (net_f.norm() < 1e-9 ? " [PASS]\n" : " [FAIL]\n");

        // 3. Velocity Verlet Time-Reversibility
        init_velocities(cfg.seed);
        std::vector<Vec3> x0 = pos, v0 = vel;
        compute_forces(pos, force);
        cfg.dt = 0.0005;
        for (int s = 0; s < 100; ++s) step_verlet();
        for (auto& vi : vel) vi = vi * -1.0;
        for (int s = 0; s < 100; ++s) step_verlet();
        double rev_err = 0.0;
        for (size_t i = 0; i < pos.size(); ++i) rev_err = std::max(rev_err, (pos[i] - x0[i]).norm());
        std::cout << "[3] Verlet Time-Reversibility  : max_pos_err=" << rev_err << " nm"
                  << (rev_err < 1e-7 ? " [PASS]\n" : " [FAIL]\n");
    }
};

int main(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
        if (arg == "--pdb") cfg.pdb_path = next();
        else if (arg == "--out") cfg.out_dir = next();
        else if (arg == "--ensemble") cfg.ensemble = next();
        else if (arg == "--integrator") cfg.integrator = next();
        else if (arg == "--dt") cfg.dt = std::stod(next());
        else if (arg == "--steps") cfg.steps = std::stoi(next());
        else if (arg == "--save-every") cfg.save_every = std::stoi(next());
        else if (arg == "--xyz-every") cfg.xyz_every = std::stoi(next());
        else if (arg == "--temp") cfg.temp = std::stod(next());
        else if (arg == "--gamma") cfg.gamma = std::stod(next());
        else if (arg == "--ionic") cfg.ionic = std::stod(next());
        else if (arg == "--dielectric") cfg.dielectric = std::stod(next());
        else if (arg == "--lj-scale") cfg.lj_scale = std::stod(next());
        else if (arg == "--seed") cfg.seed = static_cast<unsigned int>(std::stoul(next()));
        else if (arg == "--verify") cfg.verify_only = true;
        else if (arg == "--perturb") cfg.perturb_init = true;
    }

    MDSystem sys;
    sys.cfg = cfg;
    if (!cfg.pdb_path.empty()) {
        if (!sys.load_pdb(cfg.pdb_path)) {
            std::cerr << "Error: could not load PDB: " << cfg.pdb_path << "\n";
            return 1;
        }
    } else {
        sys.build_preset_helix_ligand();
    }

    if (cfg.verify_only) {
        sys.run_verification();
        return 0;
    }

    sys.init_velocities(cfg.seed);
    EnergyTerms E = sys.compute_forces(sys.pos, sys.force);

    std::ofstream fe(cfg.out_dir + "/energies.csv");
    std::ofstream fxyz(cfg.out_dir + "/trajectory.xyz");
    fe << "step,time_ps,u_bond,u_lj,u_elec,u_pot,k_kin,e_tot,temp_k,rg_nm,rmsd_nm,q_native,e_bind_lj,e_bind_elec,e_bind_tot,lig_contacts\n";
    fe << std::fixed << std::setprecision(6);

    std::mt19937 rng(cfg.seed + 101);
    std::normal_distribution<double> norm(0.0, 1.0);

    std::vector<Vec3> aligned;
    std::vector<Vec3> mean_pos(sys.atoms.size(), {0, 0, 0});
    std::vector<std::vector<Vec3>> saved_aligned;
    int rmsf_frames = 0;

    for (int step = 0; step <= cfg.steps; ++step) {
        if (step % cfg.save_every == 0) {
            double k_kin = sys.kinetic_energy(sys.vel);
            double u_pot = E.total_pot();
            double e_tot = u_pot + k_kin;
            double temp_k = sys.temperature(k_kin);
            double rg = sys.radius_of_gyration();
            double rmsd = sys.kabsch_rmsd(aligned);
            double qnat = sys.fraction_native_contacts();

            fe << step << "," << (step * cfg.dt) << ","
               << E.u_bond << "," << E.u_lj << "," << E.u_elec << "," << u_pot << ","
               << k_kin << "," << e_tot << "," << temp_k << "," << rg << "," << rmsd << ","
               << qnat << "," << E.e_bind_lj << "," << E.e_bind_elec << ","
               << (E.e_bind_lj + E.e_bind_elec) << "," << E.lig_contacts << "\n";

            if (step >= cfg.steps / 5) { // Discard first 20% equilibration for RMSF
                for (size_t i = 0; i < sys.atoms.size(); ++i) mean_pos[i] += aligned[i];
                saved_aligned.push_back(aligned);
                rmsf_frames++;
            }
        }

        if (cfg.xyz_every > 0 && step % cfg.xyz_every == 0) {
            fxyz << sys.atoms.size() << "\n"
                 << "step=" << step << " time_ps=" << (step * cfg.dt) << "\n";
            for (size_t i = 0; i < sys.atoms.size(); ++i) {
                fxyz << sys.atoms[i].elem << " "
                     << std::fixed << std::setprecision(4)
                     << sys.pos[i].x * 10.0 << " "
                     << sys.pos[i].y * 10.0 << " "
                     << sys.pos[i].z * 10.0 << "\n";
            }
        }

        if (step == cfg.steps) break;

        if (cfg.ensemble == "nvt") {
            E = sys.step_baoab(rng, norm);
        } else if (cfg.integrator == "rk4") {
            E = sys.step_rk4();
        } else {
            E = sys.step_verlet();
        }
    }

    // Compute per-residue RMSF
    if (rmsf_frames > 0) {
        for (auto& mp : mean_pos) mp = mp * (1.0 / rmsf_frames);
        std::map<int, std::pair<std::string, std::vector<double>>> res_sq;
        for (size_t i = 0; i < sys.atoms.size(); ++i) {
            if (sys.atoms[i].is_ligand) continue;
            double msd = 0.0;
            for (const auto& frame : saved_aligned) {
                msd += (frame[i] - mean_pos[i]).norm2();
            }
            msd /= rmsf_frames;
            res_sq[sys.atoms[i].res_id].first = sys.atoms[i].res_name;
            res_sq[sys.atoms[i].res_id].second.push_back(msd);
        }
        std::ofstream frmsf(cfg.out_dir + "/rmsf.csv");
        frmsf << "res_id,res_name,rmsf_nm\n";
        for (const auto& [rid, pair_val] : res_sq) {
            double avg_msd = 0.0;
            for (double v : pair_val.second) avg_msd += v;
            avg_msd /= pair_val.second.size();
            frmsf << rid << "," << pair_val.first << "," << std::sqrt(avg_msd) << "\n";
        }
    }
    return 0;
}
