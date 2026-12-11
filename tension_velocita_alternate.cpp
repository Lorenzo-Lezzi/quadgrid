#include "particles.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <map>
#include <string>
#include <filesystem>
#include <thrust/count.h>
#include <thrust/execution_policy.h>
#include <thrust/copy.h>

using qgt = quadgrid_t<vector_t<real_t>>;
using idx_t = qgt::idx_t;

int main () {
    
    try {
        std::cout << "Inizializzazione in corso con gimp e velocita alternata...\n";      
        std::string out_dir = "parallel_tensiontest_out";
        if (std::filesystem::exists(out_dir)) {
            std::filesystem::remove_all(out_dir);
        }
        std::filesystem::create_directories(out_dir);
        std::ofstream en_file(out_dir + "/energies.csv");
        if (!en_file.is_open()) {
            std::cerr << "Errore: impossibile aprire energies.csv in scrittura!\n";
            return 1;
        }

        en_file
            << "step,t_us,E_kin,E_ela,E_frac,a_crack,v_tip_ms,"
            "n_broken,disp_y,applied_load\n";

        en_file << std::scientific << std::setprecision(10);
    
        // Parametri numerici
        const double h = 0.004; 
        const double alpha_flip = 0.95;  

        // Parametri fisici
        const double E = 210.0;
        const double nu = 0.3;
        const double rho = 0.001;
        const double Gc = 0.0027;

        const double lambda_lame = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
        const double mu_lame = E / (2.0 * (1.0 + nu));

        // Griglia
        double Lx = 1.0;   
        double Ly = 1.0;   
        const double hx = h, hy = h;

        const int n_cells_x = static_cast<int>(std::lround(Lx / hx));
        const int n_cells_y = static_cast<int>(std::lround(Ly / hy));

        // Allineamento della fisica alla griglia numerica
        Lx = n_cells_x * hx;
        Ly = n_cells_y * hy;

        const int n_cols = n_cells_x + 10;
        const int n_rows = n_cells_y + 10;
        const double offset_x = 5.0 * hx;
        const double offset_y = 5.0 * hy;

        const double l0 = 0.00750; 
        const double kf = 1e-6;

        // Definizione dt
        const double dt = 2.25e-6;
        double t_active = 0.0;
  
        const double t_tot = 1.3; 
        const double pull_velocity_max = 0.0125;
        const double t_ramp = 0.5;
        const int num_steps = static_cast<int>(std::ceil(t_tot / dt));

        qgt grid;
        grid.set_sizes (n_rows, n_cols, hx, hy); 
        const idx_t nn = grid.num_global_nodes ();

        const idx_t num_particles_init = static_cast<idx_t>(n_cells_x) * static_cast<idx_t>(n_cells_y) * 4;

        if (qgt::gt (3, n_cols - 1, n_rows - 1, n_rows) != nn - 1) {
            std::cerr << "ERRORE indicizzazione\n";
            return 1;
        }

        // Generatori spaziali 
        const double g1 = 0.5 * (1.0 - 1.0 / std::sqrt (3.0));
        const double g2 = 0.5 * (1.0 + 1.0 / std::sqrt (3.0));
  
        int count_x = 0;
        auto x_generator = [&count_x, n_cells_x, hx, offset_x, g1, g2] () -> double {
            const int cell_idx = count_x / 4, local_idx = count_x % 4;
            const int col = cell_idx % n_cells_x;
            ++count_x;
            if (local_idx % 2 == 0) return offset_x + col * hx + hx * g1;
            else return offset_x + col * hx + hx * g2;
        };

        int count_y = 0;
        auto y_generator = [&count_y, n_cells_x, hy, offset_y, g1, g2] () -> double {
            const int cell_idx = count_y / 4, local_idx = count_y % 4;
            const int row = cell_idx / n_cells_x;
            ++count_y;
            if (local_idx < 2) return offset_y + row * hy + hy * g1;
            else return offset_y + row * hy + hy * g2;
        };

        // Creazione particelle 
        particles_t particles (num_particles_init, {"id"},
            {"mass", "area", "vx", "vy",
            "px", "py",                               
            "Lxx", "Lyy", "Lxy", "Lyx",                      
            "minus_sxx", "minus_syy", "minus_sxy",           
            "vpx", "vpy", "ax", "ay",                        
            "cp", "gcx", "gcy",                              
            "eps_xx", "eps_yy", "eps_xy",
            "sig_xx", "sig_yy", "sig_xy",
            "damage", "history"},
        grid, x_generator, y_generator);

        std::iota (particles.iprops["id"].begin (), particles.iprops["id"].end (), 0);

        const double area_p = hx * hy / 4.0;
        const double mass_p = rho * area_p;

        const double H_notch = 100.0; 
        const double notch_x_end = offset_x + 0.5 * Lx;
        const double notch_y = offset_y + 0.5 * Ly;

        // Inizializzazione dati 
        for (idx_t p = 0; p < particles.num_particles; ++p) {
            particles.dprops["mass"][p] = mass_p;
            particles.dprops["area"][p] = area_p;
            particles.dprops["vx"][p] = 0.0;  particles.dprops["vy"][p] = 0.0;
            particles.dprops["eps_xx"][p] = 0.0; particles.dprops["eps_yy"][p] = 0.0;
            particles.dprops["eps_xy"][p] = 0.0; particles.dprops["sig_xx"][p] = 0.0;
            particles.dprops["sig_yy"][p] = 0.0; particles.dprops["sig_xy"][p] = 0.0;
            particles.dprops["damage"][p] = 0.0;

            bool in_notch = (particles.x[p] <= notch_x_end) && (std::abs(particles.y[p] - notch_y) <= 0.5 * hy);
            if (in_notch) particles.dprops["history"][p] = H_notch;  
            else particles.dprops["history"][p] = 0.0;
        }

        particles.memcpy_host_to_device();

        // Inizializzazione array della griglia 
        std::map<std::string, device_vector_t<real_t>> grid_vars;
        grid_vars["gm"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["gpx"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["gpy"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["gvx"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["gvy"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["gfx"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["gfy"] = device_vector_t<real_t>(nn, 0.0);
        
        grid_vars["gax"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["gay"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["R_c"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["D_c"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["g_c"] = device_vector_t<real_t>(nn, 1.0);
        grid_vars["minus_sxx"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["minus_syy"] = device_vector_t<real_t>(nn, 0.0);
        grid_vars["minus_sxy"] = device_vector_t<real_t>(nn, 0.0);

        particles.device_grid_vars["gm"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["gpx"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["gpy"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["gvx"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["gvy"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["gfx"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["gfy"] = device_vector_t<real_t>(nn, 0.0);
        
        particles.device_grid_vars["gax"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["gay"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["R_c"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["D_c"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["g_c"] = device_vector_t<real_t>(nn, 1.0);
        particles.device_grid_vars["minus_sxx"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["minus_syy"] = device_vector_t<real_t>(nn, 0.0);
        particles.device_grid_vars["minus_sxy"] = device_vector_t<real_t>(nn, 0.0);

        const double m_tol = 1.0e-5 * mass_p;

        double x_tip_prev = notch_x_end, t_prev = 0.0;
        double vertical_displacement = 0.0; 
  
        auto t_last_print = std::chrono::high_resolution_clock::now();

        // Ciclo temporale
        for (int step = 1; step <= num_steps; ++step) {

            // Fase 1: inizializzazione griglia e current velocity alternata
            const double t_s = step * dt;
            const int active_steps = 25000;
            const int pause_steps = 5000;
            const int cycle_len = active_steps + pause_steps;
            const int cycle_pos = (step - 1) % cycle_len;
            const int phase_idx = (cycle_pos < active_steps) ? 0 : 1;
            if (phase_idx == 0) {
                t_active += dt;
            }
            double v_ramp = pull_velocity_max * (std::min)(1.0, t_active / t_ramp);
            const double vel_states[2] = {v_ramp, 0.0};
            double current_velocity = vel_states[phase_idx];
            vertical_displacement += 2.0 * current_velocity * dt; 

            particles.update_ptcl_to_grd<particles_t::update_ptcl_to_grd_device>();

            for (auto const& key : {"gm", "gpx", "gpy", "gfx", "gfy", "gax", "gay", "R_c", "D_c"}) {
                thrust::fill(particles.device_grid_vars.at(key).begin(), particles.device_grid_vars.at(key).end(), 0.0);
            }

            // Fase 2: p2g massa e velocità
            const double* d_mass = thrust::raw_pointer_cast(particles.device_dprops.at("mass").data());
            const double* d_vx = thrust::raw_pointer_cast(particles.device_dprops.at("vx").data());
            const double* d_vy = thrust::raw_pointer_cast(particles.device_dprops.at("vy").data());
            double* d_px = thrust::raw_pointer_cast(particles.device_dprops.at("px").data());
            double* d_py = thrust::raw_pointer_cast(particles.device_dprops.at("py").data());

            thrust::counting_iterator<idx_t> first_p(0);
            thrust::counting_iterator<idx_t> last_p(particles.num_particles);
            
            thrust::for_each(thrust::device, first_p, last_p, 
                [d_mass, d_vx, d_vy, d_px, d_py] __device__ (idx_t p) {
                    d_px[p] = d_mass[p] * d_vx[p];
                    d_py[p] = d_mass[p] * d_vy[p];
                }
            );
    
            particles.p2g(grid_vars, {"mass", "px", "py"}, {"gm", "gpx", "gpy"}, false);

            double* d_gvx = thrust::raw_pointer_cast(particles.device_grid_vars.at("gvx").data());
            double* d_gvy = thrust::raw_pointer_cast(particles.device_grid_vars.at("gvy").data());
            const double* d_gm = thrust::raw_pointer_cast(particles.device_grid_vars.at("gm").data());
            const double* d_gpx = thrust::raw_pointer_cast(particles.device_grid_vars.at("gpx").data());
            const double* d_gpy = thrust::raw_pointer_cast(particles.device_grid_vars.at("gpy").data());
        
            thrust::counting_iterator<idx_t> first_n(0);
            thrust::counting_iterator<idx_t> last_n(nn);

            // calcolo velocità nodali
            thrust::for_each(thrust::device, first_n, last_n,
                [d_gvx, d_gvy, d_gm, d_gpx, d_gpy, m_tol, n_rows, hy, offset_y, Ly, current_velocity] __device__ (idx_t n) {
                    if (d_gm[n] > m_tol) {
                        d_gvx[n] = d_gpx[n] / d_gm[n]; 
                        d_gvy[n] = d_gpy[n] / d_gm[n]; 
                    } else { 
                        d_gvx[n] = 0.0;
                        d_gvy[n] = 0.0; 
                    }

                    // imposizione condizioni al contorno
                    const int r = n % (n_rows + 1);
                    const double ny = r * hy;
                    if (ny <= offset_y + 1e-6) {
                        d_gvy[n] = -current_velocity; 
                    } else if (ny >= offset_y + Ly - 1e-6) {
                        d_gvy[n] = current_velocity;  
                    }
                }
            );
        
            // Fase 3: g2pd e calcolo deformazioni 
            thrust::fill(particles.device_dprops.at("Lxx").begin(), particles.device_dprops.at("Lxx").end(), 0.0);
            thrust::fill(particles.device_dprops.at("Lyy").begin(), particles.device_dprops.at("Lyy").end(), 0.0);
            thrust::fill(particles.device_dprops.at("Lxy").begin(), particles.device_dprops.at("Lxy").end(), 0.0);
            thrust::fill(particles.device_dprops.at("Lyx").begin(), particles.device_dprops.at("Lyx").end(), 0.0);
    
            particles.g2pd(grid_vars, {"gvx", "gvy"}, {"Lxx", "Lyx"}, {"Lxy", "Lyy"}, false);

            const double* d_Lxx = thrust::raw_pointer_cast(particles.device_dprops.at("Lxx").data());
            const double* d_Lyy = thrust::raw_pointer_cast(particles.device_dprops.at("Lyy").data());
            const double* d_Lxy = thrust::raw_pointer_cast(particles.device_dprops.at("Lxy").data());
            const double* d_Lyx = thrust::raw_pointer_cast(particles.device_dprops.at("Lyx").data());
        
            double* d_eps_xx = thrust::raw_pointer_cast(particles.device_dprops.at("eps_xx").data());
            double* d_eps_yy = thrust::raw_pointer_cast(particles.device_dprops.at("eps_yy").data());
            double* d_eps_xy = thrust::raw_pointer_cast(particles.device_dprops.at("eps_xy").data());
            double* d_history = thrust::raw_pointer_cast(particles.device_dprops.at("history").data());
            const double* d_py_3 = thrust::raw_pointer_cast(particles.device_y.data()); 
             
            thrust::for_each(thrust::device, first_p, last_p, 
                [d_Lxx, d_Lyy, d_Lxy, d_Lyx, d_eps_xx, d_eps_yy, d_eps_xy, d_history, d_py_3, 
                dt, lambda_lame, mu_lame, offset_y, hy, Ly] __device__ (idx_t p) {
                
                    d_eps_xx[p] += d_Lxx[p] * dt;
                    d_eps_yy[p] += d_Lyy[p] * dt;
                    d_eps_xy[p] += 0.5 * (d_Lxy[p] + d_Lyx[p]) * dt;

                    const double exx = d_eps_xx[p];
                    const double eyy = d_eps_yy[p];
                    const double exy = d_eps_xy[p];

                    // decomposizione agli autovalori
                    const double tr  = exx + eyy;
                    const double rad = max(0.0, 0.25 * (exx - eyy) * (exx - eyy) + exy * exy);
                    const double rad_sqrt = sqrt(rad);
                    const double e1 = 0.5 * tr + rad_sqrt, e2 = 0.5 * tr - rad_sqrt;
                    const double e1p = max(e1, 0.0); 
                    const double e2p = max(e2, 0.0);
                    const double trp = max(tr, 0.0);

                    double psi_plus = 0.5 * lambda_lame * trp * trp + mu_lame * (e1p * e1p + e2p * e2p);

                    // aggiornamento History field
                    bool is_clamped = (d_py_3[p] <= offset_y + 1.5 * hy) || (d_py_3[p] >= offset_y + Ly - 1.5 * hy);
                    if (!is_clamped && psi_plus > d_history[p]) {
                        d_history[p] = psi_plus;
                    }
                }
            );
        
            // Fase 4: Phase field con metodo di Jacobi
            const int N_iters_pf = 25;  
            const double omega = 0.8;   
        
            for (int iter = 0; iter < N_iters_pf; ++iter) {
        
                thrust::fill(particles.device_grid_vars.at("R_c").begin(), particles.device_grid_vars.at("R_c").end(), 0.0);
                thrust::fill(particles.device_grid_vars.at("D_c").begin(), particles.device_grid_vars.at("D_c").end(), 0.0);
                thrust::fill(particles.device_dprops.at("cp").begin(), particles.device_dprops.at("cp").end(), 0.0);
                thrust::fill(particles.device_dprops.at("gcx").begin(), particles.device_dprops.at("gcx").end(), 0.0);
                thrust::fill(particles.device_dprops.at("gcy").begin(), particles.device_dprops.at("gcy").end(), 0.0);
            
                particles.g2p (grid_vars, {"g_c"}, {"cp"}, false);
                particles.g2pd(grid_vars, {"g_c"}, {"gcx"}, {"gcy"}, false);

                const double* d_px = thrust::raw_pointer_cast(particles.device_x.data());
                const double* d_py = thrust::raw_pointer_cast(particles.device_y.data());
                const double* d_area = thrust::raw_pointer_cast(particles.device_dprops.at("area").data());
                const double* d_history = thrust::raw_pointer_cast(particles.device_dprops.at("history").data());
                const double* d_cp = thrust::raw_pointer_cast(particles.device_dprops.at("cp").data());
                const double* d_gcx = thrust::raw_pointer_cast(particles.device_dprops.at("gcx").data());
                const double* d_gcy = thrust::raw_pointer_cast(particles.device_dprops.at("gcy").data());
                const idx_t* d_ptcl_to_grd = thrust::raw_pointer_cast(particles.device_ptcl_to_grd.data());

                double* d_Rc = thrust::raw_pointer_cast(particles.device_grid_vars.at("R_c").data());
                double* d_Dc = thrust::raw_pointer_cast(particles.device_grid_vars.at("D_c").data());
            
                const auto grid_num_rows = grid.num_rows(); 
                const auto grid_num_cols = grid.num_cols();
            
                // Ciclo particelle: con atomicAdd e calcolo forme integrato
                thrust::for_each(thrust::device, first_p, last_p, 
                    [d_px, d_py, d_area, d_history, d_cp, d_gcx, d_gcy, d_ptcl_to_grd, d_Rc, d_Dc,
                    l0, Gc, hx, hy, grid_num_rows, grid_num_cols, kf] __device__ (idx_t p) {
                    
                        const double px = d_px[p], py = d_py[p];
                        const double V = d_area[p];
                        const double H = d_history[p];
                        const double cp = d_cp[p];
                        const double gcx = d_gcx[p];
                        const double gcy = d_gcy[p];

                        const idx_t cell_idx = d_ptcl_to_grd[p];
                        const int c = cell_idx / grid_num_rows; 
                        const int r = cell_idx % grid_num_rows; 
                    
                        const double Fp = (4.0 * l0 * (1.0 - kf) * H) / Gc + 1.0;

                        #ifdef USE_GIMP
                        const double lx = 0.25 * hx;
                        const double ly = 0.25 * hy;

                        for (int dc = -1; dc <= 2; ++dc) {
                            for (int dr = -1; dr <= 2; ++dr) {
                                const int nc = c + dc;
                                const int nr = r + dr;
                                if (nc < 0 || nc > grid_num_cols || nr < 0 || nr > grid_num_rows) continue;

                                const idx_t gnode = nr + nc * (grid_num_rows + 1);
                                const double node_x = nc * hx;
                                const double node_y = nr * hy;

                                const double Ni = qgt::shp_gimp(px, py, node_x, node_y, hx, hy, lx, ly);
                                const double dNx = qgt::shg_gimp(px, py, node_x, node_y, hx, hy, lx, ly, 0);
                                const double dNy = qgt::shg_gimp(px, py, node_x, node_y, hx, hy, lx, ly, 1);

                                if (Ni > 1e-12 || std::abs(dNx) > 1e-12 || std::abs(dNy) > 1e-12) {
                                    const double nodal_F = Ni * V;
                                    const double nodal_K = (Fp * cp * Ni + 4.0 * l0 * l0 * (gcx * dNx + gcy * dNy)) * V;
                                    atomicAdd(&d_Rc[gnode], nodal_F - nodal_K);
                                    atomicAdd(&d_Dc[gnode], (Fp * Ni * Ni + 4.0 * l0 * l0 * (dNx * dNx + dNy * dNy)) * V);
                                }
                            }
                        }
                        #else
                        // Coordinate locali della particella
                        const double xi = (px - c * hx) / hx;
                        const double eta = (py - r * hy) / hy;

                        // Indici globali dei 4 nodi della cella
                        const idx_t nodi[4] = {
                            c * (grid_num_rows + 1) + r,
                            c * (grid_num_rows + 1) + (r + 1),
                            (c + 1) * (grid_num_rows + 1) + r,
                            (c + 1) * (grid_num_rows + 1) + (r + 1)
                        };

                        // Funzioni di forma 
                        const double N[4] = {
                            (1.0 - xi) * (1.0 - eta),
                            (1.0 - xi) * eta,
                            xi * (1.0 - eta),
                            xi * eta
                        };

                        // Derivate spaziali 
                        const double dNx_arr[4] = {
                            (-1.0 / hx) * (1.0 - eta),
                            (-1.0 / hx) * eta,
                            ( 1.0 / hx) * (1.0 - eta),
                            ( 1.0 / hx) * eta
                        };
                        const double dNy_arr[4] = {
                            (1.0 - xi) * (-1.0 / hy),
                            (1.0 - xi) * ( 1.0 / hy),
                            xi * (-1.0 / hy),
                            xi * ( 1.0 / hy)
                        };

                        for (int i = 0; i < 4; ++i) {
                            const double nodal_F = N[i] * V;
                            const double nodal_K = (Fp * cp * N[i] + 4.0 * l0 * l0 * (gcx * dNx_arr[i] + gcy * dNy_arr[i])) * V;
                            atomicAdd(&d_Rc[nodi[i]], nodal_F - nodal_K);
                            atomicAdd(&d_Dc[nodi[i]], (Fp * N[i] * N[i] + 4.0 * l0 * l0 * (dNx_arr[i] * dNx_arr[i] + dNy_arr[i] * dNy_arr[i])) * V);
                        }
                        #endif
                    }
                );
            
                // Ciclo nodi: Aggiornamento nodale di Jacobi
                double* d_gc = thrust::raw_pointer_cast(particles.device_grid_vars.at("g_c").data());
            
                thrust::counting_iterator<idx_t> first_n4(0);
                thrust::counting_iterator<idx_t> last_n4(nn); 
            
                thrust::for_each(thrust::device, first_n4, last_n4, 
                    [d_gc, d_Rc, d_Dc, omega] __device__ (idx_t n) {
                        if (d_Dc[n] > 1e-12) {
                            double c_new = d_gc[n] + omega * (d_Rc[n] / d_Dc[n]);
                            c_new = max(0.0, min(c_new, d_gc[n]));
                            d_gc[n] = c_new; 
                        }
                    }
                );
            
            }

            // Pulizia post Jacobi e proiezione da griglia a particelle
            thrust::fill(particles.device_dprops.at("cp").begin(), particles.device_dprops.at("cp").end(), 0.0);
            thrust::fill(particles.device_dprops.at("gcx").begin(), particles.device_dprops.at("gcx").end(), 0.0);
            thrust::fill(particles.device_dprops.at("gcy").begin(), particles.device_dprops.at("gcy").end(), 0.0);
        
            particles.g2p (grid_vars, {"g_c"}, {"cp"}, false);
            particles.g2pd(grid_vars, {"g_c"}, {"gcx"}, {"gcy"}, false);

            // Fase 5: Calcolo sforzi e funzione di degradazione
            double E_ela = 0.0, E_frac = 0.0;
            double x_tip = notch_x_end;
            long n_broken = 0;

            static thrust::device_vector<double> d_E_ela_vec(particles.num_particles);
            static thrust::device_vector<double> d_E_frac_vec(particles.num_particles);
            static thrust::device_vector<double> d_x_tip_vec(particles.num_particles);
            static thrust::device_vector<long> d_broken_vec(particles.num_particles);

            const double* d_cp = thrust::raw_pointer_cast(particles.device_dprops.at("cp").data());
            const double* d_gcx = thrust::raw_pointer_cast(particles.device_dprops.at("gcx").data());
            const double* d_gcy = thrust::raw_pointer_cast(particles.device_dprops.at("gcy").data());
            const double* d_area = thrust::raw_pointer_cast(particles.device_dprops.at("area").data());
            const double* d_eps_xx_5 = thrust::raw_pointer_cast(particles.device_dprops.at("eps_xx").data());
            const double* d_eps_yy_5 = thrust::raw_pointer_cast(particles.device_dprops.at("eps_yy").data());
            const double* d_eps_xy_5 = thrust::raw_pointer_cast(particles.device_dprops.at("eps_xy").data());
            const double* d_px_pos = thrust::raw_pointer_cast(particles.device_x.data());

            double* d_damage = thrust::raw_pointer_cast(particles.device_dprops.at("damage").data());
            double* d_sig_xx = thrust::raw_pointer_cast(particles.device_dprops.at("sig_xx").data());
            double* d_sig_yy = thrust::raw_pointer_cast(particles.device_dprops.at("sig_yy").data());
            double* d_sig_xy = thrust::raw_pointer_cast(particles.device_dprops.at("sig_xy").data());
            double* d_minus_sxx = thrust::raw_pointer_cast(particles.device_dprops.at("minus_sxx").data());
            double* d_minus_syy = thrust::raw_pointer_cast(particles.device_dprops.at("minus_syy").data());
            double* d_minus_sxy = thrust::raw_pointer_cast(particles.device_dprops.at("minus_sxy").data());

            double* r_E_ela = thrust::raw_pointer_cast(d_E_ela_vec.data());
            double* r_E_frac = thrust::raw_pointer_cast(d_E_frac_vec.data());
            double* r_x_tip = thrust::raw_pointer_cast(d_x_tip_vec.data());
            long* r_broken = thrust::raw_pointer_cast(d_broken_vec.data());

            // Calcolo danno, sforzi ed energie individuali
            thrust::for_each(thrust::device, first_p, last_p,
                [d_cp, d_gcx, d_gcy, d_area, d_eps_xx_5, d_eps_yy_5, d_eps_xy_5, d_px_pos,
                d_damage, d_sig_xx, d_sig_yy, d_sig_xy, d_minus_sxx, d_minus_syy, d_minus_sxy,
                r_E_ela, r_E_frac, r_x_tip, r_broken, Gc, l0, kf, lambda_lame, mu_lame, notch_x_end] __device__ (idx_t p) {
                
                    double cp = max(0.0, min(d_cp[p], 1.0));
                    double gcx = d_gcx[p], gcy = d_gcy[p];
                    const double V = d_area[p];
                    const double d = 1.0 - cp;
                    d_damage[p] = d;

                    long is_broken = 0;
                    double local_x_tip = notch_x_end;
                    if (d > 0.9) {
                        is_broken = 1;
                        local_x_tip = max(notch_x_end, d_px_pos[p]);
                    }
                    r_broken[p] = is_broken;
                    r_x_tip[p] = local_x_tip;

                    r_E_frac[p] = Gc * ( ((1.0 - cp) * (1.0 - cp)) / (4.0 * l0) + l0 * (gcx * gcx + gcy * gcy) ) * V;

                    const double gdeg = cp * cp + kf;
                    const double exx = d_eps_xx_5[p], eyy = d_eps_yy_5[p], exy = d_eps_xy_5[p];
                    double tr  = exx + eyy;
                    const double rad = sqrt(max(0.0, 0.25 * (exx - eyy) * (exx - eyy) + exy * exy));
                    double e1  = 0.5 * tr + rad, e2 = 0.5 * tr - rad;
                
                    const double trp = max(tr, 0.0), trm = min(tr, 0.0);
                    const double e1p = max(e1, 0.0), e1m = min(e1, 0.0);
                    const double e2p = max(e2, 0.0), e2m = min(e2, 0.0);

                    const double psi_p = 0.5 * lambda_lame * trp * trp + mu_lame * (e1p * e1p + e2p * e2p);
                    const double psi_m = 0.5 * lambda_lame * trm * trm + mu_lame * (e1m * e1m + e2m * e2m);
                
                    double P1xx = 1.0, P1yy = 0.0, P1xy = 0.0;
                    if (rad > 1e-16) {
                        const double c2 = (exx - eyy) / (2.0 * rad);
                        const double s2 = exy / rad;
                        P1xx = 0.5 * (1.0 + c2); P1yy = 0.5 * (1.0 - c2); P1xy = 0.5 * s2;
                    }
                    const double epxx = e1p * P1xx + e2p * (1.0 - P1xx);
                    const double epyy = e1p * P1yy + e2p * (1.0 - P1yy);
                    const double epxy = (e1p - e2p) * P1xy;
                    const double emxx = exx - epxx, emyy = eyy - epyy, emxy = exy - epxy;

                    double sxx = gdeg * (lambda_lame * trp + 2.0 * mu_lame * epxx) + (lambda_lame * trm + 2.0 * mu_lame * emxx);
                    double syy = gdeg * (lambda_lame * trp + 2.0 * mu_lame * epyy) + (lambda_lame * trm + 2.0 * mu_lame * emyy);
                    double sxy = gdeg * (2.0 * mu_lame * epxy) + (2.0 * mu_lame * emxy);

                    r_E_ela[p] = (gdeg * psi_p + psi_m) * V;
                    d_sig_xx[p] = sxx; d_sig_yy[p] = syy; d_sig_xy[p] = sxy;
                    d_minus_sxx[p] = -sxx; d_minus_syy[p] = -syy; d_minus_sxy[p] = -sxy;
                }
            );

            // Compressione dei risultati per ottenere le quantità globali
            E_ela = thrust::reduce(d_E_ela_vec.begin(), d_E_ela_vec.end(), 0.0, thrust::plus<double>());
            E_frac = thrust::reduce(d_E_frac_vec.begin(), d_E_frac_vec.end(), 0.0, thrust::plus<double>());
            n_broken = thrust::reduce(d_broken_vec.begin(), d_broken_vec.end(), 0L, thrust::plus<long>());
            x_tip = thrust::reduce(d_x_tip_vec.begin(), d_x_tip_vec.end(), notch_x_end, thrust::maximum<double>());

            particles.p2gd(grid_vars, {"minus_sxx", "minus_sxy"}, {"minus_sxy", "minus_syy"}, "area", {"gfx", "gfy"}, false);

            // Fase 6: F=m*a 
            double applied_load = 0.0;

            // Calcolo del Carico (sui nodi della griglia)
            static thrust::device_vector<double> d_load_vec(nn);
            double* r_load = thrust::raw_pointer_cast(d_load_vec.data());
        
            double* d_gfx_6 = thrust::raw_pointer_cast(particles.device_grid_vars.at("gfx").data());
            double* d_gfy_6 = thrust::raw_pointer_cast(particles.device_grid_vars.at("gfy").data());
            double* d_gvx_6 = thrust::raw_pointer_cast(particles.device_grid_vars.at("gvx").data());
            double* d_gvy_6 = thrust::raw_pointer_cast(particles.device_grid_vars.at("gvy").data());
            double* d_gpx_6 = thrust::raw_pointer_cast(particles.device_grid_vars.at("gpx").data());
            double* d_gpy_6 = thrust::raw_pointer_cast(particles.device_grid_vars.at("gpy").data());
            double* d_gax_6 = thrust::raw_pointer_cast(particles.device_grid_vars.at("gax").data());
            double* d_gay_6 = thrust::raw_pointer_cast(particles.device_grid_vars.at("gay").data());
            const double* d_gm_6 = thrust::raw_pointer_cast(particles.device_grid_vars.at("gm").data());

            thrust::for_each(thrust::device, first_n, last_n, 
                [r_load, d_gfy_6, n_rows, hy, offset_y, Ly] __device__ (idx_t n) {
                    const int r = n % (n_rows + 1);
                    if ((r * hy) >= offset_y + Ly - 1e-6) r_load[n] = -d_gfy_6[n];
                    else r_load[n] = 0.0;
                }
            );
            applied_load = thrust::reduce(d_load_vec.begin(), d_load_vec.end(), 0.0, thrust::plus<double>());

            // Aggiornamento velocità e forze nodali
            thrust::for_each(thrust::device, first_n, last_n, 
                [d_gfx_6, d_gfy_6, d_gvx_6, d_gvy_6, d_gpx_6, d_gpy_6, d_gax_6, d_gay_6, d_gm_6, m_tol, n_rows, hy, offset_y, Ly, dt] __device__ (idx_t n) {
                    if (d_gm_6[n] > m_tol) {
                        const int r = n % (n_rows + 1);
                        const double ny = r * hy;
                        if (ny <= offset_y + 1e-6 || ny >= offset_y + Ly - 1e-6) {
                            d_gfy_6[n] = 0.0;
                        }
                        d_gpx_6[n] += dt * d_gfx_6[n]; d_gpy_6[n] += dt * d_gfy_6[n];
                        d_gvx_6[n] = d_gpx_6[n] / d_gm_6[n]; d_gvy_6[n] = d_gpy_6[n] / d_gm_6[n];
                        d_gax_6[n] = d_gfx_6[n] / d_gm_6[n]; d_gay_6[n] = d_gfy_6[n] / d_gm_6[n];
                    } else {
                        d_gfx_6[n] = d_gfy_6[n] = 0.0;
                        d_gvx_6[n] = d_gvy_6[n] = 0.0;
                        d_gax_6[n] = d_gay_6[n] = 0.0;
                    }
                }
            );

            thrust::fill(particles.device_dprops.at("vpx").begin(), particles.device_dprops.at("vpx").end(), 0.0);
            thrust::fill(particles.device_dprops.at("vpy").begin(), particles.device_dprops.at("vpy").end(), 0.0);
            thrust::fill(particles.device_dprops.at("ax").begin(), particles.device_dprops.at("ax").end(), 0.0);
            thrust::fill(particles.device_dprops.at("ay").begin(), particles.device_dprops.at("ay").end(), 0.0);
        
            particles.g2p(grid_vars, {"gvx", "gvy", "gax", "gay"}, {"vpx", "vpy", "ax", "ay"}, false);

            double E_kin = 0.0;

            // Calcolo dell'energia cinetica (sulle particelle)
            static thrust::device_vector<double> d_E_kin_vec(particles.num_particles);
            double* r_E_kin = thrust::raw_pointer_cast(d_E_kin_vec.data());
         
            double* d_vx_6 = thrust::raw_pointer_cast(particles.device_dprops.at("vx").data());
            double* d_vy_6 = thrust::raw_pointer_cast(particles.device_dprops.at("vy").data());
            double* d_px_6 = thrust::raw_pointer_cast(particles.device_x.data());
            double* d_py_6 = thrust::raw_pointer_cast(particles.device_y.data());
        
            const double* d_vpx_6 = thrust::raw_pointer_cast(particles.device_dprops.at("vpx").data());
            const double* d_vpy_6 = thrust::raw_pointer_cast(particles.device_dprops.at("vpy").data());
            const double* d_ax_6 = thrust::raw_pointer_cast(particles.device_dprops.at("ax").data());
            const double* d_ay_6 = thrust::raw_pointer_cast(particles.device_dprops.at("ay").data());
            const double* d_mass_6 = thrust::raw_pointer_cast(particles.device_dprops.at("mass").data());
            
            // aggiornamento velocità particelle pic/flip
            thrust::for_each(thrust::device, first_p, last_p,
                [r_E_kin, d_vx_6, d_vy_6, d_vpx_6, d_vpy_6, d_ax_6, d_ay_6, d_px_6, d_py_6, d_mass_6, alpha_flip, dt, current_velocity, offset_y, Ly, hx] __device__ (idx_t p) {
                
                    const double vfx = d_vx_6[p] + dt * d_ax_6[p];
                    const double vfy = d_vy_6[p] + dt * d_ay_6[p];
                
                    double new_vx = alpha_flip * vfx + (1.0 - alpha_flip) * d_vpx_6[p];
                    double new_vy = alpha_flip * vfy + (1.0 - alpha_flip) * d_vpy_6[p];

                    d_vx_6[p] = new_vx; 
                    d_vy_6[p] = new_vy;
                    d_px_6[p] += dt * new_vx; 
                    d_py_6[p] += dt * new_vy;

                    r_E_kin[p] = 0.5 * d_mass_6[p] * (new_vx * new_vx + new_vy * new_vy);
                }
            );
            E_kin = thrust::reduce(d_E_kin_vec.begin(), d_E_kin_vec.end(), 0.0, thrust::plus<double>());        

            // Fase 7: I/O 
            const double t_us = t_s * 1.0e6;
            double v_tip = (t_s > t_prev) ? ((x_tip - x_tip_prev) / (t_s - t_prev) * 1.0e-3) : 0.0;       
            const double a_crack = x_tip - notch_x_end;

            en_file << step << ',' << t_us << ',' << E_kin << ',' << E_ela << ','
                    << E_frac << ',' << a_crack << ',' << v_tip << ',' << n_broken << ',' 
                    << vertical_displacement << ',' << applied_load << '\n';
            
            if (step % 20 == 0) en_file.flush();
            if (step == 1 || step % 100 == 0) {
                auto t_now = std::chrono::high_resolution_clock::now();
                std::chrono::duration<double> elapsed_step = t_now - t_last_print;
      
                if (step == 1) {
                    std::cout << std::left
                            << std::setw (8)  << "Step" 
                            << std::setw (12) << "t_us"
                            << std::setw (14) << "Disp_y"
                            << std::setw (16) << "E_kin" 
                            << std::setw (16) << "E_ela"
                            << std::setw (16) << "a_crack" 
                            << std::setw (16) << "v_tip"
                            << std::setw (14) << "Load" 
                            << std::setw (12) << "Calc_T(s)" << "\n";
                }

                std::cout << std::left
                        << std::setw (8)  << step 
                        << std::setw (12) << t_us
                        << std::setw (14) << vertical_displacement
                        << std::setw (16) << E_kin 
                        << std::setw (16) << E_ela
                        << std::setw (16) << a_crack 
                        << std::setw (16) << v_tip
                        << std::setw (14) << applied_load 
                        << std::setw (12) << elapsed_step.count() << "\n";
                
                t_last_print = t_now;
            }

            // Aggiornamento variabili loop
            x_tip_prev = x_tip;
            t_prev = t_s;

            const bool is_pause_start = (cycle_pos == active_steps - 1);
            const bool is_pause_end = (cycle_pos == cycle_len - 1);
            const int current_dump = 10000;

            if (step == 1 || step % current_dump == 0 || is_pause_end ||is_pause_start) {

                particles.memcpy_device_to_host();

                std::ostringstream fn;
                fn << out_dir << "/PF_DYN_"
                   << std::setfill('0') << std::setw(6)
                   << step << ".csv";

                std::ofstream out(fn.str());

                if (!out.is_open()) {
                    std::cerr << "[ATTENZIONE] Impossibile aprire il file: " << fn.str() << "\n";
                } else {
                    out << "id,x,y,damage,history,sig_xx,sig_yy,sig_xy\n";
                    out << std::scientific << std::setprecision(7);

                    const auto& h_id = particles.iprops.at("id");
                    const auto& h_x = particles.x;
                    const auto& h_y = particles.y;
                    const auto& h_damage = particles.dprops.at("damage");
                    const auto& h_history = particles.dprops.at("history");
                    const auto& h_sxx = particles.dprops.at("sig_xx");
                    const auto& h_syy = particles.dprops.at("sig_yy");
                    const auto& h_sxy = particles.dprops.at("sig_xy");

                    for (idx_t p = 0; p < particles.num_particles; ++p) {
                        out << h_id[p] << ','
                            << h_x[p] << ','
                            << h_y[p] << ','
                            << h_damage[p] << ','
                            << h_history[p] << '\n';
                    }

                    out.flush();
                    if (!out.good()) {
                        std::cerr << "\n[ERRORE DISCO] Scrittura incompleta su " << fn.str()
                                  << " (spazio/quota su disco esauriti!). Interruzione simulazione.\n";
                        out.close();
                        break;
                    }
                    out.close();
                }
            }

        } 

        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "Errore CUDA rilevato: " << cudaGetErrorString(err) << "\n";
        }

        std::cout << "\nSimulazione completata con successo! Premi INVIO";
        std::cin.get();
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "\n\n[ERRORE CRITICO C++]: " << e.what() << "\n";
        std::cout << "Premi INVIO";
        std::cin.get();
        return 1;
    } catch (...) {
        std::cerr << "\n\n[ERRORE CRITICO SCONOSCIUTO (possibile crash GPU/CUDA)]\n";
        std::cout << "Premi INVIO";
        std::cin.get();
        return 1;
    }
}