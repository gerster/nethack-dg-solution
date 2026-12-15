// Native Apple M4 C++17 4-ply Beam-Expectimax engine for AutoAscend TacticalEngineV2.
// Zero Python allocations inside the search tree; exact float64 parity with tactical_engine_v2.py.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

constexpr int MAX_MONS = 16;
constexpr int MAX_WANDS = 16;
constexpr int NN_DYN_DIM = 24;
constexpr int NN_MAX_H1 = 256;
constexpr int NN_MAX_H2 = 128;
constexpr int NN_MAX_STAIRS = 8;
constexpr int DIRS8[8][2] = {
    {-1, -1}, {-1, 0}, {-1, 1},
    {0, -1},           {0, 1},
    {1, -1},  {1, 0},  {1, 1},
};

struct MonStatic {
    double speed;
    int ac;
    double exp_dmg_act;
    double burst95_act;
    double special_act;
    double ranged_dmg_act;
    double ranged_burst_act;
    bool respects_elbereth;
    bool is_stalker;
    bool is_feye;
    bool is_spore;
    bool is_pyrolisk;
    bool is_cancellable;
};

struct WandMonEffect {
    double dmg;
    int dis;
    double cost;
};

struct MonState {
    int16_t my;
    int16_t mx;
    int16_t m_idx;
    int16_t disabled;
    double rem_hp;
    double energy;
};

struct SimState {
    int hy;
    int hx;
    double hp;
    double p_dead;
    double elbereth;
    bool escaped;
    double resource_cost;
    double root_killed_dmg;
    int root_kills;
    double h_speed_mult;
    int n_mons;
    MonState mons[MAX_MONS];
};

struct Action {
    int kind;  // 0=stairs, 1=move, 2=melee, 3=kick, 4=ranged, 5=zap, 6=quaff, 7=elbereth, 8=wait, 9=pickup, 10=go_to, 11=noop
    int a1;
    int a2;
    int a3;
};

struct NNMonMeta {
    int level;
    bool is_zapper;
    bool is_poison;
    bool is_para;
    bool is_drainer;
    bool is_boss;
};

struct NNLeafCtx {
    bool active;
    int mode;       // 0 = hybrid bonus on evaluate_leaf, 1 = pure NNUE leaf (exact physics + NN)
    int h1_dim;
    int h2_dim;
    int out_dim;    // 2 or 3
    float clip_z;
    float max_hp_snap;
    float prefix_27;
    float prefix_28;
    float prefix_29;
    bool has_reflection;
    bool has_poison_res;
    double w_surv;
    double w_hp;
    double surv_anchor;

    const float* h1_static;   // [h1_dim]
    const float* w1_dyn;      // [NN_DYN_DIM, h1_dim] row-major
    const float* mean_dyn;    // [NN_DYN_DIM]
    const float* inv_std_dyn; // [NN_DYN_DIM]
    const float* lo_dyn;      // [NN_DYN_DIM]
    const float* hi_dyn;      // [NN_DYN_DIM]
    const float* w2;          // [h1_dim, h2_dim] row-major
    const float* b2;          // [h2_dim]
    const float* w3;          // [h2_dim, out_dim] row-major
    const float* b3;          // [out_dim]

    const uint8_t* seen_walkable; // nullable [H, W]
    int n_esc_stairs;
    int16_t esc_sy[NN_MAX_STAIRS];
    int16_t esc_sx[NN_MAX_STAIRS];
    NNMonMeta mon_meta[MAX_MONS];
};

struct SimCtx {
    int H;
    int W;
    const uint8_t* walkable;
    const uint8_t* doors;
    const uint8_t* boulders;        // nullable
    const uint8_t* ray_passable;    // walkable & ~wall & ~closed_door
    const int8_t* deg_map;
    const int16_t* stairs_dist;     // nullable
    const uint8_t* usable_stairs;   // nullable
    const uint8_t* opaque;          // nullable

    double h_speed;
    double hp_max;
    double melee_dmg;
    double ranged_dmg;
    int ranged_range;
    int ammo_count;
    bool can_ranged;
    bool can_engrave;
    double engrave_prob;
    bool pray_ok;
    bool in_soko;
    bool has_zoo_wall;
    int zoo_choke_wall_x;
    bool soko_zoo_v1;

    int n_mon_statics;
    MonStatic mon_statics[MAX_MONS];

    int n_wands;
    bool wand_is_ray[MAX_WANDS];
    WandMonEffect wand_eff[MAX_WANDS][MAX_MONS];

    int n_cont_wands;
    int cont_wand_ids[3];

    NNLeafCtx nn;
};

static inline bool can_step_legal(int y0, int x0, int y1, int x1, const SimCtx& ctx) {
    if (y1 < 0 || y1 >= ctx.H || x1 < 0 || x1 >= ctx.W) return false;
    const int W = ctx.W;
    const int idx1 = y1 * W + x1;
    if (!ctx.walkable[idx1]) return false;
    if (ctx.boulders && ctx.boulders[idx1]) return false;
    const int dy = y1 - y0;
    const int dx = x1 - x0;
    if (dy != 0 && dx != 0) {
        if (ctx.doors[y0 * W + x0] || ctx.doors[idx1]) return false;
        if (ctx.boulders) {
            const int i1 = (y0 + dy) * W + x0;
            const int i2 = y0 * W + (x0 + dx);
            const bool b1 = (!ctx.walkable[i1]) || (ctx.boulders[i1] != 0);
            const bool b2 = (!ctx.walkable[i2]) || (ctx.boulders[i2] != 0);
            if (b1 && b2) return false;
        }
    }
    return true;
}

static inline bool clear_ray(int y0, int x0, int y1, int x1, int max_range, const SimCtx& ctx) {
    const int dy = y1 - y0;
    const int dx = x1 - x0;
    const int ady = std::abs(dy);
    const int adx = std::abs(dx);
    const int dist = (ady > adx) ? ady : adx;
    if (dist <= 0 || dist > max_range) return false;
    if (dy != 0 && dx != 0 && ady != adx) return false;
    const int sy = (dy == 0) ? 0 : ((dy > 0) ? 1 : -1);
    const int sx = (dx == 0) ? 0 : ((dx > 0) ? 1 : -1);
    int cy = y0 + sy;
    int cx = x0 + sx;
    for (int k = 0; k < dist - 1; ++k) {
        if (cy < 0 || cy >= ctx.H || cx < 0 || cx >= ctx.W) return false;
        if (!ctx.ray_passable[cy * ctx.W + cx]) return false;
        cy += sy;
        cx += sx;
    }
    return true;
}

static inline bool couldsee_clear_path(const uint8_t* opaque, int H, int W, int y1, int x1, int y2, int x2) {
    if (y1 == y2 && x1 == x2) return true;
    const int dx = std::abs(x2 - x1);
    const int dy = std::abs(y2 - y1);
    const int s1 = (x2 > x1) ? 1 : ((x2 < x1) ? -1 : 0);
    const int s2 = (y2 > y1) ? 1 : ((y2 < y1) ? -1 : 0);
    if (s1 == 0) {
        for (int y = y1 + s2; y != y2; y += s2) {
            if (y < 0 || y >= H || x1 < 0 || x1 >= W || opaque[y * W + x1]) return false;
        }
        return true;
    }
    if (s2 == 0) {
        for (int x = x1 + s1; x != x2; x += s1) {
            if (y1 < 0 || y1 >= H || x < 0 || x >= W || opaque[y1 * W + x]) return false;
        }
        return true;
    }
    int y = y1, x = x1;
    if (dy > dx) {
        const int dxs = dy << 1;
        const int dys = dx << 1;
        int err = dys - dy;
        for (int i = 0; i < dy; ++i) {
            if (i > 0 && (y < 0 || y >= H || x < 0 || x >= W || opaque[y * W + x])) return false;
            while (err >= 0) { x += s1; err -= dxs; }
            y += s2;
            err += dys;
        }
    } else {
        const int dxs = dx << 1;
        const int dys = dy << 1;
        int err = dys - dx;
        for (int i = 0; i < dx; ++i) {
            if (i > 0 && (y < 0 || y >= H || x < 0 || x >= W || opaque[y * W + x])) return false;
            while (err >= 0) { y += s2; err -= dxs; }
            x += s1;
            err += dys;
        }
    }
    return true;
}

static inline double burst_death_prob(double hp_before, double mean_dmg, double burst95_dmg) {
    if (hp_before <= 0.0) return 1.0;
    if (burst95_dmg <= 0.0) return 0.0;
    if (mean_dmg >= hp_before) {
        const double denom = std::max(3.0, 0.35 * mean_dmg);
        const double excess = (mean_dmg - hp_before) / denom;
        return std::min(0.99, 0.55 + 0.44 * std::tanh(excess));
    }
    if (burst95_dmg < hp_before * 0.85) return 0.0;
    const double sigma = std::max(2.0, (burst95_dmg - mean_dmg) / 1.645);
    const double z = (hp_before - mean_dmg) / sigma;
    const double p = 0.5 * std::erfc(z / 1.41421356237);
    return std::max(0.0, std::min(0.99, p));
}

static inline bool is_occupied(const SimState& st, int ny, int nx, int skip_i) {
    for (int i = 0; i < st.n_mons; ++i) {
        if (i != skip_i && st.mons[i].my == ny && st.mons[i].mx == nx) return true;
    }
    return false;
}

static inline void greedy_monster_step(
    int my, int mx, int hy, int hx, const SimState& st, int skip_i, const SimCtx& ctx, int& out_y, int& out_x
) {
    int best_y = my, best_x = mx;
    int best_cheb = std::max(std::abs(my - hy), std::abs(mx - hx));
    int best_man = std::abs(my - hy) + std::abs(mx - hx);
    for (int d = 0; d < 8; ++d) {
        const int ny = my + DIRS8[d][0];
        const int nx = mx + DIRS8[d][1];
        if (ny == hy && nx == hx) continue;
        if (is_occupied(st, ny, nx, skip_i)) continue;
        if (!can_step_legal(my, mx, ny, nx, ctx)) continue;
        const int cheb = std::max(std::abs(ny - hy), std::abs(nx - hx));
        const int man = std::abs(ny - hy) + std::abs(nx - hx);
        if (cheb < best_cheb || (cheb == best_cheb && man < best_man)) {
            best_cheb = cheb;
            best_man = man;
            best_y = ny;
            best_x = nx;
        }
    }
    out_y = best_y;
    out_x = best_x;
}

static SimState simulate_ply(const SimState& state, const Action& act, const SimCtx& ctx) {
    if (state.escaped || state.hp <= 0.0) return state;

    SimState ns = state;
    ns.escaped = false;

    if (act.kind == 0) {
        // stairs
        ns.elbereth = 0.0;
        ns.escaped = true;
        return ns;
    } else if (act.kind == 1) {
        // move
        const int ny = ns.hy + act.a1;
        const int nx = ns.hx + act.a2;
        if (can_step_legal(ns.hy, ns.hx, ny, nx, ctx)) {
            bool blocked = false;
            for (int i = 0; i < ns.n_mons; ++i) {
                if (ns.mons[i].my == ny && ns.mons[i].mx == nx && ns.mons[i].rem_hp > 0.0) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                ns.hy = ny;
                ns.hx = nx;
                ns.elbereth = 0.0;
            }
        }
    } else if (act.kind == 2 || act.kind == 3) {
        // melee or kick
        const int ty = ns.hy + act.a1;
        const int tx = ns.hx + act.a2;
        ns.elbereth = 0.0;
        for (int i = 0; i < ns.n_mons; ++i) {
            MonState& m = ns.mons[i];
            if (m.my == ty && m.mx == tx && m.rem_hp > 0.0) {
                const MonStatic& ms = ctx.mon_statics[m.m_idx];
                if (ms.is_feye) {
                    ns.p_dead = std::min(0.99, ns.p_dead + 0.85);
                    break;
                }
                const double ac_scale = std::max(0.55, std::min(1.35, 1.0 + 0.04 * (ms.ac - 5)));
                const double hit_dmg = ctx.melee_dmg * ac_scale * ((act.kind == 3) ? 0.6 : 1.0);
                const double dealt = std::min(m.rem_hp, hit_dmg);
                m.rem_hp -= hit_dmg;
                ns.root_killed_dmg += dealt;
                if (m.rem_hp <= 0.0) {
                    ns.root_kills += 1;
                    if (ms.is_spore) {
                        const double p_burst = burst_death_prob(ns.hp, 14.0, 22.0);
                        ns.p_dead = 1.0 - (1.0 - ns.p_dead) * (1.0 - p_burst);
                        ns.hp -= 14.0;
                    }
                }
                break;
            }
        }
    } else if (act.kind == 4) {
        // ranged
        const int sy = (act.a1 == 0) ? 0 : ((act.a1 > 0) ? 1 : -1);
        const int sx = (act.a2 == 0) ? 0 : ((act.a2 > 0) ? 1 : -1);
        ns.elbereth = 0.0;
        ns.resource_cost += (ctx.ammo_count <= 12) ? 2.8 : 1.2;
        int cy = ns.hy + sy;
        int cx = ns.hx + sx;
        for (int step_i = 0; step_i < ctx.ranged_range; ++step_i) {
            if (cy < 0 || cy >= ctx.H || cx < 0 || cx >= ctx.W || !ctx.walkable[cy * ctx.W + cx]) break;
            int hit_i = -1;
            for (int i = 0; i < ns.n_mons; ++i) {
                if (ns.mons[i].my == cy && ns.mons[i].mx == cx && ns.mons[i].rem_hp > 0.0) {
                    hit_i = i;
                    break;
                }
            }
            if (hit_i >= 0) {
                MonState& m = ns.mons[hit_i];
                const MonStatic& ms = ctx.mon_statics[m.m_idx];
                const double ac_scale = std::max(0.60, std::min(1.30, 1.0 + 0.035 * (ms.ac - 5)));
                const double hit_dmg = ctx.ranged_dmg * ac_scale;
                const double dealt = std::min(m.rem_hp, hit_dmg);
                m.rem_hp -= hit_dmg;
                ns.root_killed_dmg += dealt;
                if (m.rem_hp <= 0.0) {
                    ns.root_kills += 1;
                    if (ms.is_spore && step_i == 0) {
                        const double p_burst = burst_death_prob(ns.hp, 14.0, 22.0);
                        ns.p_dead = 1.0 - (1.0 - ns.p_dead) * (1.0 - p_burst);
                        ns.hp -= 14.0;
                    }
                }
                break;
            }
            cy += sy;
            cx += sx;
        }
    } else if (act.kind == 5) {
        // zap
        const int sy = (act.a1 == 0) ? 0 : ((act.a1 > 0) ? 1 : -1);
        const int sx = (act.a2 == 0) ? 0 : ((act.a2 > 0) ? 1 : -1);
        const int w_id = act.a3;
        ns.elbereth = 0.0;
        const bool is_ray = (w_id >= 0 && w_id < ctx.n_wands) ? ctx.wand_is_ray[w_id] : false;
        const int max_r = is_ray ? 7 : 6;
        int cy = ns.hy + sy;
        int cx = ns.hx + sx;
        bool charged = false;
        for (int step_i = 0; step_i < max_r; ++step_i) {
            if (cy < 0 || cy >= ctx.H || cx < 0 || cx >= ctx.W || !ctx.walkable[cy * ctx.W + cx]) break;
            bool stop_ray = false;
            for (int i = 0; i < ns.n_mons; ++i) {
                MonState& m = ns.mons[i];
                if (m.my == cy && m.mx == cx && m.rem_hp > 0.0) {
                    const WandMonEffect& we = ctx.wand_eff[w_id][m.m_idx];
                    if (!charged) {
                        ns.resource_cost += we.cost;
                        charged = true;
                    }
                    if (we.dmg > 0.0) {
                        const double dealt = std::min(m.rem_hp, we.dmg);
                        m.rem_hp -= we.dmg;
                        ns.root_killed_dmg += dealt;
                        if (m.rem_hp <= 0.0) ns.root_kills += 1;
                    }
                    if (we.dis > 0) {
                        if (we.dis > m.disabled) m.disabled = static_cast<int16_t>(we.dis);
                    } else if (we.dis < 0 && m.disabled <= 0) {
                        m.disabled = static_cast<int16_t>(we.dis);
                    }
                    if (!is_ray) {
                        stop_ray = true;
                        break;
                    }
                }
            }
            if (stop_ray) break;
            cy += sy;
            cx += sx;
        }
        if (!charged) ns.resource_cost += 12.0;
    } else if (act.kind == 6) {
        // quaff
        if (act.a1 == 0) {
            ns.hp = ctx.hp_max;
            ns.resource_cost += 14.0;
        } else if (act.a1 == 1) {
            ns.hp = std::min(ctx.hp_max, ns.hp + 40.0);
            ns.resource_cost += 11.0;
        } else if (act.a1 == 2) {
            ns.hp = std::min(ctx.hp_max, ns.hp + 18.0);
            ns.resource_cost += 8.0;
        } else if (act.a1 == 3) {
            ns.h_speed_mult = std::max(ns.h_speed_mult, 1.5);
            ns.resource_cost += 7.0;
        } else {
            ns.resource_cost += 10.0;
        }
    } else if (act.kind == 7) {
        // elbereth
        ns.elbereth = std::max(ns.elbereth, ctx.engrave_prob);
        ns.resource_cost += 3.5;
    } else if (act.kind == 8) {
        // wait / bait
        if (ns.elbereth > 0.5) ns.hp = std::min(ctx.hp_max, ns.hp + 0.35);
    } else if (act.kind == 9) {
        // pickup
        ns.resource_cost -= 6.0;
    } else if (act.kind == 10) {
        // go_to
        const int sy = (act.a1 == ns.hy) ? 0 : ((act.a1 > ns.hy) ? 1 : -1);
        const int sx = (act.a2 == ns.hx) ? 0 : ((act.a2 > ns.hx) ? 1 : -1);
        const int ny = ns.hy + sy;
        const int nx = ns.hx + sx;
        if (can_step_legal(ns.hy, ns.hx, ny, nx, ctx)) {
            bool blocked = false;
            for (int i = 0; i < ns.n_mons; ++i) {
                if (ns.mons[i].my == ny && ns.mons[i].mx == nx && ns.mons[i].rem_hp > 0.0) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                ns.hy = ny;
                ns.hx = nx;
                ns.elbereth = 0.0;
            }
        }
    }

    // Compact alive monsters
    int w = 0;
    for (int i = 0; i < ns.n_mons; ++i) {
        if (ns.mons[i].rem_hp > 0.0) {
            if (w != i) ns.mons[w] = ns.mons[i];
            ++w;
        }
    }
    ns.n_mons = w;

    // Advance monsters on exact 12-tick NetHack energy clock
    double total_mean_dmg = 0.0;
    double total_special = 0.0;
    double total_burst_var = 0.0;
    double total_burst_lin = 0.0;
    const double eff_h_speed = ctx.h_speed * ns.h_speed_mult;

    for (int i = 0; i < ns.n_mons; ++i) {
        MonState& m = ns.mons[i];
        const MonStatic& ms = ctx.mon_statics[m.m_idx];
        if (m.disabled > 0) {
            m.disabled -= 1;
            continue;
        }
        const bool canceled = (m.disabled == -1);
        const double m_spd = ms.speed * ((m.disabled == -2) ? 0.67 : 1.0);
        m.energy += 12.0 * (m_spd / eff_h_speed);
        while (m.energy >= 12.0) {
            m.energy -= 12.0;
            const int dist = std::max(std::abs(m.my - ns.hy), std::abs(m.mx - ns.hx));
            if (dist == 1) {
                const double elb_leak = ms.respects_elbereth ? (1.0 - ns.elbereth) : 1.0;
                if (elb_leak > 0.01) {
                    const double md = ms.exp_dmg_act * elb_leak;
                    const double mb = ms.burst95_act * elb_leak;
                    total_mean_dmg += md;
                    if (!canceled) total_special += ms.special_act * elb_leak;
                    const double sd = std::max(0.0, (mb - md) / 1.645);
                    total_burst_var += sd * sd;
                    if (mb > total_burst_lin) total_burst_lin = mb;
                }
            } else if (dist > 1) {
                if (!canceled && ms.ranged_dmg_act > 0.0 && dist <= 7) {
                    bool hit_ranged = false;
                    if (ms.is_pyrolisk) {
                        hit_ranged = (ctx.soko_zoo_v1 && ctx.opaque)
                            ? couldsee_clear_path(ctx.opaque, ctx.H, ctx.W, m.my, m.mx, ns.hy, ns.hx)
                            : true;
                    } else {
                        hit_ranged = clear_ray(m.my, m.mx, ns.hy, ns.hx, 7, ctx);
                    }
                    if (hit_ranged) {
                        total_mean_dmg += ms.ranged_dmg_act;
                        const double sd_r = std::max(0.0, (ms.ranged_burst_act - ms.ranged_dmg_act) / 1.645);
                        total_burst_var += sd_r * sd_r;
                    }
                }
                if (!(dist <= 2 && ms.respects_elbereth && ns.elbereth >= 0.70)) {
                    int ny, nx;
                    greedy_monster_step(m.my, m.mx, ns.hy, ns.hx, ns, i, ctx, ny, nx);
                    m.my = static_cast<int16_t>(ny);
                    m.mx = static_cast<int16_t>(nx);
                }
            }
        }
    }

    if (total_mean_dmg > 0.0 || total_special > 0.0) {
        const double combined_burst95 = std::max(total_burst_lin, total_mean_dmg + 1.645 * std::sqrt(total_burst_var));
        const double p_turn_die = burst_death_prob(ns.hp, total_mean_dmg, combined_burst95);
        ns.p_dead = 1.0 - (1.0 - ns.p_dead) * (1.0 - p_turn_die);
        ns.hp -= (total_mean_dmg + 0.55 * total_special);
        if (ns.hp <= 0.0 && ns.p_dead < 0.98) ns.p_dead = 0.98;
    }

    return ns;
}

struct ThreatItem {
    double dpt;
    double burst;
    double ranged_dpt;
    double ttk;
    int dist;
};

static inline void eval_nn_raw(const SimState& state, const SimCtx& ctx, float& out_psurv, float& out_dhp) {
    const NNLeafCtx& nn = ctx.nn;
    const float hp_leaf = static_cast<float>(std::max(0.0, state.hp));
    const int py = state.hy;
    const int px = state.hx;
    const float max_hp = nn.max_hp_snap;

    float on_esc = 0.0f;
    float dist_esc = nn.prefix_27;
    if (nn.n_esc_stairs > 0) {
        int best_d = 20;
        for (int i = 0; i < nn.n_esc_stairs; ++i) {
            const int d = std::max(std::abs(static_cast<int>(nn.esc_sy[i]) - py),
                                   std::abs(static_cast<int>(nn.esc_sx[i]) - px));
            if (d == 0) on_esc = 1.0f;
            if (d < best_d) best_d = d;
        }
        dist_esc = static_cast<float>(best_d) / 20.0f;
    }

    float free_nb = nn.prefix_28;
    float is_corr = nn.prefix_29;
    if (nn.seen_walkable != nullptr) {
        int fn = 0;
        int wn = 0;
        for (int k = 0; k < 8; ++k) {
            const int ny = py + DIRS8[k][0];
            const int nx = px + DIRS8[k][1];
            if (ny >= 0 && ny < ctx.H && nx >= 0 && nx < ctx.W && nn.seen_walkable[ny * ctx.W + nx]) {
                ++fn;
            } else {
                ++wn;
            }
        }
        free_nb = static_cast<float>(fn) / 8.0f;
        is_corr = (wn >= 5) ? 1.0f : 0.0f;
    }

    const float on_elb = (state.elbereth >= 0.70) ? 1.0f : 0.0f;

    int r1 = 0, r2 = 0, r6 = 0, max_ml = 0, adj_ign = 0, adj_stalk = 0;
    double adj_dpt = 0.0;
    double sum_hp_r3 = 0.0;
    float fast_r3 = 0.0f, zapper_line = 0.0f, pyro_exp = 0.0f, poison_r3 = 0.0f;
    float adj_para = 0.0f, drainer = 0.0f, boss = 0.0f;
    const double h_spd = std::max(1.0, ctx.h_speed);

    for (int i = 0; i < state.n_mons; ++i) {
        const MonState& m = state.mons[i];
        const MonStatic& ms = ctx.mon_statics[m.m_idx];
        const NNMonMeta& mm = nn.mon_meta[m.m_idx];
        const int dy = m.my - py;
        const int dx = m.mx - px;
        const int d = std::max(std::abs(dy), std::abs(dx));
        if (d <= 6) ++r6;
        if (d <= 2) ++r2;
        if (d <= 3) {
            sum_hp_r3 += std::max(0.0, m.rem_hp);
            if (ms.speed > 12.0) fast_r3 = 1.0f;
            if (!nn.has_poison_res && mm.is_poison) poison_r3 = 1.0f;
        }
        if (d <= 1) {
            ++r1;
            adj_dpt += ms.exp_dmg_act * (ms.speed / h_spd);
            if (!ms.respects_elbereth) ++adj_ign;
            if (ms.is_stalker) ++adj_stalk;
            if (mm.is_para) adj_para = 1.0f;
        }
        if (mm.level > max_ml) max_ml = mm.level;
        if (mm.is_zapper && !nn.has_reflection && d <= 8) {
            if (dy == 0 || dx == 0 || std::abs(dy) == std::abs(dx)) zapper_line = 1.0f;
        }
        if (ms.is_pyrolisk && d <= 8) {
            if (ctx.opaque == nullptr) {
                pyro_exp = 1.0f;
            } else if (couldsee_clear_path(ctx.opaque, ctx.H, ctx.W, m.my, m.mx, py, px)) {
                pyro_exp = 1.0f;
            }
        }
        if (mm.is_drainer) drainer = 1.0f;
        if (mm.is_boss) boss = 1.0f;
    }

    const double hp_safe = std::max(1.0, static_cast<double>(hp_leaf));
    const double est_rem = adj_dpt * std::max(1.0, sum_hp_r3 / std::max(2.0, ctx.melee_dmg));
    const float leaf_outlook = static_cast<float>(
        std::max(-1.0, std::min(1.0, (static_cast<double>(hp_leaf) - est_rem) / static_cast<double>(max_hp)))
    );

    float dyn[NN_DYN_DIM] = {
        hp_leaf / 200.0f,
        hp_leaf / max_hp,
        on_esc,
        dist_esc,
        free_nb,
        is_corr,
        on_elb,
        static_cast<float>(r1),
        static_cast<float>(r2),
        static_cast<float>(r6),
        static_cast<float>(adj_dpt / 50.0),
        static_cast<float>(adj_dpt / hp_safe),
        static_cast<float>(max_ml) / 30.0f,
        fast_r3,
        static_cast<float>(adj_ign),
        static_cast<float>(adj_stalk),
        zapper_line,
        pyro_exp,
        poison_r3,
        adj_para,
        drainer,
        boss,
        static_cast<float>(std::log1p(sum_hp_r3)),
        leaf_outlook,
    };

    const int h1_dim = nn.h1_dim;
    const int h2_dim = nn.h2_dim;
    const int out_dim = nn.out_dim;
    const float cz = nn.clip_z;

    float h1[NN_MAX_H1];
    for (int k = 0; k < h1_dim; ++k) h1[k] = nn.h1_static[k];

    for (int j = 0; j < NN_DYN_DIM; ++j) {
        float x = dyn[j];
        if (x < nn.lo_dyn[j]) x = nn.lo_dyn[j];
        else if (x > nn.hi_dyn[j]) x = nn.hi_dyn[j];
        float z = (x - nn.mean_dyn[j]) * nn.inv_std_dyn[j];
        if (z < -cz) z = -cz;
        else if (z > cz) z = cz;
        if (z == 0.0f) continue;
        const float* wrow = nn.w1_dyn + j * h1_dim;
        for (int k = 0; k < h1_dim; ++k) {
            h1[k] += z * wrow[k];
        }
    }

    float h2[NN_MAX_H2];
    for (int m = 0; m < h2_dim; ++m) h2[m] = nn.b2[m];
    for (int k = 0; k < h1_dim; ++k) {
        const float a = h1[k];
        if (a <= 0.0f) continue;
        const float* wrow = nn.w2 + k * h2_dim;
        for (int m = 0; m < h2_dim; ++m) {
            h2[m] += a * wrow[m];
        }
    }

    float logit0 = nn.b3[0];
    float pred1 = nn.b3[1];
    for (int m = 0; m < h2_dim; ++m) {
        const float a = h2[m];
        if (a <= 0.0f) continue;
        const float* wrow = nn.w3 + m * out_dim;
        logit0 += a * wrow[0];
        pred1 += a * wrow[1];
    }

    if (logit0 < -20.0f) logit0 = -20.0f;
    else if (logit0 > 20.0f) logit0 = 20.0f;
    out_psurv = 1.0f / (1.0f + std::exp(-logit0));
    out_dhp = pred1;
}

static inline double nn_leaf_bonus(const SimState& state, const SimCtx& ctx) {
    const NNLeafCtx& nn = ctx.nn;
    double p_tot = 0.0;
    double dhp_clamped = 0.0;
    if (state.hp <= 0.0) {
        p_tot = 0.0;
        dhp_clamped = -1.0;
    } else if (state.escaped) {
        p_tot = std::max(0.0, 1.0 - state.p_dead) * 0.999;
        dhp_clamped = 0.0;
    } else if (state.n_mons == 0) {
        p_tot = std::max(0.0, 1.0 - state.p_dead) * 0.995;
        dhp_clamped = 0.25;
    } else {
        float ps = 0.5f, dhp = 0.0f;
        eval_nn_raw(state, ctx, ps, dhp);
        p_tot = std::max(0.0, 1.0 - state.p_dead) * static_cast<double>(ps);
        dhp_clamped = std::max(-1.0, std::min(0.5, static_cast<double>(dhp)));
    }
    return nn.w_surv * (p_tot - nn.surv_anchor) + nn.w_hp * dhp_clamped;
}

static double evaluate_leaf_physics(const SimState& state, const SimCtx& ctx) {
    const double death_w = ctx.pray_ok ? 460.0 : 360.0;
    double score = -death_w * state.p_dead;
    if (state.hp <= 0.0) return score - 120.0 + 0.2 * state.root_killed_dmg;
    if (state.escaped) {
        const double reluctance = ctx.in_soko ? 26.0 : 18.0;
        return score + state.hp - reluctance - state.resource_cost + 0.6 * state.root_killed_dmg;
    }
    if (ctx.has_zoo_wall && state.hx <= ctx.zoo_choke_wall_x) score -= 120.0;
    if (state.n_mons == 0) {
        return score + state.hp + 28.0 + 12.0 * state.root_kills + 0.7 * state.root_killed_dmg - state.resource_cost;
    }

    const int deg = static_cast<int>(ctx.deg_map[state.hy * ctx.W + state.hx]);
    const int max_engaged = std::max(1, std::min(state.n_mons, deg));

    ThreatItem threats[MAX_MONS];
    int nt = 0;
    double tot_rem_turns = 0.0;
    bool all_slower = true;
    bool any_ignorer = false;
    int min_dist = 99;
    const double eff_h_speed = ctx.h_speed * state.h_speed_mult;
    const double melee_div = std::max(2.0, ctx.melee_dmg);

    for (int i = 0; i < state.n_mons; ++i) {
        const MonState& m = state.mons[i];
        const MonStatic& ms = ctx.mon_statics[m.m_idx];
        const int d = std::max(std::abs(m.my - state.hy), std::abs(m.mx - state.hx));
        if (d < min_dist) min_dist = d;
        const double m_spd = ms.speed * ((m.disabled == -2) ? 0.67 : 1.0);
        if (m_spd >= eff_h_speed) all_slower = false;
        if (!ms.respects_elbereth) any_ignorer = true;
        if (ms.is_feye || ms.is_spore) continue;
        const double spd_r = m_spd / eff_h_speed;
        const double spec_eff = (m.disabled == -1) ? 0.0 : ms.special_act;
        double dpt = (ms.exp_dmg_act + 0.55 * spec_eff) * spd_r;
        double ranged_eff = (m.disabled == -1) ? 0.0 : ms.ranged_dmg_act;
        if (ranged_eff > 0.0 && ms.is_pyrolisk && ctx.soko_zoo_v1 && ctx.opaque) {
            if (!couldsee_clear_path(ctx.opaque, ctx.H, ctx.W, m.my, m.mx, state.hy, state.hx)) {
                ranged_eff = 0.0;
            }
        }
        const double ranged_dpt = ranged_eff * spd_r;
        const double ttk = m.rem_hp / melee_div;
        if (m.disabled > 0) dpt *= 0.25;
        threats[nt++] = {dpt, ms.burst95_act * std::max(1.0, std::ceil(spd_r)), ranged_dpt, ttk, d};
        tot_rem_turns += ttk;
    }

    std::stable_sort(threats, threats + nt, [](const ThreatItem& a, const ThreatItem& b) {
        return a.dpt > b.dpt;
    });

    double engaged_dpt = 0.0;
    double ranged_extra = 0.0;
    double top_burst = 0.0;
    const int eng_lim = std::min(nt, max_engaged);
    for (int i = 0; i < eng_lim; ++i) {
        engaged_dpt += threats[i].dpt;
        if (threats[i].dist <= 2) top_burst += threats[i].burst;
    }
    for (int i = eng_lim; i < nt; ++i) {
        ranged_extra += threats[i].ranged_dpt;
    }

    double kite_factor = 1.0;
    if (all_slower && ctx.can_ranged && ctx.ammo_count >= 3 && min_dist >= 2) kite_factor = 0.30;

    const double hp_frac = state.hp / std::max(1.0, ctx.hp_max);
    const double raw_rem_dmg = (engaged_dpt * kite_factor + ranged_extra) * std::min(20.0, tot_rem_turns);
    double est_rem_dmg = raw_rem_dmg;
    if (state.elbereth >= 0.70 && !any_ignorer) {
        if (hp_frac < 0.55 || (state.hp - raw_rem_dmg) < 0.20 * ctx.hp_max) {
            const double heal_gain = std::min(ctx.hp_max - state.hp, 0.45 * ctx.hp_max) * state.elbereth;
            est_rem_dmg = std::max(0.0, raw_rem_dmg - heal_gain);
            if (state.hp - raw_rem_dmg < 0.12 * ctx.hp_max) {
                est_rem_dmg *= (1.0 - 0.50 * state.elbereth);
            }
        } else {
            est_rem_dmg = raw_rem_dmg + 8.0;
        }
    }

    const double proj_end_hp = state.hp - est_rem_dmg;

    if (state.elbereth >= 0.70 && !any_ignorer) top_burst *= (1.0 - state.elbereth);
    if (top_burst >= state.hp * 0.85 && state.hp > 0.0) {
        const double leaf_p_die = burst_death_prob(
            state.hp, engaged_dpt * (!any_ignorer ? (1.0 - state.elbereth) : 1.0), top_burst
        );
        score -= (0.50 * death_w) * leaf_p_die;
    }

    if (proj_end_hp <= 0.0) score += proj_end_hp * 2.0 - 35.0;
    else score += proj_end_hp;

    if (nt >= 2 && deg <= 2) score += 10.0 * (nt - 1);
    const bool on_stairs = (ctx.usable_stairs != nullptr) && (ctx.usable_stairs[state.hy * ctx.W + state.hx] != 0);
    if (deg <= 1 && !on_stairs && state.elbereth < 0.70 && proj_end_hp < 0.45 * ctx.hp_max) score -= 18.0;

    if (ctx.stairs_dist != nullptr && proj_end_hp < 0.45 * ctx.hp_max) {
        const int sd = static_cast<int>(ctx.stairs_dist[state.hy * ctx.W + state.hx]);
        if (sd >= 0 && sd <= 6) {
            const double urgency = std::min(1.0, (0.45 * ctx.hp_max - proj_end_hp) / std::max(10.0, 0.45 * ctx.hp_max));
            score += urgency * (24.0 - 3.5 * sd);
        }
    }

    score += 0.85 * state.root_killed_dmg + 14.0 * state.root_kills - state.resource_cost;
    return score;
}

static double evaluate_leaf(const SimState& state, const SimCtx& ctx) {
    if (!ctx.nn.active) {
        return evaluate_leaf_physics(state, ctx);
    }
    if (ctx.nn.mode == 0) {
        return evaluate_leaf_physics(state, ctx) + nn_leaf_bonus(state, ctx);
    }
    // mode == 1: Pure NNUE leaf (exact 4-ply physics outcomes + calibrated NN survival/ΔHP;
    // replaces the 100-line hand-coded quiescence heuristics).
    const double death_w = ctx.pray_ok ? 460.0 : 360.0;
    double score = -death_w * state.p_dead;
    if (state.hp <= 0.0) {
        return score - 120.0 + 0.2 * state.root_killed_dmg + nn_leaf_bonus(state, ctx);
    }
    if (state.escaped) {
        const double reluctance = ctx.in_soko ? 26.0 : 18.0;
        return score + state.hp - reluctance - state.resource_cost
            + 0.6 * state.root_killed_dmg + nn_leaf_bonus(state, ctx);
    }
    if (ctx.has_zoo_wall && state.hx <= ctx.zoo_choke_wall_x) score -= 120.0;
    if (state.n_mons == 0) {
        return score + state.hp + 28.0 + 12.0 * state.root_kills
            + 0.7 * state.root_killed_dmg - state.resource_cost + nn_leaf_bonus(state, ctx);
    }
    score += state.hp + 0.85 * state.root_killed_dmg + 14.0 * state.root_kills - state.resource_cost;
    score += nn_leaf_bonus(state, ctx);
    return score;
}

static int expand_continuations(const SimState& state, const SimCtx& ctx, Action out[12]) {
    if (state.escaped || state.hp <= 0.0 || state.n_mons == 0) return 0;
    int nc = 0;
    const int hy = state.hy, hx = state.hx;

    // 1. Stairs
    if (ctx.usable_stairs && ctx.usable_stairs[hy * ctx.W + hx]) {
        bool adj_stalk = false;
        for (int i = 0; i < state.n_mons; ++i) {
            const MonState& m = state.mons[i];
            if (ctx.mon_statics[m.m_idx].is_stalker && std::max(std::abs(m.my - hy), std::abs(m.mx - hx)) <= 1) {
                adj_stalk = true;
                break;
            }
        }
        if (!adj_stalk) out[nc++] = {0, 0, 0, 0};
    }

    // 2. Best adjacent melee
    bool has_melee = false;
    double best_m_val = -1e9;
    int m_dy = 0, m_dx = 0;
    for (int i = 0; i < state.n_mons; ++i) {
        const MonState& m = state.mons[i];
        if (std::max(std::abs(m.my - hy), std::abs(m.mx - hx)) == 1) {
            const MonStatic& ms = ctx.mon_statics[m.m_idx];
            if (ms.is_feye) continue;
            if (ms.is_spore && state.hp <= 24.0) continue;
            const double val = (ms.exp_dmg_act + 0.5 * ms.special_act + 1.0) / std::max(3.0, m.rem_hp);
            if (val > best_m_val) {
                best_m_val = val;
                m_dy = m.my - hy;
                m_dx = m.mx - hx;
                has_melee = true;
            }
        }
    }
    if (has_melee) out[nc++] = {2, m_dy, m_dx, 0};

    // 3. Best clear-ray ranged shot
    if (ctx.can_ranged && ctx.ammo_count > 0) {
        bool has_r = false;
        double best_r_val = -1e9;
        int r_sy = 0, r_sx = 0;
        for (int i = 0; i < state.n_mons; ++i) {
            const MonState& m = state.mons[i];
            const int d = std::max(std::abs(m.my - hy), std::abs(m.mx - hx));
            if (d >= 1 && d <= ctx.ranged_range && (m.my == hy || m.mx == hx || std::abs(m.my - hy) == std::abs(m.mx - hx))) {
                if (clear_ray(hy, hx, m.my, m.mx, ctx.ranged_range, ctx)) {
                    const MonStatic& ms = ctx.mon_statics[m.m_idx];
                    const double val = (ms.exp_dmg_act + ms.ranged_dmg_act + 1.0) / std::max(3.0, m.rem_hp);
                    if (val > best_r_val) {
                        best_r_val = val;
                        r_sy = (m.my == hy) ? 0 : ((m.my > hy) ? 1 : -1);
                        r_sx = (m.mx == hx) ? 0 : ((m.mx > hx) ? 1 : -1);
                        has_r = true;
                    }
                }
            }
        }
        if (has_r) out[nc++] = {4, r_sy, r_sx, 0};
    }

    // 4. Best offensive wand zap
    if (ctx.n_cont_wands > 0) {
        bool has_z = false;
        double best_z_val = 0.0;
        int z_sy = 0, z_sx = 0, z_w = 0;
        for (int wi = 0; wi < ctx.n_cont_wands; ++wi) {
            const int wid = ctx.cont_wand_ids[wi];
            for (int i = 0; i < state.n_mons; ++i) {
                const MonState& m = state.mons[i];
                const int d = std::max(std::abs(m.my - hy), std::abs(m.mx - hx));
                if (d >= 1 && d <= 6 && (m.my == hy || m.mx == hx || std::abs(m.my - hy) == std::abs(m.mx - hx))) {
                    if (clear_ray(hy, hx, m.my, m.mx, 6, ctx)) {
                        const WandMonEffect& we = ctx.wand_eff[wid][m.m_idx];
                        if (we.dis < 0 && m.disabled == we.dis) continue;
                        const MonStatic& ms = ctx.mon_statics[m.m_idx];
                        double bonus = 0.0;
                        if (we.dis > 0) bonus = 12.0;
                        else if (we.dis == -1 && ms.is_cancellable) bonus = 18.0;
                        else if (we.dis == -2 && ms.speed >= 12.0) bonus = 10.0;
                        const double eff = std::min(m.rem_hp, we.dmg) + bonus;
                        if (eff > best_z_val) {
                            best_z_val = eff;
                            z_sy = (m.my == hy) ? 0 : ((m.my > hy) ? 1 : -1);
                            z_sx = (m.mx == hx) ? 0 : ((m.mx > hx) ? 1 : -1);
                            z_w = wid;
                            has_z = true;
                        }
                    }
                }
            }
        }
        if (has_z) out[nc++] = {5, z_sy, z_sx, z_w};
    }

    // 5. Smart 1-step moves (retreat, corridor, stairs)
    // Match CPython 3.12 8-slot set((dy, dx)) iteration order for exact tie-breaking parity.
    static constexpr uint64_t DIRS8_HASH[8] = {
        0x0d55f88325e43625ULL,  // 0: (-1, -1)
        0x23be106572993a50ULL,  // 1: (-1, 0)
        0x7e0dd92f5be9a1a9ULL,  // 2: (-1, 1)
        0x74368f52cafdac3cULL,  // 3: (0, -1)
        0xe4ee6fff010317c0ULL,  // 4: (0, 1)
        0xa1eb7be786f596edULL,  // 5: (1, -1)
        0xb85393c9d3aa9b18ULL,  // 6: (1, 0)
        0x746be2e2370f37eaULL,  // 7: (1, 1)
    };
    struct ScoredMove { int md, dg, dy, dx, ny, nx, dir_idx; };
    ScoredMove sm[8];
    int nm = 0;
    for (int d = 0; d < 8; ++d) {
        const int dy = DIRS8[d][0], dx = DIRS8[d][1];
        const int ny = hy + dy, nx = hx + dx;
        if (is_occupied(state, ny, nx, -1)) continue;
        if (!can_step_legal(hy, hx, ny, nx, ctx)) continue;
        if (ctx.has_zoo_wall && nx <= ctx.zoo_choke_wall_x) continue;
        int md = 99;
        for (int i = 0; i < state.n_mons; ++i) {
            const int dd = std::max(std::abs(ny - state.mons[i].my), std::abs(nx - state.mons[i].mx));
            if (dd < md) md = dd;
        }
        const int dg = static_cast<int>(ctx.deg_map[ny * ctx.W + nx]);
        sm[nm++] = {md, dg, dy, dx, ny, nx, d};
    }
    if (nm > 0) {
        int slot_dir[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        auto add_pick = [&](int dir_idx) {
            uint64_t h = DIRS8_HASH[dir_idx];
            uint64_t i = h & 7ULL;
            uint64_t perturb = h;
            while (true) {
                if (slot_dir[i] == -1) { slot_dir[i] = dir_idx; return; }
                if (slot_dir[i] == dir_idx) return;
                perturb >>= 5;
                i = (i * 5ULL + 1ULL + perturb) & 7ULL;
            }
        };
        // (a) Best retreat: max (md, -dg)
        int bi = 0;
        for (int k = 1; k < nm; ++k) {
            if (sm[k].md > sm[bi].md || (sm[k].md == sm[bi].md && -sm[k].dg > -sm[bi].dg)) bi = k;
        }
        add_pick(sm[bi].dir_idx);
        // (b) Best corridor: min (dg >= 2 ? dg : 9, -md)
        bi = 0;
        auto cor_k = [](const ScoredMove& m) { return (m.dg >= 2) ? m.dg : 9; };
        for (int k = 1; k < nm; ++k) {
            const int ck = cor_k(sm[k]), cb = cor_k(sm[bi]);
            if (ck < cb || (ck == cb && -sm[k].md < -sm[bi].md)) bi = k;
        }
        add_pick(sm[bi].dir_idx);
        // (c) Best stairs step
        if (ctx.stairs_dist) {
            bi = 0;
            auto st_d = [&](const ScoredMove& m) {
                const int v = static_cast<int>(ctx.stairs_dist[m.ny * ctx.W + m.nx]);
                return (v >= 0) ? v : 999;
            };
            int best_sd = st_d(sm[0]);
            for (int k = 1; k < nm; ++k) {
                const int v = st_d(sm[k]);
                if (v < best_sd) { best_sd = v; bi = k; }
            }
            if (best_sd >= 0 && best_sd <= 7) add_pick(sm[bi].dir_idx);
        }
        for (int s = 0; s < 8; ++s) {
            if (slot_dir[s] >= 0) {
                out[nc++] = {1, DIRS8[slot_dir[s]][0], DIRS8[slot_dir[s]][1], 0};
            }
        }
    }

    // 6. Wait or engrave Elbereth
    if (state.elbereth >= 0.70) {
        out[nc++] = {8, 0, 0, 0};
    } else if (ctx.can_engrave) {
        for (int i = 0; i < state.n_mons; ++i) {
            if (ctx.mon_statics[state.mons[i].m_idx].respects_elbereth) {
                out[nc++] = {7, 0, 0, 0};
                break;
            }
        }
    }
    return nc;
}

static PyObject* state_to_py_clean(const SimState& st) {
    PyObject* mons = PyTuple_New(st.n_mons);
    if (!mons) return nullptr;
    for (int i = 0; i < st.n_mons; ++i) {
        const MonState& m = st.mons[i];
        PyObject* mt = Py_BuildValue("(iiiddi)", (int)m.my, (int)m.mx, (int)m.m_idx, m.rem_hp, m.energy, (int)m.disabled);
        if (!mt) { Py_DECREF(mons); return nullptr; }
        PyTuple_SET_ITEM(mons, i, mt);
    }
    PyObject* tup = PyTuple_New(11);
    if (!tup) { Py_DECREF(mons); return nullptr; }
    PyTuple_SET_ITEM(tup, 0, PyLong_FromLong(st.hy));
    PyTuple_SET_ITEM(tup, 1, PyLong_FromLong(st.hx));
    PyTuple_SET_ITEM(tup, 2, PyFloat_FromDouble(st.hp));
    PyTuple_SET_ITEM(tup, 3, PyFloat_FromDouble(st.p_dead));
    PyTuple_SET_ITEM(tup, 4, PyFloat_FromDouble(st.elbereth));
    PyObject* esc_o = st.escaped ? Py_True : Py_False;
    Py_INCREF(esc_o);
    PyTuple_SET_ITEM(tup, 5, esc_o);
    PyTuple_SET_ITEM(tup, 6, PyFloat_FromDouble(st.resource_cost));
    PyTuple_SET_ITEM(tup, 7, mons);  // steals ref
    PyTuple_SET_ITEM(tup, 8, PyFloat_FromDouble(st.root_killed_dmg));
    PyTuple_SET_ITEM(tup, 9, PyLong_FromLong(st.root_kills));
    PyTuple_SET_ITEM(tup, 10, PyFloat_FromDouble(st.h_speed_mult));
    return tup;
}

static bool unpack_nn_pack(PyObject* nn_pack, SimCtx& ctx) {
    ctx.nn.active = false;
    if (nn_pack == nullptr || nn_pack == Py_None) return true;
    if (!PyTuple_Check(nn_pack) || PyTuple_GET_SIZE(nn_pack) != 14) {
        PyErr_SetString(PyExc_TypeError, "nn_pack must be None or a 14-tuple");
        return false;
    }
    // 0: scalars (mode, clip_z, max_hp_snap, p27, p28, p29, has_refl, has_pois, w_surv, w_hp, surv_anchor)
    PyObject* sc = PyTuple_GET_ITEM(nn_pack, 0);
    ctx.nn.mode = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(sc, 0)));
    ctx.nn.clip_z = static_cast<float>(PyFloat_AsDouble(PyTuple_GET_ITEM(sc, 1)));
    ctx.nn.max_hp_snap = static_cast<float>(PyFloat_AsDouble(PyTuple_GET_ITEM(sc, 2)));
    ctx.nn.prefix_27 = static_cast<float>(PyFloat_AsDouble(PyTuple_GET_ITEM(sc, 3)));
    ctx.nn.prefix_28 = static_cast<float>(PyFloat_AsDouble(PyTuple_GET_ITEM(sc, 4)));
    ctx.nn.prefix_29 = static_cast<float>(PyFloat_AsDouble(PyTuple_GET_ITEM(sc, 5)));
    ctx.nn.has_reflection = PyObject_IsTrue(PyTuple_GET_ITEM(sc, 6)) == 1;
    ctx.nn.has_poison_res = PyObject_IsTrue(PyTuple_GET_ITEM(sc, 7)) == 1;
    ctx.nn.w_surv = PyFloat_AsDouble(PyTuple_GET_ITEM(sc, 8));
    ctx.nn.w_hp = PyFloat_AsDouble(PyTuple_GET_ITEM(sc, 9));
    ctx.nn.surv_anchor = PyFloat_AsDouble(PyTuple_GET_ITEM(sc, 10));

    auto* h1_arr = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(nn_pack, 1));
    auto* w1d_arr = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(nn_pack, 2));
    auto* md_arr = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(nn_pack, 3));
    auto* isd_arr = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(nn_pack, 4));
    auto* lod_arr = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(nn_pack, 5));
    auto* hid_arr = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(nn_pack, 6));
    auto* w2_arr = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(nn_pack, 7));
    auto* b2_arr = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(nn_pack, 8));
    auto* w3_arr = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(nn_pack, 9));
    auto* b3_arr = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(nn_pack, 10));
    PyObject* sw_obj = PyTuple_GET_ITEM(nn_pack, 11);
    PyObject* esc_seq = PyTuple_GET_ITEM(nn_pack, 12);
    PyObject* mm_seq = PyTuple_GET_ITEM(nn_pack, 13);

    const int h1_dim = static_cast<int>(PyArray_DIM(h1_arr, 0));
    const int h2_dim = static_cast<int>(PyArray_DIM(b2_arr, 0));
    const int out_dim = static_cast<int>(PyArray_DIM(b3_arr, 0));
    if (h1_dim <= 0 || h1_dim > NN_MAX_H1 || h2_dim <= 0 || h2_dim > NN_MAX_H2 || out_dim < 2 || out_dim > 3) {
        PyErr_SetString(PyExc_ValueError, "nn_pack dims out of range");
        return false;
    }
    ctx.nn.h1_dim = h1_dim;
    ctx.nn.h2_dim = h2_dim;
    ctx.nn.out_dim = out_dim;
    ctx.nn.h1_static = static_cast<const float*>(PyArray_DATA(h1_arr));
    ctx.nn.w1_dyn = static_cast<const float*>(PyArray_DATA(w1d_arr));
    ctx.nn.mean_dyn = static_cast<const float*>(PyArray_DATA(md_arr));
    ctx.nn.inv_std_dyn = static_cast<const float*>(PyArray_DATA(isd_arr));
    ctx.nn.lo_dyn = static_cast<const float*>(PyArray_DATA(lod_arr));
    ctx.nn.hi_dyn = static_cast<const float*>(PyArray_DATA(hid_arr));
    ctx.nn.w2 = static_cast<const float*>(PyArray_DATA(w2_arr));
    ctx.nn.b2 = static_cast<const float*>(PyArray_DATA(b2_arr));
    ctx.nn.w3 = static_cast<const float*>(PyArray_DATA(w3_arr));
    ctx.nn.b3 = static_cast<const float*>(PyArray_DATA(b3_arr));
    ctx.nn.seen_walkable = (sw_obj == Py_None) ? nullptr : static_cast<const uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(sw_obj)));

    const Py_ssize_t n_esc = PyList_Check(esc_seq) ? PyList_GET_SIZE(esc_seq) : PyTuple_GET_SIZE(esc_seq);
    ctx.nn.n_esc_stairs = static_cast<int>(std::min<Py_ssize_t>(NN_MAX_STAIRS, n_esc));
    for (int i = 0; i < ctx.nn.n_esc_stairs; ++i) {
        PyObject* pt = PyList_Check(esc_seq) ? PyList_GET_ITEM(esc_seq, i) : PyTuple_GET_ITEM(esc_seq, i);
        ctx.nn.esc_sy[i] = static_cast<int16_t>(PyLong_AsLong(PyTuple_GET_ITEM(pt, 0)));
        ctx.nn.esc_sx[i] = static_cast<int16_t>(PyLong_AsLong(PyTuple_GET_ITEM(pt, 1)));
    }

    const Py_ssize_t n_mm = PyList_Check(mm_seq) ? PyList_GET_SIZE(mm_seq) : PyTuple_GET_SIZE(mm_seq);
    const int lim_mm = static_cast<int>(std::min<Py_ssize_t>(MAX_MONS, n_mm));
    for (int i = 0; i < lim_mm; ++i) {
        PyObject* t = PyList_Check(mm_seq) ? PyList_GET_ITEM(mm_seq, i) : PyTuple_GET_ITEM(mm_seq, i);
        ctx.nn.mon_meta[i] = {
            static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(t, 0))),
            PyObject_IsTrue(PyTuple_GET_ITEM(t, 1)) == 1,
            PyObject_IsTrue(PyTuple_GET_ITEM(t, 2)) == 1,
            PyObject_IsTrue(PyTuple_GET_ITEM(t, 3)) == 1,
            PyObject_IsTrue(PyTuple_GET_ITEM(t, 4)) == 1,
            PyObject_IsTrue(PyTuple_GET_ITEM(t, 5)) == 1,
        };
    }
    ctx.nn.active = true;
    return true;
}

}  // namespace

// beam_search_native(
//   root_tuple, root_actions_list,
//   walkable, doors, boulders_or_None, ray_passable, deg_map, stairs_dist_or_None, usable_stairs_or_None, opaque_or_None,
//   ctx_scalars_tuple, mon_statics_list, wand_is_ray_list, wand_eff_flat_list, cont_wand_ids_list,
//   depth, beam_width[, nn_pack_or_None]
// ) -> list[(score, state_tuple)]
static PyObject* py_beam_search_native(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 17 && nargs != 18) {
        PyErr_SetString(PyExc_TypeError, "beam_search_native expects 17 or 18 args");
        return nullptr;
    }
    PyObject* root_tup = args[0];
    PyObject* root_acts_seq = args[1];
    auto* wk_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    auto* dr_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    PyObject* bl_obj = args[4];
    auto* rp_arr = reinterpret_cast<PyArrayObject*>(args[5]);
    auto* dm_arr = reinterpret_cast<PyArrayObject*>(args[6]);
    PyObject* sd_obj = args[7];
    PyObject* us_obj = args[8];
    PyObject* op_obj = args[9];
    PyObject* ctx_sc = args[10];
    PyObject* ms_seq = args[11];
    PyObject* wr_seq = args[12];
    PyObject* we_seq = args[13];
    PyObject* cw_seq = args[14];
    const int depth = static_cast<int>(PyLong_AsLong(args[15]));
    const int beam_width = static_cast<int>(PyLong_AsLong(args[16]));

    SimCtx ctx{};
    ctx.H = static_cast<int>(PyArray_DIM(wk_arr, 0));
    ctx.W = static_cast<int>(PyArray_DIM(wk_arr, 1));
    ctx.walkable = static_cast<const uint8_t*>(PyArray_DATA(wk_arr));
    ctx.doors = static_cast<const uint8_t*>(PyArray_DATA(dr_arr));
    ctx.boulders = (bl_obj == Py_None) ? nullptr : static_cast<const uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(bl_obj)));
    ctx.ray_passable = static_cast<const uint8_t*>(PyArray_DATA(rp_arr));
    ctx.deg_map = static_cast<const int8_t*>(PyArray_DATA(dm_arr));
    ctx.stairs_dist = (sd_obj == Py_None) ? nullptr : static_cast<const int16_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(sd_obj)));
    ctx.usable_stairs = (us_obj == Py_None) ? nullptr : static_cast<const uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(us_obj)));
    ctx.opaque = (op_obj == Py_None) ? nullptr : static_cast<const uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(op_obj)));

    // Unpack ctx scalars
    ctx.h_speed = PyFloat_AsDouble(PyTuple_GET_ITEM(ctx_sc, 0));
    ctx.hp_max = PyFloat_AsDouble(PyTuple_GET_ITEM(ctx_sc, 1));
    ctx.melee_dmg = PyFloat_AsDouble(PyTuple_GET_ITEM(ctx_sc, 2));
    ctx.ranged_dmg = PyFloat_AsDouble(PyTuple_GET_ITEM(ctx_sc, 3));
    ctx.ranged_range = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(ctx_sc, 4)));
    ctx.ammo_count = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(ctx_sc, 5)));
    ctx.can_ranged = PyObject_IsTrue(PyTuple_GET_ITEM(ctx_sc, 6)) == 1;
    ctx.can_engrave = PyObject_IsTrue(PyTuple_GET_ITEM(ctx_sc, 7)) == 1;
    ctx.engrave_prob = PyFloat_AsDouble(PyTuple_GET_ITEM(ctx_sc, 8));
    ctx.pray_ok = PyObject_IsTrue(PyTuple_GET_ITEM(ctx_sc, 9)) == 1;
    ctx.in_soko = PyObject_IsTrue(PyTuple_GET_ITEM(ctx_sc, 10)) == 1;
    PyObject* zw_obj = PyTuple_GET_ITEM(ctx_sc, 11);
    ctx.has_zoo_wall = (zw_obj != Py_None);
    ctx.zoo_choke_wall_x = ctx.has_zoo_wall ? static_cast<int>(PyLong_AsLong(zw_obj)) : 0;
    ctx.soko_zoo_v1 = PyObject_IsTrue(PyTuple_GET_ITEM(ctx_sc, 12)) == 1;

    // Unpack mon_statics
    const Py_ssize_t n_ms = PyList_GET_SIZE(ms_seq);
    if (n_ms > MAX_MONS) {
        PyErr_SetString(PyExc_ValueError, "too many mon_statics");
        return nullptr;
    }
    ctx.n_mon_statics = static_cast<int>(n_ms);
    for (Py_ssize_t i = 0; i < n_ms; ++i) {
        PyObject* t = PyList_GET_ITEM(ms_seq, i);
        MonStatic& ms = ctx.mon_statics[i];
        ms.speed = PyFloat_AsDouble(PyTuple_GET_ITEM(t, 0));
        ms.ac = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(t, 1)));
        ms.exp_dmg_act = PyFloat_AsDouble(PyTuple_GET_ITEM(t, 2));
        ms.burst95_act = PyFloat_AsDouble(PyTuple_GET_ITEM(t, 3));
        ms.special_act = PyFloat_AsDouble(PyTuple_GET_ITEM(t, 4));
        ms.ranged_dmg_act = PyFloat_AsDouble(PyTuple_GET_ITEM(t, 5));
        ms.ranged_burst_act = PyFloat_AsDouble(PyTuple_GET_ITEM(t, 6));
        ms.respects_elbereth = PyObject_IsTrue(PyTuple_GET_ITEM(t, 7)) == 1;
        ms.is_stalker = PyObject_IsTrue(PyTuple_GET_ITEM(t, 8)) == 1;
        ms.is_feye = PyObject_IsTrue(PyTuple_GET_ITEM(t, 9)) == 1;
        ms.is_spore = PyObject_IsTrue(PyTuple_GET_ITEM(t, 10)) == 1;
        ms.is_pyrolisk = PyObject_IsTrue(PyTuple_GET_ITEM(t, 11)) == 1;
        ms.is_cancellable = PyObject_IsTrue(PyTuple_GET_ITEM(t, 12)) == 1;
    }

    // Unpack wands
    const Py_ssize_t n_w = PyList_GET_SIZE(wr_seq);
    if (n_w > MAX_WANDS) {
        PyErr_SetString(PyExc_ValueError, "too many wands");
        return nullptr;
    }
    ctx.n_wands = static_cast<int>(n_w);
    for (Py_ssize_t wi = 0; wi < n_w; ++wi) {
        ctx.wand_is_ray[wi] = PyObject_IsTrue(PyList_GET_ITEM(wr_seq, wi)) == 1;
        for (int mi = 0; mi < ctx.n_mon_statics; ++mi) {
            PyObject* et = PyList_GET_ITEM(we_seq, wi * ctx.n_mon_statics + mi);
            ctx.wand_eff[wi][mi] = {
                PyFloat_AsDouble(PyTuple_GET_ITEM(et, 0)),
                static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(et, 1))),
                PyFloat_AsDouble(PyTuple_GET_ITEM(et, 2)),
            };
        }
    }
    ctx.n_cont_wands = static_cast<int>(std::min<Py_ssize_t>(3, PyList_GET_SIZE(cw_seq)));
    for (int i = 0; i < ctx.n_cont_wands; ++i) {
        ctx.cont_wand_ids[i] = static_cast<int>(PyLong_AsLong(PyList_GET_ITEM(cw_seq, i)));
    }
    if (!unpack_nn_pack((nargs == 18) ? args[17] : nullptr, ctx)) {
        return nullptr;
    }

    // Unpack root state
    SimState root{};
    root.hy = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(root_tup, 0)));
    root.hx = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(root_tup, 1)));
    root.hp = PyFloat_AsDouble(PyTuple_GET_ITEM(root_tup, 2));
    root.p_dead = PyFloat_AsDouble(PyTuple_GET_ITEM(root_tup, 3));
    root.elbereth = PyFloat_AsDouble(PyTuple_GET_ITEM(root_tup, 4));
    root.escaped = PyObject_IsTrue(PyTuple_GET_ITEM(root_tup, 5)) == 1;
    root.resource_cost = PyFloat_AsDouble(PyTuple_GET_ITEM(root_tup, 6));
    PyObject* rmons = PyTuple_GET_ITEM(root_tup, 7);
    const Py_ssize_t n_rm = PyTuple_GET_SIZE(rmons);
    if (n_rm > MAX_MONS) {
        PyErr_SetString(PyExc_ValueError, "too many monsters");
        return nullptr;
    }
    root.n_mons = static_cast<int>(n_rm);
    for (Py_ssize_t i = 0; i < n_rm; ++i) {
        PyObject* mt = PyTuple_GET_ITEM(rmons, i);
        root.mons[i] = {
            static_cast<int16_t>(PyLong_AsLong(PyTuple_GET_ITEM(mt, 0))),
            static_cast<int16_t>(PyLong_AsLong(PyTuple_GET_ITEM(mt, 1))),
            static_cast<int16_t>(PyLong_AsLong(PyTuple_GET_ITEM(mt, 2))),
            static_cast<int16_t>(PyLong_AsLong(PyTuple_GET_ITEM(mt, 5))),
            PyFloat_AsDouble(PyTuple_GET_ITEM(mt, 3)),
            PyFloat_AsDouble(PyTuple_GET_ITEM(mt, 4)),
        };
    }
    root.root_killed_dmg = PyFloat_AsDouble(PyTuple_GET_ITEM(root_tup, 8));
    root.root_kills = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(root_tup, 9)));
    root.h_speed_mult = PyFloat_AsDouble(PyTuple_GET_ITEM(root_tup, 10));

    // Unpack root actions
    const Py_ssize_t n_ra = PyList_GET_SIZE(root_acts_seq);
    std::vector<Action> r_acts(n_ra);
    for (Py_ssize_t i = 0; i < n_ra; ++i) {
        PyObject* at = PyList_GET_ITEM(root_acts_seq, i);
        r_acts[i] = {
            static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(at, 0))),
            static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(at, 1))),
            static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(at, 2))),
            static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(at, 3))),
        };
    }

    // Ply 1
    std::vector<std::pair<double, SimState>> ply1(n_ra);
    for (Py_ssize_t i = 0; i < n_ra; ++i) {
        SimState s1 = simulate_ply(root, r_acts[i], ctx);
        double sc = evaluate_leaf(s1, ctx);
        ply1[i] = {sc, s1};
    }

    std::vector<std::pair<double, SimState>> results = ply1;
    if (depth > 1 && n_ra > 0) {
        double best_p1 = ply1[0].first;
        for (Py_ssize_t i = 1; i < n_ra; ++i) {
            if (ply1[i].first > best_p1) best_p1 = ply1[i].first;
        }
        std::vector<int> ranked(n_ra);
        for (Py_ssize_t i = 0; i < n_ra; ++i) ranked[i] = static_cast<int>(i);
        std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) {
            return ply1[a].first > ply1[b].first;
        });
        std::vector<uint8_t> expand(n_ra, 0);
        for (int k = 0; k < std::min<int>(6, static_cast<int>(n_ra)); ++k) expand[ranked[k]] = 1;
        for (Py_ssize_t i = 0; i < n_ra; ++i) {
            if (r_acts[i].kind != 1 || ply1[i].first >= best_p1 - 45.0) expand[i] = 1;
        }

        std::vector<SimState> frontier;
        std::vector<std::pair<double, SimState>> next_nodes;
        frontier.reserve(static_cast<size_t>(beam_width));
        next_nodes.reserve(64);
        Action cands[12];

        for (Py_ssize_t i = 0; i < n_ra; ++i) {
            if (!expand[i]) continue;
            double best_val = ply1[i].first;
            SimState best_st = ply1[i].second;
            if (best_st.escaped || best_st.hp <= 0.0 || best_st.n_mons == 0) continue;

            frontier.clear();
            frontier.push_back(best_st);
            for (int ply = 1; ply < depth; ++ply) {
                next_nodes.clear();
                for (const SimState& st : frontier) {
                    if (st.escaped || st.hp <= 0.0 || st.n_mons == 0) {
                        next_nodes.push_back({evaluate_leaf(st, ctx), st});
                        continue;
                    }
                    const int nc = expand_continuations(st, ctx, cands);
                    if (nc == 0) {
                        next_nodes.push_back({evaluate_leaf(st, ctx), st});
                        continue;
                    }
                    for (int ci = 0; ci < nc; ++ci) {
                        SimState cst = simulate_ply(st, cands[ci], ctx);
                        next_nodes.push_back({evaluate_leaf(cst, ctx), cst});
                    }
                }
                if (next_nodes.empty()) break;
                std::stable_sort(next_nodes.begin(), next_nodes.end(), [](const auto& a, const auto& b) {
                    return a.first > b.first;
                });
                best_val = next_nodes[0].first;
                best_st = next_nodes[0].second;
                frontier.clear();
                const int keep = std::min<int>(beam_width, static_cast<int>(next_nodes.size()));
                for (int k = 0; k < keep; ++k) frontier.push_back(next_nodes[k].second);
            }
            results[i] = {best_val, best_st};
        }
    }

    PyObject* out_list = PyList_New(n_ra);
    if (!out_list) return nullptr;
    for (Py_ssize_t i = 0; i < n_ra; ++i) {
        PyObject* st_py = state_to_py_clean(results[i].second);
        if (!st_py) { Py_DECREF(out_list); return nullptr; }
        PyObject* pair = PyTuple_New(2);
        if (!pair) { Py_DECREF(st_py); Py_DECREF(out_list); return nullptr; }
        PyTuple_SET_ITEM(pair, 0, PyFloat_FromDouble(results[i].first));
        PyTuple_SET_ITEM(pair, 1, st_py);
        PyList_SET_ITEM(out_list, i, pair);
    }
    return out_list;
}

// bfs_from_sources(walkable, doors, boulders_or_None, sources_list, max_dist) -> int16[H,W]
static PyObject* py_bfs_from_sources(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 5) {
        PyErr_SetString(PyExc_TypeError, "bfs_from_sources expects 5 args");
        return nullptr;
    }
    auto* wk_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* dr_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    PyObject* bl_obj = args[2];
    PyObject* src_seq = args[3];
    const int max_dist = static_cast<int>(PyLong_AsLong(args[4]));

    SimCtx ctx{};
    ctx.H = static_cast<int>(PyArray_DIM(wk_arr, 0));
    ctx.W = static_cast<int>(PyArray_DIM(wk_arr, 1));
    ctx.walkable = static_cast<const uint8_t*>(PyArray_DATA(wk_arr));
    ctx.doors = static_cast<const uint8_t*>(PyArray_DATA(dr_arr));
    ctx.boulders = (bl_obj == Py_None) ? nullptr : static_cast<const uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(bl_obj)));

    npy_intp dims[2] = {ctx.H, ctx.W};
    PyObject* out_obj = PyArray_EMPTY(2, dims, NPY_INT16, 0);
    if (!out_obj) return nullptr;
    auto* dist = static_cast<int16_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_obj)));
    const int total = ctx.H * ctx.W;
    for (int i = 0; i < total; ++i) dist[i] = -1;

    int16_t qy[4096], qx[4096], qd[4096];
    int head = 0, tail = 0;
    const Py_ssize_t ns = PyList_GET_SIZE(src_seq);
    for (Py_ssize_t i = 0; i < ns; ++i) {
        PyObject* pt = PyList_GET_ITEM(src_seq, i);
        const int sy = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(pt, 0)));
        const int sx = static_cast<int>(PyLong_AsLong(PyTuple_GET_ITEM(pt, 1)));
        if (sy >= 0 && sy < ctx.H && sx >= 0 && sx < ctx.W) {
            dist[sy * ctx.W + sx] = 0;
            qy[tail] = static_cast<int16_t>(sy);
            qx[tail] = static_cast<int16_t>(sx);
            qd[tail] = 0;
            ++tail;
        }
    }
    while (head < tail) {
        const int y = qy[head], x = qx[head], d = qd[head];
        ++head;
        if (d >= max_dist) continue;
        const int nd = d + 1;
        for (int k = 0; k < 8; ++k) {
            const int ny = y + DIRS8[k][0], nx = x + DIRS8[k][1];
            if (ny < 0 || ny >= ctx.H || nx < 0 || nx >= ctx.W) continue;
            if (dist[ny * ctx.W + nx] != -1) continue;
            if (can_step_legal(ny, nx, y, x, ctx)) {
                dist[ny * ctx.W + nx] = static_cast<int16_t>(nd);
                qy[tail] = static_cast<int16_t>(ny);
                qx[tail] = static_cast<int16_t>(nx);
                qd[tail] = static_cast<int16_t>(nd);
                ++tail;
            }
        }
    }
    return out_obj;
}

static PyMethodDef FastTacticalMethods[] = {
    {"beam_search_native", reinterpret_cast<PyCFunction>(py_beam_search_native), METH_FASTCALL, "Native M4 C++ 4-ply beam-expectimax search"},
    {"bfs_from_sources", reinterpret_cast<PyCFunction>(py_bfs_from_sources), METH_FASTCALL, "Native M4 C++ local BFS from stair sources"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef fasttacticalmodule = {
    PyModuleDef_HEAD_INIT,
    "_fasttactical",
    "Native Apple M4 C++17 TacticalEngineV2 beam search",
    -1,
    FastTacticalMethods
};

PyMODINIT_FUNC PyInit__fasttactical(void) {
    import_array();
    return PyModule_Create(&fasttacticalmodule);
}
