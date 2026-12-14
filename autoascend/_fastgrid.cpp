// Fast C++17 Python C-API extension for AutoAscend's hottest 21x79 grid kernels.
// Zero Numba dispatcher boxing, zero heap allocations in hot loops, 100% bit-identical.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

static inline bool is_c_contig_2d(PyArrayObject* arr, int typenum) {
    return PyArray_Check(arr) &&
           PyArray_NDIM(arr) == 2 &&
           PyArray_TYPE(arr) == typenum &&
           PyArray_IS_C_CONTIGUOUS(arr);
}

// isin(arr: int16[H,W], mi: int, ma: int, mask: uint8/bool[L]) -> bool[H,W]
static PyObject* py_isin(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "isin expects 4 positional args");
        return nullptr;
    }
    PyArrayObject* arr = reinterpret_cast<PyArrayObject*>(args[0]);
    PyArrayObject* mask = reinterpret_cast<PyArrayObject*>(args[3]);
    if (!is_c_contig_2d(arr, NPY_INT16) || !PyArray_Check(mask) ||
        PyArray_NDIM(mask) != 1 || !PyArray_IS_C_CONTIGUOUS(mask) ||
        (PyArray_TYPE(mask) != NPY_BOOL && PyArray_TYPE(mask) != NPY_UINT8)) {
        PyErr_SetString(PyExc_TypeError, "isin expects C-contiguous int16[H,W] and bool[L]");
        return nullptr;
    }
    const int mi = static_cast<int>(PyLong_AsLong(args[1]));
    const int ma = static_cast<int>(PyLong_AsLong(args[2]));
    const npy_intp* dims = PyArray_DIMS(arr);
    const npy_intp n = dims[0] * dims[1];

    PyObject* out_obj = PyArray_EMPTY(2, dims, NPY_BOOL, 0);
    if (!out_obj) return nullptr;
    auto* out = static_cast<uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_obj)));
    const auto* src = static_cast<const int16_t*>(PyArray_DATA(arr));
    const auto* lut = static_cast<const uint8_t*>(PyArray_DATA(mask));

    for (npy_intp i = 0; i < n; ++i) {
        const int v = static_cast<int>(src[i]);
        out[i] = (v >= mi && v <= ma) ? lut[v - mi] : 0;
    }
    return out_obj;
}

// any_in(arr: int16[H,W], mi: int, ma: int, mask: uint8/bool[L]) -> bool (short-circuit, zero alloc)
static PyObject* py_any_in(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "any_in expects 4 positional args");
        return nullptr;
    }
    PyArrayObject* arr = reinterpret_cast<PyArrayObject*>(args[0]);
    PyArrayObject* mask = reinterpret_cast<PyArrayObject*>(args[3]);
    if (!is_c_contig_2d(arr, NPY_INT16) || !PyArray_Check(mask) ||
        PyArray_NDIM(mask) != 1 || !PyArray_IS_C_CONTIGUOUS(mask) ||
        (PyArray_TYPE(mask) != NPY_BOOL && PyArray_TYPE(mask) != NPY_UINT8)) {
        PyErr_SetString(PyExc_TypeError, "any_in expects C-contiguous int16[H,W] and bool[L]");
        return nullptr;
    }
    const int mi = static_cast<int>(PyLong_AsLong(args[1]));
    const int ma = static_cast<int>(PyLong_AsLong(args[2]));
    const npy_intp* dims = PyArray_DIMS(arr);
    const npy_intp n = dims[0] * dims[1];
    const auto* src = static_cast<const int16_t*>(PyArray_DATA(arr));
    const auto* lut = static_cast<const uint8_t*>(PyArray_DATA(mask));

    for (npy_intp i = 0; i < n; ++i) {
        const int v = static_cast<int>(src[i]);
        if (v >= mi && v <= ma && lut[v - mi]) {
            Py_RETURN_TRUE;
        }
    }
    Py_RETURN_FALSE;
}

// bfs(y: int, x: int, walkable: bool[H,W], walkable_diag: bool[H,W], can_squeeze: bool) -> int32[H,W]
static PyObject* py_bfs(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 5) {
        PyErr_SetString(PyExc_TypeError, "bfs expects 5 positional args");
        return nullptr;
    }
    const int sy = static_cast<int>(PyLong_AsLong(args[0]));
    const int sx = static_cast<int>(PyLong_AsLong(args[1]));
    PyArrayObject* w_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    PyArrayObject* wd_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    const bool can_squeeze = PyObject_IsTrue(args[4]) == 1;

    if (!is_c_contig_2d(w_arr, NPY_BOOL) || !is_c_contig_2d(wd_arr, NPY_BOOL)) {
        PyErr_SetString(PyExc_TypeError, "bfs expects C-contiguous bool[H,W] masks");
        return nullptr;
    }
    const int H = static_cast<int>(PyArray_DIM(w_arr, 0));
    const int W = static_cast<int>(PyArray_DIM(w_arr, 1));
    const int total = H * W;
    if (total > 4096) {
        PyErr_SetString(PyExc_ValueError, "bfs grid exceeds stack buffer (4096)");
        return nullptr;
    }

    npy_intp dims[2] = {H, W};
    PyObject* dis_obj = PyArray_EMPTY(2, dims, NPY_INT32, 0);
    if (!dis_obj) return nullptr;
    auto* dis = static_cast<int32_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(dis_obj)));
    std::memset(dis, 0xFF, static_cast<size_t>(total) * sizeof(int32_t));  // all -1

    const auto* w = static_cast<const uint8_t*>(PyArray_DATA(w_arr));
    const auto* wd = static_cast<const uint8_t*>(PyArray_DATA(wd_arr));

    int16_t qy[4096];
    int16_t qx[4096];
    int head = 0, tail = 0;
    if (sy >= 0 && sy < H && sx >= 0 && sx < W) {
        dis[sy * W + sx] = 0;
        qy[tail] = static_cast<int16_t>(sy);
        qx[tail] = static_cast<int16_t>(sx);
        ++tail;
    }

    while (head < tail) {
        const int y = qy[head];
        const int x = qx[head];
        ++head;
        const int base = y * W + x;
        const int next_d = dis[base] + 1;
        const uint8_t wd_here = wd[base];

        for (int dy = -1; dy <= 1; ++dy) {
            const int py = y + dy;
            if (py < 0 || py >= H) continue;
            const int prow = py * W;
            for (int dx = -1; dx <= 1; ++dx) {
                if (dy == 0 && dx == 0) continue;
                const int px = x + dx;
                if (px < 0 || px >= W) continue;
                const int pidx = prow + px;
                if (dis[pidx] != -1 || !w[pidx]) continue;
                if (dy != 0 && dx != 0) {
                    if (!(wd[pidx] && wd_here && (can_squeeze || w[prow + x] || w[y * W + px]))) {
                        continue;
                    }
                }
                dis[pidx] = next_d;
                qy[tail] = static_cast<int16_t>(py);
                qx[tail] = static_cast<int16_t>(px);
                ++tail;
            }
        }
    }
    return dis_obj;
}

// grids_equal_tuple(cur_tuple, prev_tuple) -> bool using raw C memcmp (zero alloc!)
static PyObject* py_grids_equal_tuple(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2 || !PyTuple_Check(args[0]) || !PyTuple_Check(args[1])) {
        PyErr_SetString(PyExc_TypeError, "grids_equal_tuple expects 2 tuples of contiguous arrays");
        return nullptr;
    }
    const Py_ssize_t n = PyTuple_GET_SIZE(args[0]);
    if (n != PyTuple_GET_SIZE(args[1])) {
        Py_RETURN_FALSE;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        auto* a = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(args[0], i));
        auto* b = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(args[1], i));
        if (!PyArray_Check(a) || !PyArray_Check(b) ||
            !PyArray_IS_C_CONTIGUOUS(a) || !PyArray_IS_C_CONTIGUOUS(b) ||
            PyArray_TYPE(a) != PyArray_TYPE(b) ||
            PyArray_NBYTES(a) != PyArray_NBYTES(b)) {
            Py_RETURN_FALSE;
        }
        const npy_intp nb = PyArray_NBYTES(a);
        if (nb > 0 && std::memcmp(PyArray_DATA(a), PyArray_DATA(b), static_cast<size_t>(nb)) != 0) {
            Py_RETURN_FALSE;
        }
    }
    Py_RETURN_TRUE;
}

// copy_grids_into(src_tuple, dst_tuple) -> None (in-place memcpy, zero heap alloc!)
static PyObject* py_copy_grids_into(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2 || !PyTuple_Check(args[0]) || !PyTuple_Check(args[1])) {
        PyErr_SetString(PyExc_TypeError, "copy_grids_into expects 2 tuples of contiguous arrays");
        return nullptr;
    }
    const Py_ssize_t n = PyTuple_GET_SIZE(args[0]);
    for (Py_ssize_t i = 0; i < n; ++i) {
        auto* src = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(args[0], i));
        auto* dst = reinterpret_cast<PyArrayObject*>(PyTuple_GET_ITEM(args[1], i));
        const npy_intp nb = PyArray_NBYTES(src);
        if (nb > 0) {
            std::memcpy(PyArray_DATA(dst), PyArray_DATA(src), static_cast<size_t>(nb));
        }
    }
    Py_RETURN_NONE;
}

// to_search_prio(search_count: int32/int64[H,W], is_door, is_stone, is_wall, walkable: bool[H,W], dis: int32[H,W]) -> float32[H,W]
static PyObject* py_to_search_prio(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "to_search_prio expects 6 positional args");
        return nullptr;
    }
    auto* sc_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* door_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    auto* stone_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    auto* wall_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    auto* walk_arr = reinterpret_cast<PyArrayObject*>(args[4]);
    auto* dis_arr = reinterpret_cast<PyArrayObject*>(args[5]);

    const int sc_type = PyArray_TYPE(sc_arr);
    if (!PyArray_Check(sc_arr) || PyArray_NDIM(sc_arr) != 2 || !PyArray_IS_C_CONTIGUOUS(sc_arr) ||
        (sc_type != NPY_INT32 && sc_type != NPY_INT64 && sc_type != NPY_INT16) ||
        !is_c_contig_2d(door_arr, NPY_BOOL) || !is_c_contig_2d(stone_arr, NPY_BOOL) ||
        !is_c_contig_2d(wall_arr, NPY_BOOL) || !is_c_contig_2d(walk_arr, NPY_BOOL) ||
        !is_c_contig_2d(dis_arr, NPY_INT32)) {
        PyErr_SetString(PyExc_TypeError, "to_search_prio invalid array types/contiguity");
        return nullptr;
    }
    const int H = static_cast<int>(PyArray_DIM(sc_arr, 0));
    const int W = static_cast<int>(PyArray_DIM(sc_arr, 1));
    npy_intp dims[2] = {H, W};
    PyObject* prio_obj = PyArray_EMPTY(2, dims, NPY_FLOAT32, 0);
    if (!prio_obj) return nullptr;

    auto* prio = static_cast<float*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(prio_obj)));
    const auto* is_door = static_cast<const uint8_t*>(PyArray_DATA(door_arr));
    const auto* is_stone = static_cast<const uint8_t*>(PyArray_DATA(stone_arr));
    const auto* is_wall = static_cast<const uint8_t*>(PyArray_DATA(wall_arr));
    const auto* walk = static_cast<const uint8_t*>(PyArray_DATA(walk_arr));
    const auto* dis = static_cast<const int32_t*>(PyArray_DATA(dis_arr));
    const float neg_inf = -std::numeric_limits<float>::infinity();

    const auto* sc32 = (sc_type == NPY_INT32) ? static_cast<const int32_t*>(PyArray_DATA(sc_arr)) : nullptr;
    const auto* sc64 = (sc_type == NPY_INT64) ? static_cast<const int64_t*>(PyArray_DATA(sc_arr)) : nullptr;
    const auto* sc16 = (sc_type == NPY_INT16) ? static_cast<const int16_t*>(PyArray_DATA(sc_arr)) : nullptr;

    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int idx = row + x;
            if (!walk[idx] || dis[idx] == -1) {
                prio[idx] = neg_inf;
                continue;
            }
            int stones = 0, walls = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = y - dy;
                if (ny < 0 || ny >= H) continue;
                const int nrow = ny * W;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dy == 0 && dx == 0) continue;
                    const int nx = x - dx;
                    if (nx < 0 || nx >= W) continue;
                    const int nidx = nrow + nx;
                    stones += is_stone[nidx];
                    walls += is_wall[nidx];
                }
            }
            if (stones == 0 && walls == 0) {
                prio[idx] = neg_inf;
                continue;
            }
            float sc = sc32 ? static_cast<float>(sc32[idx])
                            : (sc64 ? static_cast<float>(sc64[idx]) : static_cast<float>(sc16[idx]));
            float p = -1.0f - sc * sc * 2.0f;
            if (is_door[idx] && stones > 3) p += 250.0f;
            int w4 = 0;
            if (y > 0 && walk[idx - W]) ++w4;
            if (y + 1 < H && walk[idx + W]) ++w4;
            if (x > 0 && walk[idx - 1]) ++w4;
            if (x + 1 < W && walk[idx + 1]) ++w4;
            if (w4 <= 1) p += 250.0f;
            prio[idx] = p;
        }
    }
    return prio_obj;
}

// update_level_core(glyphs: i16[H,W], walkable: bool[H,W], seen: bool[H,W], objects: i16[H,W],
//                   gflags: u8[M], door_obj_fix: bool) -> None
// Bitmask in gflags[g]:
//   bit 0 (1):  floor/stairs/door_opened/traps/altar/fountain(/sink) -> walkable=1, seen=1, objects=g
//   bit 1 (2):  mons/pets/bodies/objects/statues -> seen=1, if objects==-1: walkable=1
//   bit 2 (4):  bodies/objects (for door_obj_fix)
//   bit 3 (8):  door_closed/wall (existing objects check for door_obj_fix)
//   bit 4 (16): wall/door_closed/bars -> seen=1, objects=g, walkable=0
//   bit 5 (32): wet (water/lava) -> seen=1, objects=g, walkable=0
static PyObject* py_update_level_core(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "update_level_core expects 6 positional args");
        return nullptr;
    }
    auto* g_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* w_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    auto* s_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    auto* o_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    auto* f_arr = reinterpret_cast<PyArrayObject*>(args[4]);
    const bool door_obj_fix = PyObject_IsTrue(args[5]) == 1;

    if (!is_c_contig_2d(g_arr, NPY_INT16) || !is_c_contig_2d(w_arr, NPY_BOOL) ||
        !is_c_contig_2d(s_arr, NPY_BOOL) || !is_c_contig_2d(o_arr, NPY_INT16) ||
        !PyArray_Check(f_arr) || PyArray_NDIM(f_arr) != 1 ||
        PyArray_TYPE(f_arr) != NPY_UINT8 || !PyArray_IS_C_CONTIGUOUS(f_arr)) {
        PyErr_SetString(PyExc_TypeError, "update_level_core invalid array types/contiguity");
        return nullptr;
    }
    const npy_intp n = PyArray_DIM(g_arr, 0) * PyArray_DIM(g_arr, 1);
    const npy_intp flen = PyArray_DIM(f_arr, 0);

    const auto* g = static_cast<const int16_t*>(PyArray_DATA(g_arr));
    auto* w = static_cast<uint8_t*>(PyArray_DATA(w_arr));
    auto* s = static_cast<uint8_t*>(PyArray_DATA(s_arr));
    auto* o = static_cast<int16_t*>(PyArray_DATA(o_arr));
    const auto* fl = static_cast<const uint8_t*>(PyArray_DATA(f_arr));

    for (npy_intp i = 0; i < n; ++i) {
        const int gv = static_cast<int>(g[i]);
        const uint8_t fg = (gv >= 0 && gv < flen) ? fl[gv] : 0;
        if (fg & 1) {
            w[i] = 1;
            s[i] = 1;
            o[i] = static_cast<int16_t>(gv);
        }
        if (fg & 2) {
            s[i] = 1;
            if (o[i] == -1) {
                w[i] = 1;
            }
        }
        if (door_obj_fix && (fg & 4)) {
            const int ov = static_cast<int>(o[i]);
            if (ov >= 0 && ov < flen && (fl[ov] & 8)) {
                o[i] = -1;
                w[i] = 1;
            }
        }
        if (fg & 16) {
            s[i] = 1;
            o[i] = static_cast<int16_t>(gv);
            w[i] = 0;
        }
        if (fg & 32) {
            s[i] = 1;
            o[i] = static_cast<int16_t>(gv);
            w[i] = 0;
        }
    }
    Py_RETURN_NONE;
}

// dilate_visit(stone: bool[H,W], doors: bool[H,W], diagonal_doors: bool) -> bool[H,W]
static PyObject* py_dilate_visit(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "dilate_visit expects 3 positional args");
        return nullptr;
    }
    auto* st_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* dr_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    const bool diag_doors = PyObject_IsTrue(args[2]) == 1;
    if (!is_c_contig_2d(st_arr, NPY_BOOL) || !is_c_contig_2d(dr_arr, NPY_BOOL)) {
        PyErr_SetString(PyExc_TypeError, "dilate_visit expects C-contiguous bool[H,W]");
        return nullptr;
    }
    const int H = static_cast<int>(PyArray_DIM(st_arr, 0));
    const int W = static_cast<int>(PyArray_DIM(st_arr, 1));
    npy_intp dims[2] = {H, W};
    PyObject* out_obj = PyArray_ZEROS(2, dims, NPY_BOOL, 0);
    if (!out_obj) return nullptr;

    const auto* st = static_cast<const uint8_t*>(PyArray_DATA(st_arr));
    const auto* dr = static_cast<const uint8_t*>(PyArray_DATA(dr_arr));
    auto* out = static_cast<uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_obj)));

    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int idx = row + x;
            const uint8_t s = st[idx];
            const uint8_t d = dr[idx];
            if (!s && !d) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                const int ny = y + dy;
                if (ny < 0 || ny >= H) continue;
                const int nrow = ny * W;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dy == 0 && dx == 0) continue;
                    const int nx = x + dx;
                    if (nx < 0 || nx >= W) continue;
                    if (s || (d && (dy == 0 || dx == 0 || diag_doors))) {
                        out[nrow + nx] = 1;
                    }
                }
            }
        }
    }
    return out_obj;
}

// has_hostile(monster_mask: bool[H,W], peaceful_mask: bool[H,W]) -> bool (short-circuit, zero alloc)
static PyObject* py_has_hostile(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "has_hostile expects 2 positional args");
        return nullptr;
    }
    auto* m_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* p_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    if (!is_c_contig_2d(m_arr, NPY_BOOL) || !is_c_contig_2d(p_arr, NPY_BOOL)) {
        PyErr_SetString(PyExc_TypeError, "has_hostile expects C-contiguous bool[H,W]");
        return nullptr;
    }
    const npy_intp n = PyArray_DIM(m_arr, 0) * PyArray_DIM(m_arr, 1);
    const auto* m = static_cast<const uint8_t*>(PyArray_DATA(m_arr));
    const auto* p = static_cast<const uint8_t*>(PyArray_DATA(p_arr));
    for (npy_intp i = 0; i < n; ++i) {
        if (m[i] && !p[i]) {
            Py_RETURN_TRUE;
        }
    }
    Py_RETURN_FALSE;
}

// visible_hostiles(monster_mask: bool[H,W], peaceful_mask: bool[H,W], dis: int32[H,W], glyphs: int16[H,W])
// -> list of (dis[y,x], y, x, glyph) for reachable hostiles (zero NumPy mask alloc, zero nonzero)
static PyObject* py_visible_hostiles(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "visible_hostiles expects 4 positional args");
        return nullptr;
    }
    auto* m_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* p_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    auto* d_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    auto* g_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    if (!is_c_contig_2d(m_arr, NPY_BOOL) || !is_c_contig_2d(p_arr, NPY_BOOL) ||
        !is_c_contig_2d(d_arr, NPY_INT32) || !is_c_contig_2d(g_arr, NPY_INT16)) {
        PyErr_SetString(PyExc_TypeError, "visible_hostiles invalid array types");
        return nullptr;
    }
    const int H = static_cast<int>(PyArray_DIM(m_arr, 0));
    const int W = static_cast<int>(PyArray_DIM(m_arr, 1));
    const auto* m = static_cast<const uint8_t*>(PyArray_DATA(m_arr));
    const auto* p = static_cast<const uint8_t*>(PyArray_DATA(p_arr));
    const auto* dis = static_cast<const int32_t*>(PyArray_DATA(d_arr));
    const auto* glyphs = static_cast<const int16_t*>(PyArray_DATA(g_arr));

    PyObject* out = PyList_New(0);
    if (!out) return nullptr;
    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int idx = row + x;
            if (!m[idx] || p[idx]) continue;
            bool adj_reach = false;
            const int y0 = (y > 0) ? (y - 1) : 0;
            const int y1 = (y + 1 < H) ? (y + 1) : (H - 1);
            const int x0 = (x > 0) ? (x - 1) : 0;
            const int x1 = (x + 1 < W) ? (x + 1) : (W - 1);
            for (int ny = y0; ny <= y1 && !adj_reach; ++ny) {
                const int nrow = ny * W;
                for (int nx = x0; nx <= x1; ++nx) {
                    if (dis[nrow + nx] != -1) {
                        adj_reach = true;
                        break;
                    }
                }
            }
            if (!adj_reach) continue;
            PyObject* tup = PyTuple_New(4);
            if (!tup) {
                Py_DECREF(out);
                return nullptr;
            }
            PyTuple_SET_ITEM(tup, 0, PyLong_FromLong(dis[idx]));
            PyTuple_SET_ITEM(tup, 1, PyLong_FromLong(y));
            PyTuple_SET_ITEM(tup, 2, PyLong_FromLong(x));
            PyTuple_SET_ITEM(tup, 3, PyLong_FromLong(glyphs[idx]));
            if (PyList_Append(out, tup) != 0) {
                Py_DECREF(tup);
                Py_DECREF(out);
                return nullptr;
            }
            Py_DECREF(tup);
        }
    }
    return out;
}

// bfs_build_walkable(glyphs: i16, lvl_walkable: bool, lvl_objects: i16, peaceful: bool,
//                    forbidden: bool, forb_until: i32/i64, petr_until: i32/i64,
//                    bflags: u8[M], now_time: i64, check_temp: bool, check_petr: bool,
//                    allow_boulders: bool, trap_mask: u8) -> walkable: bool[H,W]
// bflags bits: 1=BOULDER, 2=ALL_TRAPS, 4=UNSAFE_TRAPS, 8=LEVEL_EXIT_TRAPS, 16=ONLY_RANGED_SLOW_MON, 32=DOORS
static PyObject* py_bfs_build_walkable(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 13) {
        PyErr_SetString(PyExc_TypeError, "bfs_build_walkable expects 13 positional args");
        return nullptr;
    }
    auto* g_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* lw_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    auto* lo_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    auto* pm_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    auto* fb_arr = reinterpret_cast<PyArrayObject*>(args[4]);
    auto* fu_arr = reinterpret_cast<PyArrayObject*>(args[5]);
    auto* pu_arr = reinterpret_cast<PyArrayObject*>(args[6]);
    auto* bf_arr = reinterpret_cast<PyArrayObject*>(args[7]);
    const int64_t now_t = PyLong_AsLongLong(args[8]);
    const bool chk_temp = PyObject_IsTrue(args[9]) == 1;
    const bool chk_petr = PyObject_IsTrue(args[10]) == 1;
    const bool allow_b = PyObject_IsTrue(args[11]) == 1;
    const uint8_t trap_mask = static_cast<uint8_t>(PyLong_AsLong(args[12]));

    const int fu_t = PyArray_TYPE(fu_arr);
    const int pu_t = PyArray_TYPE(pu_arr);
    if (!is_c_contig_2d(g_arr, NPY_INT16) || !is_c_contig_2d(lw_arr, NPY_BOOL) ||
        !is_c_contig_2d(lo_arr, NPY_INT16) || !is_c_contig_2d(pm_arr, NPY_BOOL) ||
        !is_c_contig_2d(fb_arr, NPY_BOOL) ||
        !PyArray_IS_C_CONTIGUOUS(fu_arr) || (fu_t != NPY_INT32 && fu_t != NPY_INT64) ||
        !PyArray_IS_C_CONTIGUOUS(pu_arr) || (pu_t != NPY_INT32 && pu_t != NPY_INT64) ||
        !PyArray_Check(bf_arr) || PyArray_NDIM(bf_arr) != 1 ||
        PyArray_TYPE(bf_arr) != NPY_UINT8 || !PyArray_IS_C_CONTIGUOUS(bf_arr)) {
        PyErr_SetString(PyExc_TypeError, "bfs_build_walkable invalid array types");
        return nullptr;
    }

    const npy_intp* dims = PyArray_DIMS(g_arr);
    const npy_intp n = dims[0] * dims[1];
    const npy_intp flen = PyArray_DIM(bf_arr, 0);

    PyObject* out_obj = PyArray_EMPTY(2, dims, NPY_BOOL, 0);
    if (!out_obj) return nullptr;
    auto* out = static_cast<uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_obj)));

    const auto* g = static_cast<const int16_t*>(PyArray_DATA(g_arr));
    const auto* lw = static_cast<const uint8_t*>(PyArray_DATA(lw_arr));
    const auto* lo = static_cast<const int16_t*>(PyArray_DATA(lo_arr));
    const auto* pm = static_cast<const uint8_t*>(PyArray_DATA(pm_arr));
    const auto* fb = static_cast<const uint8_t*>(PyArray_DATA(fb_arr));
    const auto* bf = static_cast<const uint8_t*>(PyArray_DATA(bf_arr));

    const auto* fu32 = (fu_t == NPY_INT32) ? static_cast<const int32_t*>(PyArray_DATA(fu_arr)) : nullptr;
    const auto* fu64 = (fu_t == NPY_INT64) ? static_cast<const int64_t*>(PyArray_DATA(fu_arr)) : nullptr;
    const auto* pu32 = (pu_t == NPY_INT32) ? static_cast<const int32_t*>(PyArray_DATA(pu_arr)) : nullptr;
    const auto* pu64 = (pu_t == NPY_INT64) ? static_cast<const int64_t*>(PyArray_DATA(pu_arr)) : nullptr;

    for (npy_intp i = 0; i < n; ++i) {
        if (!lw[i] || pm[i] || fb[i]) {
            out[i] = 0;
            continue;
        }
        if (chk_temp) {
            const int64_t v = fu32 ? static_cast<int64_t>(fu32[i]) : fu64[i];
            if (v > now_t) { out[i] = 0; continue; }
        }
        if (chk_petr) {
            const int64_t v = pu32 ? static_cast<int64_t>(pu32[i]) : pu64[i];
            if (v > now_t) { out[i] = 0; continue; }
        }
        const int gv = static_cast<int>(g[i]);
        const uint8_t fg = (gv >= 0 && gv < flen) ? bf[gv] : 0;
        if ((!allow_b && (fg & 1)) || (fg & 16)) {
            out[i] = 0;
            continue;
        }
        if (trap_mask) {
            const int ov = static_cast<int>(lo[i]);
            const uint8_t fo = (ov >= 0 && ov < flen) ? bf[ov] : 0;
            if (fo & trap_mask) {
                out[i] = 0;
                continue;
            }
        }
        out[i] = 1;
    }
    return out_obj;
}

// bfs_build_diag(walkable: bool, lvl_objects: i16, intact_doors: bool, bflags: u8[M]) -> walkable_diag: bool[H,W]
static PyObject* py_bfs_build_diag(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "bfs_build_diag expects 4 positional args");
        return nullptr;
    }
    auto* w_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* lo_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    auto* id_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    auto* bf_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    if (!is_c_contig_2d(w_arr, NPY_BOOL) || !is_c_contig_2d(lo_arr, NPY_INT16) ||
        !is_c_contig_2d(id_arr, NPY_BOOL) ||
        !PyArray_Check(bf_arr) || PyArray_NDIM(bf_arr) != 1 ||
        PyArray_TYPE(bf_arr) != NPY_UINT8 || !PyArray_IS_C_CONTIGUOUS(bf_arr)) {
        PyErr_SetString(PyExc_TypeError, "bfs_build_diag invalid array types");
        return nullptr;
    }
    const npy_intp* dims = PyArray_DIMS(w_arr);
    const npy_intp n = dims[0] * dims[1];
    const npy_intp flen = PyArray_DIM(bf_arr, 0);
    PyObject* out_obj = PyArray_EMPTY(2, dims, NPY_BOOL, 0);
    if (!out_obj) return nullptr;
    auto* out = static_cast<uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_obj)));
    const auto* w = static_cast<const uint8_t*>(PyArray_DATA(w_arr));
    const auto* lo = static_cast<const int16_t*>(PyArray_DATA(lo_arr));
    const auto* id = static_cast<const uint8_t*>(PyArray_DATA(id_arr));
    const auto* bf = static_cast<const uint8_t*>(PyArray_DATA(bf_arr));

    for (npy_intp i = 0; i < n; ++i) {
        if (!w[i] || id[i]) {
            out[i] = 0;
            continue;
        }
        const int ov = static_cast<int>(lo[i]);
        if (ov == -1) {
            out[i] = 0;
            continue;
        }
        out[i] = (ov >= 0 && ov < flen && (bf[ov] & 32)) ? 0 : 1;
    }
    return out_obj;
}

// find_glyphs(arr: i16[H,W], mi: int, ma: int, lut: bool[L]) -> list[(y, x)] (zero mask alloc, zero nonzero)
static PyObject* py_find_glyphs(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "find_glyphs expects 4 positional args");
        return nullptr;
    }
    auto* arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* lut_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    if (!is_c_contig_2d(arr, NPY_INT16) || !PyArray_Check(lut_arr) ||
        PyArray_NDIM(lut_arr) != 1 || !PyArray_IS_C_CONTIGUOUS(lut_arr) ||
        (PyArray_TYPE(lut_arr) != NPY_BOOL && PyArray_TYPE(lut_arr) != NPY_UINT8)) {
        PyErr_SetString(PyExc_TypeError, "find_glyphs invalid array types");
        return nullptr;
    }
    const int mi = static_cast<int>(PyLong_AsLong(args[1]));
    const int ma = static_cast<int>(PyLong_AsLong(args[2]));
    const int H = static_cast<int>(PyArray_DIM(arr, 0));
    const int W = static_cast<int>(PyArray_DIM(arr, 1));
    const auto* src = static_cast<const int16_t*>(PyArray_DATA(arr));
    const auto* lut = static_cast<const uint8_t*>(PyArray_DATA(lut_arr));

    PyObject* out = PyList_New(0);
    if (!out) return nullptr;
    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int v = static_cast<int>(src[row + x]);
            if (v >= mi && v <= ma && lut[v - mi]) {
                PyObject* tup = PyTuple_New(2);
                if (!tup) { Py_DECREF(out); return nullptr; }
                PyTuple_SET_ITEM(tup, 0, PyLong_FromLong(y));
                PyTuple_SET_ITEM(tup, 1, PyLong_FromLong(x));
                if (PyList_Append(out, tup) != 0) { Py_DECREF(tup); Py_DECREF(out); return nullptr; }
                Py_DECREF(tup);
            }
        }
    }
    return out;
}

// find_masked_glyphs(arr: i16[H,W], mask2d: bool[H,W], mi, ma, lut: bool[L], invert_mask: bool) -> list[(y, x)]
static PyObject* py_find_masked_glyphs(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "find_masked_glyphs expects 6 positional args");
        return nullptr;
    }
    auto* arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* m2d = reinterpret_cast<PyArrayObject*>(args[1]);
    auto* lut_arr = reinterpret_cast<PyArrayObject*>(args[4]);
    const bool invert = PyObject_IsTrue(args[5]) == 1;
    if (!is_c_contig_2d(arr, NPY_INT16) || !is_c_contig_2d(m2d, NPY_BOOL) ||
        !PyArray_Check(lut_arr) || PyArray_NDIM(lut_arr) != 1 || !PyArray_IS_C_CONTIGUOUS(lut_arr) ||
        (PyArray_TYPE(lut_arr) != NPY_BOOL && PyArray_TYPE(lut_arr) != NPY_UINT8)) {
        PyErr_SetString(PyExc_TypeError, "find_masked_glyphs invalid array types");
        return nullptr;
    }
    const int mi = static_cast<int>(PyLong_AsLong(args[2]));
    const int ma = static_cast<int>(PyLong_AsLong(args[3]));
    const int H = static_cast<int>(PyArray_DIM(arr, 0));
    const int W = static_cast<int>(PyArray_DIM(arr, 1));
    const auto* src = static_cast<const int16_t*>(PyArray_DATA(arr));
    const auto* m = static_cast<const uint8_t*>(PyArray_DATA(m2d));
    const auto* lut = static_cast<const uint8_t*>(PyArray_DATA(lut_arr));

    PyObject* out = PyList_New(0);
    if (!out) return nullptr;
    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int idx = row + x;
            if (invert ? m[idx] : !m[idx]) continue;
            const int v = static_cast<int>(src[idx]);
            if (v >= mi && v <= ma && lut[v - mi]) {
                PyObject* tup = PyTuple_New(2);
                if (!tup) { Py_DECREF(out); return nullptr; }
                PyTuple_SET_ITEM(tup, 0, PyLong_FromLong(y));
                PyTuple_SET_ITEM(tup, 1, PyLong_FromLong(x));
                if (PyList_Append(out, tup) != 0) { Py_DECREF(tup); Py_DECREF(out); return nullptr; }
                Py_DECREF(tup);
            }
        }
    }
    return out;
}

// find_flagged_hostiles(glyphs: i16[H,W], peaceful: bool[H,W], bflags: u8[M], bit: u8) -> list[(y, x, glyph)]
static PyObject* py_find_flagged_hostiles(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "find_flagged_hostiles expects 4 positional args");
        return nullptr;
    }
    auto* g_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* pm_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    auto* bf_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    const uint8_t bit = static_cast<uint8_t>(PyLong_AsLong(args[3]));
    if (!is_c_contig_2d(g_arr, NPY_INT16) || !is_c_contig_2d(pm_arr, NPY_BOOL) ||
        !PyArray_Check(bf_arr) || PyArray_NDIM(bf_arr) != 1 ||
        PyArray_TYPE(bf_arr) != NPY_UINT8 || !PyArray_IS_C_CONTIGUOUS(bf_arr)) {
        PyErr_SetString(PyExc_TypeError, "find_flagged_hostiles invalid array types");
        return nullptr;
    }
    const int H = static_cast<int>(PyArray_DIM(g_arr, 0));
    const int W = static_cast<int>(PyArray_DIM(g_arr, 1));
    const npy_intp flen = PyArray_DIM(bf_arr, 0);
    const auto* g = static_cast<const int16_t*>(PyArray_DATA(g_arr));
    const auto* pm = static_cast<const uint8_t*>(PyArray_DATA(pm_arr));
    const auto* bf = static_cast<const uint8_t*>(PyArray_DATA(bf_arr));

    PyObject* out = PyList_New(0);
    if (!out) return nullptr;
    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int idx = row + x;
            if (pm[idx]) continue;
            const int gv = static_cast<int>(g[idx]);
            if (gv >= 0 && gv < flen && (bf[gv] & bit)) {
                PyObject* tup = PyTuple_New(3);
                if (!tup) { Py_DECREF(out); return nullptr; }
                PyTuple_SET_ITEM(tup, 0, PyLong_FromLong(y));
                PyTuple_SET_ITEM(tup, 1, PyLong_FromLong(x));
                PyTuple_SET_ITEM(tup, 2, PyLong_FromLong(gv));
                if (PyList_Append(out, tup) != 0) { Py_DECREF(tup); Py_DECREF(out); return nullptr; }
                Py_DECREF(tup);
            }
        }
    }
    return out;
}

// item_check_coords(item_count: i32/i64[H,W], glyphs: i16[H,W], mi, ma, ignore_lut: bool[L],
//                   disagreement: i32/i64[H,W]) -> list[(y, x)]
// Clears disagreement[y, x] = 0 where item_count == 0 or glyph in ignore_lut, returns active (y, x).
static PyObject* py_item_check_coords(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 6) {
        PyErr_SetString(PyExc_TypeError, "item_check_coords expects 6 positional args");
        return nullptr;
    }
    auto* ic_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* g_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    auto* lut_arr = reinterpret_cast<PyArrayObject*>(args[4]);
    auto* dc_arr = reinterpret_cast<PyArrayObject*>(args[5]);
    const int ic_t = PyArray_TYPE(ic_arr);
    const int dc_t = PyArray_TYPE(dc_arr);
    if (!is_c_contig_2d(g_arr, NPY_INT16) ||
        !PyArray_IS_C_CONTIGUOUS(ic_arr) || (ic_t != NPY_INT32 && ic_t != NPY_INT64 && ic_t != NPY_INT16) ||
        !PyArray_IS_C_CONTIGUOUS(dc_arr) || (dc_t != NPY_INT32 && dc_t != NPY_INT64 && dc_t != NPY_INT16) ||
        !PyArray_Check(lut_arr) || PyArray_NDIM(lut_arr) != 1 || !PyArray_IS_C_CONTIGUOUS(lut_arr) ||
        (PyArray_TYPE(lut_arr) != NPY_BOOL && PyArray_TYPE(lut_arr) != NPY_UINT8)) {
        PyErr_SetString(PyExc_TypeError, "item_check_coords invalid array types");
        return nullptr;
    }
    const int mi = static_cast<int>(PyLong_AsLong(args[2]));
    const int ma = static_cast<int>(PyLong_AsLong(args[3]));
    const int H = static_cast<int>(PyArray_DIM(g_arr, 0));
    const int W = static_cast<int>(PyArray_DIM(g_arr, 1));
    const auto* g = static_cast<const int16_t*>(PyArray_DATA(g_arr));
    const auto* lut = static_cast<const uint8_t*>(PyArray_DATA(lut_arr));

    const auto* ic32 = (ic_t == NPY_INT32) ? static_cast<const int32_t*>(PyArray_DATA(ic_arr)) : nullptr;
    const auto* ic64 = (ic_t == NPY_INT64) ? static_cast<const int64_t*>(PyArray_DATA(ic_arr)) : nullptr;
    const auto* ic16 = (ic_t == NPY_INT16) ? static_cast<const int16_t*>(PyArray_DATA(ic_arr)) : nullptr;
    auto* dc32 = (dc_t == NPY_INT32) ? static_cast<int32_t*>(PyArray_DATA(dc_arr)) : nullptr;
    auto* dc64 = (dc_t == NPY_INT64) ? static_cast<int64_t*>(PyArray_DATA(dc_arr)) : nullptr;
    auto* dc16 = (dc_t == NPY_INT16) ? static_cast<int16_t*>(PyArray_DATA(dc_arr)) : nullptr;

    PyObject* out = PyList_New(0);
    if (!out) return nullptr;
    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int idx = row + x;
            const int64_t cnt = ic32 ? ic32[idx] : (ic64 ? ic64[idx] : ic16[idx]);
            bool active = false;
            if (cnt != 0) {
                const int gv = static_cast<int>(g[idx]);
                const bool ignored = (gv >= mi && gv <= ma && lut[gv - mi]);
                active = !ignored;
            }
            if (!active) {
                if (dc32) dc32[idx] = 0;
                else if (dc64) dc64[idx] = 0;
                else dc16[idx] = 0;
            } else {
                PyObject* tup = PyTuple_New(2);
                if (!tup) { Py_DECREF(out); return nullptr; }
                PyTuple_SET_ITEM(tup, 0, PyLong_FromLong(y));
                PyTuple_SET_ITEM(tup, 1, PyLong_FromLong(x));
                if (PyList_Append(out, tup) != 0) { Py_DECREF(tup); Py_DECREF(out); return nullptr; }
                Py_DECREF(tup);
            }
        }
    }
    return out;
}

// fast_tty_message_and_marker(msg: u8[M], tty: u8[R,C]) -> (message_str, [], True) if no marker, else None
// Conservative fast path: falls back to None on any non-ASCII byte, '\n' in tty, or marker substring.
static inline uint8_t norm_tty_byte(uint8_t b) {
    return (b == 0) ? static_cast<uint8_t>(' ') : b;
}

static PyObject* py_fast_tty_message_and_marker(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "fast_tty_message_and_marker expects 2 positional args");
        return nullptr;
    }
    auto* m_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* t_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    if (!PyArray_Check(m_arr) || PyArray_NDIM(m_arr) != 1 || PyArray_TYPE(m_arr) != NPY_UINT8 ||
        !PyArray_IS_C_CONTIGUOUS(m_arr) ||
        !PyArray_Check(t_arr) || PyArray_NDIM(t_arr) != 2 || PyArray_TYPE(t_arr) != NPY_UINT8 ||
        !PyArray_IS_C_CONTIGUOUS(t_arr)) {
        Py_RETURN_NONE;
    }

    const npy_intp R = PyArray_DIM(t_arr, 0);
    const npy_intp C = PyArray_DIM(t_arr, 1);
    const auto* tty = static_cast<const uint8_t*>(PyArray_DATA(t_arr));

    // Scan tty_chars for any non-ASCII, '\n', '--More--', '(end)', or ' of ' (including row boundaries)
    for (npy_intp r = 0; r < R; ++r) {
        const uint8_t* row = tty + r * C;
        for (npy_intp c = 0; c < C; ++c) {
            const uint8_t raw = row[c];
            if (raw >= 0x80 || raw == '\n') {
                Py_RETURN_NONE;
            }
            if (raw == '-') {
                if (c + 7 < C && row[c + 1] == '-' && row[c + 2] == 'M' && row[c + 3] == 'o' &&
                    row[c + 4] == 'r' && row[c + 5] == 'e' && row[c + 6] == '-' && row[c + 7] == '-') {
                    Py_RETURN_NONE;
                }
            } else if (raw == '(') {
                if (c + 4 < C && row[c + 1] == 'e' && row[c + 2] == 'n' && row[c + 3] == 'd' && row[c + 4] == ')') {
                    Py_RETURN_NONE;
                }
            } else if (raw == 'o') {
                if (c + 1 < C && row[c + 1] == 'f') {
                    const bool left_sp = (c == 0) ? (r > 0) : (norm_tty_byte(row[c - 1]) == ' ');
                    const bool right_sp = (c + 2 == C) ? (r + 1 < R) : (norm_tty_byte(row[c + 2]) == ' ');
                    if (left_sp && right_sp) {
                        Py_RETURN_NONE;
                    }
                }
            }
        }
    }

    // Decode & strip obs['message'] (replacing '\0' and '\n' with ' ')
    const npy_intp mlen = PyArray_DIM(m_arr, 0);
    const auto* msrc = static_cast<const uint8_t*>(PyArray_DATA(m_arr));
    char buf[1024];
    if (mlen > static_cast<npy_intp>(sizeof(buf))) {
        Py_RETURN_NONE;
    }
    for (npy_intp i = 0; i < mlen; ++i) {
        const uint8_t b = msrc[i];
        if (b >= 0x80) {
            Py_RETURN_NONE;
        }
        buf[i] = (b == 0 || b == '\n') ? ' ' : static_cast<char>(b);
    }
    auto is_py_ascii_space = [](char ch) -> bool {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\v' || ch == '\f';
    };
    npy_intp s = 0;
    npy_intp e = mlen;
    while (s < e && is_py_ascii_space(buf[s])) ++s;
    while (e > s && is_py_ascii_space(buf[e - 1])) --e;
    npy_intp out_len = e - s;
    if (out_len >= 8 && std::memcmp(buf + e - 8, "--More--", 8) == 0) {
        out_len -= 8;
    }

    PyObject* msg_obj = PyUnicode_FromStringAndSize(buf + s, out_len);
    if (!msg_obj) return nullptr;
    PyObject* popup = PyList_New(0);
    if (!popup) {
        Py_DECREF(msg_obj);
        return nullptr;
    }
    PyObject* tup = PyTuple_New(3);
    if (!tup) {
        Py_DECREF(msg_obj);
        Py_DECREF(popup);
        return nullptr;
    }
    PyTuple_SET_ITEM(tup, 0, msg_obj);
    PyTuple_SET_ITEM(tup, 1, popup);
    Py_INCREF(Py_True);
    PyTuple_SET_ITEM(tup, 2, Py_True);
    return tup;
}

// count_reachable(dis: int32[H,W]) -> int (number of cells with dis >= 0)
static PyObject* py_count_reachable(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) {
        PyErr_SetString(PyExc_TypeError, "count_reachable expects 1 positional arg");
        return nullptr;
    }
    auto* d_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    if (!is_c_contig_2d(d_arr, NPY_INT32)) {
        PyErr_SetString(PyExc_TypeError, "count_reachable expects C-contiguous int32[H,W]");
        return nullptr;
    }
    const npy_intp n = PyArray_DIM(d_arr, 0) * PyArray_DIM(d_arr, 1);
    const auto* dis = static_cast<const int32_t*>(PyArray_DATA(d_arr));
    long cnt = 0;
    for (npy_intp i = 0; i < n; ++i) {
        cnt += (dis[i] != -1);
    }
    return PyLong_FromLong(cnt);
}

// exit_obstruction(dis: int32[H,W], exits: seq[(y,x)], walkable: bool[H,W], boulders: bool[H,W])
// -> None or dict(stance=(y,x), boulder=(y,x), exit=(y,x), obstruction_count=int)
// Exact bit-identical tie-breaking to boulder_recovery.exit_obstruction (heapq on (blocks, steps, y, x)).
static PyObject* py_exit_obstruction(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError, "exit_obstruction expects 4 positional args");
        return nullptr;
    }
    auto* d_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    PyObject* exits_seq = args[1];
    auto* w_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    auto* b_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    if (!is_c_contig_2d(d_arr, NPY_INT32) || !is_c_contig_2d(w_arr, NPY_BOOL) || !is_c_contig_2d(b_arr, NPY_BOOL)) {
        PyErr_SetString(PyExc_TypeError, "exit_obstruction invalid array types");
        return nullptr;
    }
    const int H = static_cast<int>(PyArray_DIM(w_arr, 0));
    const int W = static_cast<int>(PyArray_DIM(w_arr, 1));
    const int total = H * W;
    if (total > 4096) {
        PyErr_SetString(PyExc_ValueError, "exit_obstruction grid exceeds 4096");
        return nullptr;
    }

    const auto* dis = static_cast<const int32_t*>(PyArray_DATA(d_arr));
    const auto* walk = static_cast<const uint8_t*>(PyArray_DATA(w_arr));
    const auto* bld = static_cast<const uint8_t*>(PyArray_DATA(b_arr));

    bool any_b = false;
    for (int i = 0; i < total; ++i) {
        if (bld[i]) { any_b = true; break; }
    }
    if (!any_b) Py_RETURN_NONE;

    uint8_t is_seed[4096];
    uint8_t is_goal[4096];
    std::memset(is_goal, 0, static_cast<size_t>(total));

    // Mark seeds (dis != -1)
    for (int i = 0; i < total; ++i) {
        is_seed[i] = (dis[i] != -1) ? 1 : 0;
    }

    PyObject* it = PyObject_GetIter(exits_seq);
    if (!it) return nullptr;
    int n_goals = 0;
    PyObject* item;
    while ((item = PyIter_Next(it)) != nullptr) {
        PyObject* fast = PySequence_Fast(item, "exit must be (y, x)");
        Py_DECREF(item);
        if (!fast || PySequence_Fast_GET_SIZE(fast) != 2) {
            Py_XDECREF(fast);
            Py_DECREF(it);
            PyErr_SetString(PyExc_TypeError, "exit must be (y, x)");
            return nullptr;
        }
        const int ey = static_cast<int>(PyLong_AsLong(PySequence_Fast_GET_ITEM(fast, 0)));
        const int ex = static_cast<int>(PyLong_AsLong(PySequence_Fast_GET_ITEM(fast, 1)));
        Py_DECREF(fast);
        if (ey >= 0 && ey < H && ex >= 0 && ex < W) {
            const int idx = ey * W + ex;
            if (!is_seed[idx]) {
                is_goal[idx] = 1;
                ++n_goals;
            }
        }
    }
    Py_DECREF(it);
    if (PyErr_Occurred()) return nullptr;
    if (n_goals == 0) Py_RETURN_NONE;

    // Dijkstra with exact (blocks, steps, y, x) lexicographic key packed in uint64_t
    // Key layout: [blocks:20][steps:20][y:12][x:12]
    const uint64_t INF_COST = (static_cast<uint64_t>(total) << 20) | static_cast<uint64_t>(total);
    uint64_t best_cost[4096];  // (blocks << 20) | steps
    int16_t parent[4096];
    for (int i = 0; i < total; ++i) {
        best_cost[i] = INF_COST;
        parent[i] = -1;
    }

    uint64_t heap[16384];
    int hsz = 0;
    auto heap_push = [&](uint64_t v) {
        int i = hsz++;
        while (i > 0) {
            int p = (i - 1) >> 1;
            if (heap[p] <= v) break;
            heap[i] = heap[p];
            i = p;
        }
        heap[i] = v;
    };
    auto heap_pop = [&]() -> uint64_t {
        uint64_t top = heap[0];
        uint64_t last = heap[--hsz];
        int i = 0;
        while (true) {
            int l = (i << 1) + 1;
            if (l >= hsz) break;
            int r = l + 1;
            int best = (r < hsz && heap[r] < heap[l]) ? r : l;
            if (last <= heap[best]) break;
            heap[i] = heap[best];
            i = best;
        }
        if (hsz > 0) heap[i] = last;
        return top;
    };

    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int idx = row + x;
            if (is_seed[idx]) {
                best_cost[idx] = 0;
                const uint64_t key = (static_cast<uint64_t>(y) << 12) | static_cast<uint64_t>(x);
                heap_push(key);
            }
        }
    }

    static const int DY[4] = {-1, 0, 0, 1};
    static const int DX[4] = {0, -1, 1, 0};

    while (hsz > 0) {
        const uint64_t cur = heap_pop();
        const int x = static_cast<int>(cur & 0xFFF);
        const int y = static_cast<int>((cur >> 12) & 0xFFF);
        const uint64_t cost = cur >> 24;
        const int idx = y * W + x;
        if (best_cost[idx] != cost) continue;

        if (is_goal[idx]) {
            // Reconstruct path back to seed
            int path[4096];
            int plen = 0;
            int p = idx;
            path[plen++] = p;
            while (!is_seed[p]) {
                p = parent[p];
                if (p < 0 || plen >= 4096) Py_RETURN_NONE;
                path[plen++] = p;
            }
            // path[plen-1] is stance (seed), path[plen-2] is first step out of seed
            if (plen > 1 && bld[path[plen - 2]]) {
                const int st = path[plen - 1];
                const int bl_p = path[plen - 2];
                const int blocks = static_cast<int>(cost >> 20);
                PyObject* res = PyDict_New();
                if (!res) return nullptr;
                PyObject* t_st = Py_BuildValue("(ii)", st / W, st % W);
                PyObject* t_bl = Py_BuildValue("(ii)", bl_p / W, bl_p % W);
                PyObject* t_ex = Py_BuildValue("(ii)", y, x);
                PyObject* v_oc = PyLong_FromLong(blocks);
                PyDict_SetItemString(res, "stance", t_st);
                PyDict_SetItemString(res, "boulder", t_bl);
                PyDict_SetItemString(res, "exit", t_ex);
                PyDict_SetItemString(res, "obstruction_count", v_oc);
                Py_DECREF(t_st); Py_DECREF(t_bl); Py_DECREF(t_ex); Py_DECREF(v_oc);
                return res;
            }
            Py_RETURN_NONE;
        }

        const uint64_t blocks = cost >> 20;
        const uint64_t steps = cost & 0xFFFFF;
        for (int d = 0; d < 4; ++d) {
            const int ny = y + DY[d];
            const int nx = x + DX[d];
            if (ny < 0 || ny >= H || nx < 0 || nx >= W) continue;
            const int nidx = ny * W + nx;
            if (!walk[nidx]) continue;
            const uint64_t ncost = ((blocks + (bld[nidx] ? 1ULL : 0ULL)) << 20) | (steps + 1ULL);
            if (ncost < best_cost[nidx]) {
                best_cost[nidx] = ncost;
                parent[nidx] = static_cast<int16_t>(idx);
                if (hsz < 16384) {
                    const uint64_t nkey = (ncost << 24) | (static_cast<uint64_t>(ny) << 12) | static_cast<uint64_t>(nx);
                    heap_push(nkey);
                }
            }
        }
    }
    Py_RETURN_NONE;
}

// fast_to_search(search_count: i32/i64/i16[H,W], objects: i16[H,W], walkable: bool[H,W], dis: i32[H,W],
//                sflags: u8[M], prio_limit: float, return_prio: bool)
// -> (search_diff: float, max_count: int, prio_f32_or_mask_bool[H,W])
// sflags bits: 1=DOORS, 2=STONE, 4=WALL
static PyObject* py_fast_to_search(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 7) {
        PyErr_SetString(PyExc_TypeError, "fast_to_search expects 7 positional args");
        return nullptr;
    }
    auto* sc_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* ob_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    auto* wk_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    auto* ds_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    auto* sf_arr = reinterpret_cast<PyArrayObject*>(args[4]);
    const float prio_limit = static_cast<float>(PyFloat_AsDouble(args[5]));
    const bool return_prio = PyObject_IsTrue(args[6]) == 1;

    const int sc_type = PyArray_TYPE(sc_arr);
    if (!PyArray_Check(sc_arr) || PyArray_NDIM(sc_arr) != 2 || !PyArray_IS_C_CONTIGUOUS(sc_arr) ||
        (sc_type != NPY_INT32 && sc_type != NPY_INT64 && sc_type != NPY_INT16) ||
        !is_c_contig_2d(ob_arr, NPY_INT16) || !is_c_contig_2d(wk_arr, NPY_BOOL) ||
        !is_c_contig_2d(ds_arr, NPY_INT32) ||
        !PyArray_Check(sf_arr) || PyArray_NDIM(sf_arr) != 1 ||
        PyArray_TYPE(sf_arr) != NPY_UINT8 || !PyArray_IS_C_CONTIGUOUS(sf_arr)) {
        PyErr_SetString(PyExc_TypeError, "fast_to_search invalid array types");
        return nullptr;
    }

    const int H = static_cast<int>(PyArray_DIM(sc_arr, 0));
    const int W = static_cast<int>(PyArray_DIM(sc_arr, 1));
    const int total = H * W;
    if (total > 4096) {
        PyErr_SetString(PyExc_ValueError, "fast_to_search grid exceeds 4096");
        return nullptr;
    }
    const npy_intp flen = PyArray_DIM(sf_arr, 0);

    const auto* sc32 = (sc_type == NPY_INT32) ? static_cast<const int32_t*>(PyArray_DATA(sc_arr)) : nullptr;
    const auto* sc64 = (sc_type == NPY_INT64) ? static_cast<const int64_t*>(PyArray_DATA(sc_arr)) : nullptr;
    const auto* sc16 = (sc_type == NPY_INT16) ? static_cast<const int16_t*>(PyArray_DATA(sc_arr)) : nullptr;
    const auto* objs = static_cast<const int16_t*>(PyArray_DATA(ob_arr));
    const auto* walk = static_cast<const uint8_t*>(PyArray_DATA(wk_arr));
    const auto* dis = static_cast<const int32_t*>(PyArray_DATA(ds_arr));
    const auto* sf = static_cast<const uint8_t*>(PyArray_DATA(sf_arr));

    // Pass 1: collect positive search counts & pre-classify cell flags into stack L1 buffer
    int64_t pos_vals[4096];
    int n_pos = 0;
    uint8_t cfl[4096];
    for (int i = 0; i < total; ++i) {
        const int64_t v = sc32 ? static_cast<int64_t>(sc32[i]) : (sc64 ? sc64[i] : static_cast<int64_t>(sc16[i]));
        if (v > 0) pos_vals[n_pos++] = v;
        const int ov = static_cast<int>(objs[i]);
        cfl[i] = (ov >= 0 && ov < flen) ? sf[ov] : 0;
    }

    double search_diff = 0.0;
    int64_t max_count = 0;
    if (n_pos > 0) {
        std::sort(pos_vals, pos_vals + n_pos);
        max_count = pos_vals[n_pos - 1];
        const double q_idx = 0.3 * static_cast<double>(n_pos - 1);
        const int lo = static_cast<int>(std::floor(q_idx));
        const int hi = (lo + 1 < n_pos) ? (lo + 1) : lo;
        const double frac = q_idx - static_cast<double>(lo);
        const double q = static_cast<double>(pos_vals[lo]) + frac * static_cast<double>(pos_vals[hi] - pos_vals[lo]);
        search_diff = static_cast<double>(max_count) - q;
    }

    npy_intp dims[2] = {H, W};
    PyObject* out_obj = PyArray_EMPTY(2, dims, return_prio ? NPY_FLOAT32 : NPY_BOOL, 0);
    if (!out_obj) return nullptr;
    float* out_f = return_prio ? static_cast<float*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_obj))) : nullptr;
    uint8_t* out_b = return_prio ? nullptr : static_cast<uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(out_obj)));
    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int idx = row + x;
            if (!walk[idx] || dis[idx] == -1) {
                if (out_f) out_f[idx] = neg_inf;
                else out_b[idx] = 0;
                continue;
            }
            int stones = 0, walls = 0;
            const int y0 = (y > 0) ? (y - 1) : 0;
            const int y1 = (y + 1 < H) ? (y + 1) : (H - 1);
            const int x0 = (x > 0) ? (x - 1) : 0;
            const int x1 = (x + 1 < W) ? (x + 1) : (W - 1);
            for (int ny = y0; ny <= y1; ++ny) {
                const int nrow = ny * W;
                for (int nx = x0; nx <= x1; ++nx) {
                    if (ny == y && nx == x) continue;
                    const uint8_t f = cfl[nrow + nx];
                    stones += (f >> 1) & 1;
                    walls += (f >> 2) & 1;
                }
            }
            if (stones == 0 && walls == 0) {
                if (out_f) out_f[idx] = neg_inf;
                else out_b[idx] = 0;
                continue;
            }
            const float sc = sc32 ? static_cast<float>(sc32[idx])
                                  : (sc64 ? static_cast<float>(sc64[idx]) : static_cast<float>(sc16[idx]));
            float p = -1.0f - sc * sc * 2.0f;
            if ((cfl[idx] & 1) && stones > 3) p += 250.0f;
            int w4 = 0;
            if (y > 0 && walk[idx - W]) ++w4;
            if (y + 1 < H && walk[idx + W]) ++w4;
            if (x > 0 && walk[idx - 1]) ++w4;
            if (x + 1 < W && walk[idx + 1]) ++w4;
            if (w4 <= 1) p += 250.0f;
            if (out_f) out_f[idx] = p;
            else out_b[idx] = (p >= prio_limit) ? 1 : 0;
        }
    }

    PyObject* tup = PyTuple_New(3);
    if (!tup) { Py_DECREF(out_obj); return nullptr; }
    PyTuple_SET_ITEM(tup, 0, PyFloat_FromDouble(search_diff));
    PyTuple_SET_ITEM(tup, 1, PyLong_FromLongLong(max_count));
    PyTuple_SET_ITEM(tup, 2, out_obj);
    return tup;
}

// monster_tracker_step(
//   glyphs: int16[H,W], last_glyphs: int16[H,W]|None,
//   old_mm: bool[H,W], old_pm: bool[H,W],
//   by: int, bx: int,
//   mon_mi: int, mon_ma: int, mon_lut: bool[L1],
//   shk_mi: int, shk_ma: int, shk_lut: bool[L2],
//   glyph_invisible: int
// ) -> (new_mm, new_pm_or_None, shopkeepers_list, any_unseen, mm_changed, pm_changed, any_new_pm)
static PyObject* py_monster_tracker_step(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 13) {
        PyErr_SetString(PyExc_TypeError, "monster_tracker_step expects 13 positional args");
        return nullptr;
    }
    auto* g_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    PyObject* lg_obj = args[1];
    auto* omm_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    auto* opm_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    const int by = static_cast<int>(PyLong_AsLong(args[4]));
    const int bx = static_cast<int>(PyLong_AsLong(args[5]));
    const int mon_mi = static_cast<int>(PyLong_AsLong(args[6]));
    const int mon_ma = static_cast<int>(PyLong_AsLong(args[7]));
    auto* mon_lut_arr = reinterpret_cast<PyArrayObject*>(args[8]);
    const int shk_mi = static_cast<int>(PyLong_AsLong(args[9]));
    const int shk_ma = static_cast<int>(PyLong_AsLong(args[10]));
    auto* shk_lut_arr = reinterpret_cast<PyArrayObject*>(args[11]);
    const int glyph_inv = static_cast<int>(PyLong_AsLong(args[12]));

    if (!is_c_contig_2d(g_arr, NPY_INT16) || !is_c_contig_2d(omm_arr, NPY_BOOL) || !is_c_contig_2d(opm_arr, NPY_BOOL)) {
        PyErr_SetString(PyExc_TypeError, "monster_tracker_step expects C-contiguous int16/bool 2D grids");
        return nullptr;
    }
    const int H = static_cast<int>(PyArray_DIM(g_arr, 0));
    const int W = static_cast<int>(PyArray_DIM(g_arr, 1));
    const int total = H * W;
    const auto* g = static_cast<const int16_t*>(PyArray_DATA(g_arr));
    const auto* old_mm = static_cast<const uint8_t*>(PyArray_DATA(omm_arr));
    const auto* old_pm = static_cast<const uint8_t*>(PyArray_DATA(opm_arr));
    const auto* mon_lut = static_cast<const uint8_t*>(PyArray_DATA(mon_lut_arr));
    const auto* shk_lut = static_cast<const uint8_t*>(PyArray_DATA(shk_lut_arr));

    const int16_t* lg = nullptr;
    if (lg_obj != Py_None) {
        auto* lg_arr = reinterpret_cast<PyArrayObject*>(lg_obj);
        if (!is_c_contig_2d(lg_arr, NPY_INT16)) {
            PyErr_SetString(PyExc_TypeError, "last_glyphs must be C-contiguous int16[H,W]");
            return nullptr;
        }
        lg = static_cast<const int16_t*>(PyArray_DATA(lg_arr));
    }

    npy_intp dims[2] = {H, W};
    PyObject* new_mm_obj = PyArray_EMPTY(2, dims, NPY_BOOL, 0);
    if (!new_mm_obj) return nullptr;
    auto* new_mm = static_cast<uint8_t*>(PyArray_DATA(reinterpret_cast<PyArrayObject*>(new_mm_obj)));

    PyObject* shk_list = PyList_New(0);
    if (!shk_list) { Py_DECREF(new_mm_obj); return nullptr; }

    bool any_unseen = false;
    int mon_coords_y[256];
    int mon_coords_x[256];
    int n_mons = 0;

    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int idx = row + x;
            const int gv = static_cast<int>(g[idx]);
            uint8_t is_m = (gv >= mon_mi && gv <= mon_ma) ? mon_lut[gv - mon_mi] : 0;
            if (y == by && x == bx) is_m = 0;
            new_mm[idx] = is_m;
            if (is_m && n_mons < 256) {
                mon_coords_y[n_mons] = y;
                mon_coords_x[n_mons] = x;
                ++n_mons;
            }
            if (gv == glyph_inv) any_unseen = true;
            if (gv >= shk_mi && gv <= shk_ma && shk_lut[gv - shk_mi]) {
                PyObject* pt = PyTuple_New(2);
                if (!pt) { Py_DECREF(new_mm_obj); Py_DECREF(shk_list); return nullptr; }
                PyTuple_SET_ITEM(pt, 0, PyLong_FromLong(y));
                PyTuple_SET_ITEM(pt, 1, PyLong_FromLong(x));
                PyList_Append(shk_list, pt);
                Py_DECREF(pt);
            }
        }
    }

    const bool mm_changed = (std::memcmp(old_mm, new_mm, static_cast<size_t>(total)) != 0);

    PyObject* new_pm_obj = nullptr;
    bool pm_changed = false;
    bool any_new_pm = false;

    if (lg != nullptr) {
        // Exact figure_out_monster_movement(pea_mon, agr_mon, new_mon, max_radius=2)
        uint8_t pm_buf[4096];
        bool ok = (total <= 4096);
        if (ok) {
            std::memset(pm_buf, 0, static_cast<size_t>(total));
            // Iterate over all cells where new_mm == 1 (exact scan if n_mons == 256)
            auto check_cell = [&](int y, int x) -> bool {
                const int gv = static_cast<int>(g[y * W + x]);
                if (gv == -1) return true;
                bool can_pea = false;
                bool can_agr = false;
                const int y0 = (y >= 2) ? (y - 2) : 0;
                const int y1 = (y + 2 < H) ? (y + 2) : (H - 1);
                const int x0 = (x >= 2) ? (x - 2) : 0;
                const int x1 = (x + 2 < W) ? (x + 2) : (W - 1);
                for (int py = y0; py <= y1; ++py) {
                    const int prow = py * W;
                    for (int px = x0; px <= x1; ++px) {
                        const int pidx = prow + px;
                        if (static_cast<int>(lg[pidx]) == gv) {
                            if (old_pm[pidx]) can_pea = true;
                            if (old_mm[pidx] && !old_pm[pidx]) can_agr = true;
                        }
                    }
                }
                if (can_pea == can_agr) return false;
                if (can_pea) {
                    pm_buf[y * W + x] = 1;
                    any_new_pm = true;
                }
                return true;
            };
            if (n_mons < 256) {
                for (int i = 0; i < n_mons; ++i) {
                    if (!check_cell(mon_coords_y[i], mon_coords_x[i])) {
                        ok = false;
                        break;
                    }
                }
            } else {
                for (int y = 0; y < H && ok; ++y) {
                    for (int x = 0; x < W; ++x) {
                        if (new_mm[y * W + x] && !check_cell(y, x)) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
        }
        if (ok) {
            new_pm_obj = PyArray_EMPTY(2, dims, NPY_BOOL, 0);
            if (!new_pm_obj) { Py_DECREF(new_mm_obj); Py_DECREF(shk_list); return nullptr; }
            std::memcpy(PyArray_DATA(reinterpret_cast<PyArrayObject*>(new_pm_obj)), pm_buf, static_cast<size_t>(total));
            pm_changed = (std::memcmp(old_pm, pm_buf, static_cast<size_t>(total)) != 0);
        }
    }

    if (new_pm_obj == nullptr) {
        Py_INCREF(Py_None);
        new_pm_obj = Py_None;
    }

    PyObject* tup = PyTuple_New(7);
    if (!tup) { Py_DECREF(new_mm_obj); Py_DECREF(new_pm_obj); Py_DECREF(shk_list); return nullptr; }
    PyTuple_SET_ITEM(tup, 0, new_mm_obj);
    PyTuple_SET_ITEM(tup, 1, new_pm_obj);
    PyTuple_SET_ITEM(tup, 2, shk_list);
    PyObject* b_un = any_unseen ? Py_True : Py_False; Py_INCREF(b_un); PyTuple_SET_ITEM(tup, 3, b_un);
    PyObject* b_mc = mm_changed ? Py_True : Py_False; Py_INCREF(b_mc); PyTuple_SET_ITEM(tup, 4, b_mc);
    PyObject* b_pc = pm_changed ? Py_True : Py_False; Py_INCREF(b_pc); PyTuple_SET_ITEM(tup, 5, b_pc);
    PyObject* b_ap = any_new_pm ? Py_True : Py_False; Py_INCREF(b_ap); PyTuple_SET_ITEM(tup, 6, b_ap);
    return tup;
}

// ============================================================================
// Native C++ EveryCounter + PreemptChecker + run_on_update dispatch (Target 2)
// Eliminates millions of Python wrapper closures, every() counters, and next() hops.
// ============================================================================
struct EveryCounterObject {
    PyObject_HEAD
    int64_t cnt;
};

static void EveryCounter_dealloc(EveryCounterObject* self) {
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static PyObject* EveryCounter_inc_check(EveryCounterObject* self, PyObject* arg) {
    const int64_t n = static_cast<int64_t>(PyLong_AsLongLong(arg));
    self->cnt += 1;
    if ((self->cnt % n) == 0) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

static PyObject* EveryCounter_reset(EveryCounterObject* self, PyObject* /*unused*/) {
    self->cnt = -1;
    Py_RETURN_NONE;
}

static PyMethodDef EveryCounter_methods[] = {
    {"inc_check", reinterpret_cast<PyCFunction>(EveryCounter_inc_check), METH_O, "Increment counter and return (cnt % n == 0)"},
    {"reset", reinterpret_cast<PyCFunction>(EveryCounter_reset), METH_NOARGS, "Reset counter to -1"},
    {nullptr, nullptr, 0, nullptr}
};

static PyTypeObject EveryCounterType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

static PyObject* py_make_every_counter(PyObject* /*self*/, PyObject* /*unused*/) {
    auto* obj = PyObject_New(EveryCounterObject, &EveryCounterType);
    if (!obj) return nullptr;
    obj->cnt = -1;
    return reinterpret_cast<PyObject*>(obj);
}

struct PreemptCheckerObject {
    PyObject_HEAD
    PyObject* iden;            // owned ref
    PyObject* exc_cls;         // owned ref (AgentChangeStrategy)
    PyObject* outer_pre;       // owned ref: tuple of 0-arg callables (or nullptr)
    EveryCounterObject* every_counter; // owned ref to shared EveryCounter (or nullptr)
    PyObject* every_unless;    // owned ref: 0-arg callable (or nullptr)
    PyObject* every_wrap_fn;   // owned ref: fn(counter, it) -> primed gen that resets counter (or nullptr)
    PyObject* inner_pre;       // owned ref: tuple of 0-arg callables (or nullptr)
    PyObject* leaf_fn;         // owned ref: 0-arg callable returning raw generator (or nullptr)
    PyObject* inner_start;     // owned ref: 0-arg callable returning primed gen or None (or nullptr)
    int64_t every_n;           // 0 if not .every(), else N >= 1
};

static void PreemptChecker_dealloc(PreemptCheckerObject* self) {
    Py_XDECREF(self->iden);
    Py_XDECREF(self->exc_cls);
    Py_XDECREF(self->outer_pre);
    Py_XDECREF(self->every_counter);
    Py_XDECREF(self->every_unless);
    Py_XDECREF(self->every_wrap_fn);
    Py_XDECREF(self->inner_pre);
    Py_XDECREF(self->leaf_fn);
    Py_XDECREF(self->inner_start);
    Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static inline bool eval_precheck_tuple(PyObject* tup, bool* passed) {
    const Py_ssize_t n = PyTuple_GET_SIZE(tup);
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* cond = PyTuple_GET_ITEM(tup, i);
        PyObject* res = PyObject_CallNoArgs(cond);
        if (!res) return false;
        const int truth = PyObject_IsTrue(res);
        Py_DECREF(res);
        if (truth < 0) return false;
        if (truth == 0) {
            *passed = false;
            return true;
        }
    }
    *passed = true;
    return true;
}

// Returns true if no exception was raised (normal return None), false if exception set (e.g. AgentChangeStrategy).
static inline bool run_preempt_checker(PreemptCheckerObject* self) {
    if (self->outer_pre) {
        bool ok = false;
        if (!eval_precheck_tuple(self->outer_pre, &ok)) return false;
        if (!ok) return true;
    }
    if (self->every_n > 0 && self->every_counter) {
        self->every_counter->cnt += 1;
        if ((self->every_counter->cnt % self->every_n) != 0) {
            if (!self->every_unless) return true;
            PyObject* ur = PyObject_CallNoArgs(self->every_unless);
            if (!ur) return false;
            const int ut = PyObject_IsTrue(ur);
            Py_DECREF(ur);
            if (ut < 0) return false;
            if (ut == 0) return true;
        }
    }
    if (self->inner_pre) {
        bool ok = false;
        if (!eval_precheck_tuple(self->inner_pre, &ok)) return false;
        if (!ok) return true;
    }

    PyObject* it = nullptr;
    if (self->leaf_fn) {
        PyObject* gen = PyObject_CallNoArgs(self->leaf_fn);
        if (!gen) return false;
        PyObject* first = PyIter_Next(gen);
        if (!first) {
            Py_DECREF(gen);
            return PyErr_Occurred() == nullptr;
        }
        const int truth = PyObject_IsTrue(first);
        Py_DECREF(first);
        if (truth < 0) {
            Py_DECREF(gen);
            return false;
        }
        if (truth == 0) {
            Py_DECREF(gen);
            return true;
        }
        it = gen;
    } else if (self->inner_start) {
        PyObject* gen = PyObject_CallNoArgs(self->inner_start);
        if (!gen) return false;
        if (gen == Py_None) {
            Py_DECREF(gen);
            return true;
        }
        it = gen;
    } else {
        return true;
    }

    if (self->every_n > 0 && self->every_wrap_fn && self->every_counter) {
        PyObject* wargs[2] = {reinterpret_cast<PyObject*>(self->every_counter), it};
        PyObject* wrapped = PyObject_Vectorcall(self->every_wrap_fn, wargs, 2, nullptr);
        Py_DECREF(it);
        if (!wrapped) return false;
        it = wrapped;
    }

    PyObject* exc_args[2] = {self->iden, it};
    PyObject* exc_val = PyObject_Vectorcall(self->exc_cls, exc_args, 2, nullptr);
    Py_DECREF(it);
    if (!exc_val) return false;
    PyErr_SetObject(self->exc_cls, exc_val);
    Py_DECREF(exc_val);
    return false;
}

static PyObject* PreemptChecker_call(PreemptCheckerObject* self, PyObject* args, PyObject* kwargs) {
    if ((args && PyTuple_GET_SIZE(args) != 0) || (kwargs && PyDict_Size(kwargs) != 0)) {
        PyErr_SetString(PyExc_TypeError, "PreemptChecker takes no arguments");
        return nullptr;
    }
    if (!run_preempt_checker(self)) return nullptr;
    Py_RETURN_NONE;
}

static PyMethodDef PreemptChecker_methods[] = {
    {nullptr, nullptr, 0, nullptr}
};

static PyTypeObject PreemptCheckerType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

// make_preempt_checker(iden, exc_cls, outer_pre, every_n, every_counter, every_unless, every_wrap_fn, inner_pre, leaf_fn, inner_start)
static PyObject* py_make_preempt_checker(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 10) {
        PyErr_SetString(PyExc_TypeError, "make_preempt_checker expects 10 positional args");
        return nullptr;
    }
    auto* obj = PyObject_New(PreemptCheckerObject, &PreemptCheckerType);
    if (!obj) return nullptr;
    obj->iden = args[0]; Py_INCREF(obj->iden);
    obj->exc_cls = args[1]; Py_INCREF(obj->exc_cls);
    obj->outer_pre = (args[2] != Py_None && PyTuple_Check(args[2]) && PyTuple_GET_SIZE(args[2]) > 0) ? args[2] : nullptr;
    Py_XINCREF(obj->outer_pre);
    obj->every_n = static_cast<int64_t>(PyLong_AsLongLong(args[3]));
    if (args[4] != Py_None && Py_TYPE(args[4]) == &EveryCounterType) {
        obj->every_counter = reinterpret_cast<EveryCounterObject*>(args[4]);
        Py_INCREF(obj->every_counter);
    } else {
        obj->every_counter = nullptr;
    }
    obj->every_unless = (args[5] != Py_None) ? args[5] : nullptr;
    Py_XINCREF(obj->every_unless);
    obj->every_wrap_fn = (args[6] != Py_None) ? args[6] : nullptr;
    Py_XINCREF(obj->every_wrap_fn);
    obj->inner_pre = (args[7] != Py_None && PyTuple_Check(args[7]) && PyTuple_GET_SIZE(args[7]) > 0) ? args[7] : nullptr;
    Py_XINCREF(obj->inner_pre);
    obj->leaf_fn = (args[8] != Py_None) ? args[8] : nullptr;
    Py_XINCREF(obj->leaf_fn);
    obj->inner_start = (args[9] != Py_None) ? args[9] : nullptr;
    Py_XINCREF(obj->inner_start);
    return reinterpret_cast<PyObject*>(obj);
}

// run_on_update(funcs_list) -> None (propagates AgentChangeStrategy or any exception)
static PyObject* py_run_on_update(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 1) {
        PyErr_SetString(PyExc_TypeError, "run_on_update expects 1 positional arg");
        return nullptr;
    }
    PyObject* seq = args[0];
    if (!PyList_Check(seq)) {
        PyObject* it = PyObject_GetIter(seq);
        if (!it) return nullptr;
        PyObject* fn;
        while ((fn = PyIter_Next(it)) != nullptr) {
            bool ok = true;
            if (Py_TYPE(fn) == &PreemptCheckerType) {
                ok = run_preempt_checker(reinterpret_cast<PreemptCheckerObject*>(fn));
            } else {
                PyObject* r = PyObject_CallNoArgs(fn);
                if (!r) ok = false;
                else Py_DECREF(r);
            }
            Py_DECREF(fn);
            if (!ok) {
                Py_DECREF(it);
                return nullptr;
            }
        }
        Py_DECREF(it);
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }
    // Iterate by index (matching Python's `for func in funcs:` list iterator semantics)
    Py_ssize_t i = 0;
    while (i < PyList_GET_SIZE(seq)) {
        PyObject* fn = PyList_GET_ITEM(seq, i);
        Py_INCREF(fn);
        ++i;
        bool ok = true;
        if (Py_TYPE(fn) == &PreemptCheckerType) {
            ok = run_preempt_checker(reinterpret_cast<PreemptCheckerObject*>(fn));
        } else {
            PyObject* r = PyObject_CallNoArgs(fn);
            if (!r) ok = false;
            else Py_DECREF(r);
        }
        Py_DECREF(fn);
        if (!ok) return nullptr;
    }
    Py_RETURN_NONE;
}

// update_level_fused(
//   glyphs: int16[H,W], specials: uint8[H,W], pm: bool[H,W],
//   walkable: bool[H,W], seen: bool[H,W], objects: int16[H,W],
//   item_count: int32|int64[H,W], disagree: int32|int64[H,W],
//   ver_glyph: int16[H,W], ver_pile: int8[H,W],
//   uflags: uint16[L], door_obj_fix: bool, mg_pile: int, by: int, bx: int, want_sessile: bool
// ) -> None (if SWALLOW) or (has_petrify, cockatrice_coords, has_pet, item_coords, shopkeepers, altars, sessile_hits)
static PyObject* py_update_level_fused(PyObject* /*self*/, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 16) {
        PyErr_SetString(PyExc_TypeError, "update_level_fused expects 16 positional args");
        return nullptr;
    }
    auto* g_arr = reinterpret_cast<PyArrayObject*>(args[0]);
    auto* sp_arr = reinterpret_cast<PyArrayObject*>(args[1]);
    auto* pm_arr = reinterpret_cast<PyArrayObject*>(args[2]);
    auto* w_arr = reinterpret_cast<PyArrayObject*>(args[3]);
    auto* s_arr = reinterpret_cast<PyArrayObject*>(args[4]);
    auto* o_arr = reinterpret_cast<PyArrayObject*>(args[5]);
    auto* ic_arr = reinterpret_cast<PyArrayObject*>(args[6]);
    auto* dc_arr = reinterpret_cast<PyArrayObject*>(args[7]);
    auto* vg_arr = reinterpret_cast<PyArrayObject*>(args[8]);
    auto* vp_arr = reinterpret_cast<PyArrayObject*>(args[9]);
    auto* fl_arr = reinterpret_cast<PyArrayObject*>(args[10]);
    const bool door_obj_fix = PyObject_IsTrue(args[11]) == 1;
    const uint8_t mg_pile = static_cast<uint8_t>(PyLong_AsLong(args[12]));
    const int by = static_cast<int>(PyLong_AsLong(args[13]));
    const int bx = static_cast<int>(PyLong_AsLong(args[14]));
    const bool want_sessile = PyObject_IsTrue(args[15]) == 1;

    if (!is_c_contig_2d(g_arr, NPY_INT16) || !is_c_contig_2d(sp_arr, NPY_UINT8) ||
        !is_c_contig_2d(pm_arr, NPY_BOOL) || !is_c_contig_2d(w_arr, NPY_BOOL) ||
        !is_c_contig_2d(s_arr, NPY_BOOL) || !is_c_contig_2d(o_arr, NPY_INT16) ||
        !is_c_contig_2d(vg_arr, NPY_INT16) || !is_c_contig_2d(vp_arr, NPY_INT8) ||
        !PyArray_Check(fl_arr) || PyArray_NDIM(fl_arr) != 1 || PyArray_TYPE(fl_arr) != NPY_UINT16 ||
        !PyArray_IS_C_CONTIGUOUS(fl_arr) ||
        !PyArray_Check(ic_arr) || PyArray_NDIM(ic_arr) != 2 || !PyArray_IS_C_CONTIGUOUS(ic_arr) ||
        !PyArray_Check(dc_arr) || PyArray_NDIM(dc_arr) != 2 || !PyArray_IS_C_CONTIGUOUS(dc_arr)) {
        PyErr_SetString(PyExc_TypeError, "update_level_fused invalid array types");
        return nullptr;
    }

    const int H = static_cast<int>(PyArray_DIM(g_arr, 0));
    const int W = static_cast<int>(PyArray_DIM(g_arr, 1));
    const int total = H * W;
    const int fl_len = static_cast<int>(PyArray_DIM(fl_arr, 0));

    const auto* g = static_cast<const int16_t*>(PyArray_DATA(g_arr));
    const auto* sp = static_cast<const uint8_t*>(PyArray_DATA(sp_arr));
    const auto* pm = static_cast<const uint8_t*>(PyArray_DATA(pm_arr));
    auto* walk = static_cast<uint8_t*>(PyArray_DATA(w_arr));
    auto* seen = static_cast<uint8_t*>(PyArray_DATA(s_arr));
    auto* objs = static_cast<int16_t*>(PyArray_DATA(o_arr));
    const auto* vg = static_cast<const int16_t*>(PyArray_DATA(vg_arr));
    const auto* vp = static_cast<const int8_t*>(PyArray_DATA(vp_arr));
    const auto* fl = static_cast<const uint16_t*>(PyArray_DATA(fl_arr));

    const int ic_type = PyArray_TYPE(ic_arr);
    const int dc_type = PyArray_TYPE(dc_arr);
    const auto* ic32 = (ic_type == NPY_INT32) ? static_cast<const int32_t*>(PyArray_DATA(ic_arr)) : nullptr;
    const auto* ic64 = (ic_type == NPY_INT64) ? static_cast<const int64_t*>(PyArray_DATA(ic_arr)) : nullptr;
    const auto* ic16 = (ic_type == NPY_INT16) ? static_cast<const int16_t*>(PyArray_DATA(ic_arr)) : nullptr;
    auto* dc32 = (dc_type == NPY_INT32) ? static_cast<int32_t*>(PyArray_DATA(dc_arr)) : nullptr;
    auto* dc64 = (dc_type == NPY_INT64) ? static_cast<int64_t*>(PyArray_DATA(dc_arr)) : nullptr;
    auto* dc16 = (dc_type == NPY_INT16) ? static_cast<int16_t*>(PyArray_DATA(dc_arr)) : nullptr;
    auto* dc8  = (dc_type == NPY_INT8)  ? static_cast<int8_t*>(PyArray_DATA(dc_arr)) : nullptr;

    // 1. Check SWALLOW (bit 6 = 64) before mutating any level arrays
    for (int i = 0; i < total; ++i) {
        const int gv = static_cast<int>(g[i]);
        if (gv >= 0 && gv < fl_len && (fl[gv] & 64u)) {
            Py_RETURN_NONE;
        }
    }

    bool has_petrify = false;
    bool has_pet = false;
    PyObject* cock_list = PyList_New(0);
    PyObject* item_list = PyList_New(0);
    PyObject* shk_list = PyList_New(0);
    PyObject* altar_list = PyList_New(0);
    PyObject* sess_list = PyList_New(0);
    if (!cock_list || !item_list || !shk_list || !altar_list || !sess_list) {
        Py_XDECREF(cock_list); Py_XDECREF(item_list); Py_XDECREF(shk_list);
        Py_XDECREF(altar_list); Py_XDECREF(sess_list);
        return nullptr;
    }

    auto append_yx = [](PyObject* lst, int y, int x) -> bool {
        PyObject* pt = PyTuple_New(2);
        if (!pt) return false;
        PyTuple_SET_ITEM(pt, 0, PyLong_FromLong(y));
        PyTuple_SET_ITEM(pt, 1, PyLong_FromLong(x));
        const int rc = PyList_Append(lst, pt);
        Py_DECREF(pt);
        return rc == 0;
    };

    for (int y = 0; y < H; ++y) {
        const int row = y * W;
        for (int x = 0; x < W; ++x) {
            const int i = row + x;
            const int gv = static_cast<int>(g[i]);
            const uint16_t f = (gv >= 0 && gv < fl_len) ? fl[gv] : 0u;

            // Presence flags
            if (f & 128u) has_petrify = true;
            if (f & 256u) {
                if (!append_yx(cock_list, y, x)) goto fail;
            }
            if (f & 512u) has_pet = true;

            // Core terrain/object update (exact update_level_core semantics)
            if (f & 1u) {
                walk[i] = 1;
                seen[i] = 1;
                objs[i] = static_cast<int16_t>(gv);
            }
            if (f & 2u) {
                seen[i] = 1;
                if (objs[i] == -1) walk[i] = 1;
            }
            if (door_obj_fix && (f & 4u)) {
                const int ov = static_cast<int>(objs[i]);
                if (ov >= 0 && ov < fl_len && (fl[ov] & 8u)) {
                    objs[i] = -1;
                    walk[i] = 1;
                }
            }
            if (f & 16u) {
                seen[i] = 1;
                objs[i] = static_cast<int16_t>(gv);
                walk[i] = 0;
            }
            if (f & 32u) {
                seen[i] = 1;
                objs[i] = static_cast<int16_t>(gv);
                walk[i] = 0;
            }

            // Shopkeepers (G.SHOPKEEPER & pm)
            if ((f & 4096u) && pm[i]) {
                if (!append_yx(shk_list, y, x)) goto fail;
            }

            // Sessile slow hostiles
            if (want_sessile && (f & 16384u) && !pm[i]) {
                PyObject* pt = PyTuple_New(3);
                if (!pt) goto fail;
                PyTuple_SET_ITEM(pt, 0, PyLong_FromLong(y));
                PyTuple_SET_ITEM(pt, 1, PyLong_FromLong(x));
                PyTuple_SET_ITEM(pt, 2, PyLong_FromLong(gv));
                const int rc = PyList_Append(sess_list, pt);
                Py_DECREF(pt);
                if (rc != 0) goto fail;
            }

            // Altars on updated level.objects
            const int ov_now = static_cast<int>(objs[i]);
            if (ov_now >= 0 && ov_now < fl_len && (fl[ov_now] & 2048u)) {
                if (!append_yx(altar_list, y, x)) goto fail;
            }

            // Item disagreement check + verified-glyph fast skip
            const int64_t cnt = ic32 ? ic32[i] : (ic64 ? ic64[i] : (ic16 ? ic16[i] : 0));
            if (cnt != 0 && !(f & 1024u)) {
                const int64_t dc_val = dc32 ? dc32[i] : (dc64 ? dc64[i] : (dc16 ? dc16[i] : (dc8 ? dc8[i] : 0)));
                const int8_t is_pile = ((sp[i] & mg_pile) > 0) ? 1 : 0;
                if (dc_val != 0 || vg[i] != static_cast<int16_t>(gv) || vp[i] != is_pile) {
                    if (!append_yx(item_list, y, x)) goto fail;
                }
            } else {
                if (dc32) dc32[i] = 0;
                else if (dc64) dc64[i] = 0;
                else if (dc16) dc16[i] = 0;
                else if (dc8) dc8[i] = 0;
            }
        }
    }

    // 8-neighbor G.STONE marking around (by, bx)
    {
        const int y0 = (by > 0) ? (by - 1) : 0;
        const int y1 = (by + 1 < H) ? (by + 1) : (H - 1);
        const int x0 = (bx > 0) ? (bx - 1) : 0;
        const int x1 = (bx + 1 < W) ? (bx + 1) : (W - 1);
        for (int ny = y0; ny <= y1; ++ny) {
            const int nrow = ny * W;
            for (int nx = x0; nx <= x1; ++nx) {
                if (ny == by && nx == bx) continue;
                const int ni = nrow + nx;
                const int gv = static_cast<int>(g[ni]);
                if (gv >= 0 && gv < fl_len && (fl[gv] & 8192u)) {
                    seen[ni] = 1;
                    objs[ni] = static_cast<int16_t>(gv);
                    walk[ni] = 0;
                }
            }
        }
    }

    {
        PyObject* tup = PyTuple_New(7);
        if (!tup) goto fail;
        PyObject* bp = has_petrify ? Py_True : Py_False; Py_INCREF(bp); PyTuple_SET_ITEM(tup, 0, bp);
        PyTuple_SET_ITEM(tup, 1, cock_list);
        PyObject* bpet = has_pet ? Py_True : Py_False; Py_INCREF(bpet); PyTuple_SET_ITEM(tup, 2, bpet);
        PyTuple_SET_ITEM(tup, 3, item_list);
        PyTuple_SET_ITEM(tup, 4, shk_list);
        PyTuple_SET_ITEM(tup, 5, altar_list);
        PyTuple_SET_ITEM(tup, 6, sess_list);
        return tup;
    }

fail:
    Py_DECREF(cock_list);
    Py_DECREF(item_list);
    Py_DECREF(shk_list);
    Py_DECREF(altar_list);
    Py_DECREF(sess_list);
    return nullptr;
}

static PyMethodDef FastGridMethods[] = {
    {"isin", reinterpret_cast<PyCFunction>(py_isin), METH_FASTCALL, "Fast C++ int16 grid isin"},
    {"any_in", reinterpret_cast<PyCFunction>(py_any_in), METH_FASTCALL, "Fast C++ short-circuit any_in"},
    {"bfs", reinterpret_cast<PyCFunction>(py_bfs), METH_FASTCALL, "Fast C++ 21x79 BFS"},
    {"grids_equal_tuple", reinterpret_cast<PyCFunction>(py_grids_equal_tuple), METH_FASTCALL, "Fast C memcmp tuple equality"},
    {"copy_grids_into", reinterpret_cast<PyCFunction>(py_copy_grids_into), METH_FASTCALL, "In-place C memcpy tuple copy"},
    {"to_search_prio", reinterpret_cast<PyCFunction>(py_to_search_prio), METH_FASTCALL, "Fast C++ search priority map"},
    {"update_level_core", reinterpret_cast<PyCFunction>(py_update_level_core), METH_FASTCALL, "Fast C++ fused update_level terrain/object pass"},
    {"dilate_visit", reinterpret_cast<PyCFunction>(py_dilate_visit), METH_FASTCALL, "Fast C++ 8-neighbor/door dilation for to_visit"},
    {"has_hostile", reinterpret_cast<PyCFunction>(py_has_hostile), METH_FASTCALL, "Fast C++ short-circuit hostile presence check"},
    {"visible_hostiles", reinterpret_cast<PyCFunction>(py_visible_hostiles), METH_FASTCALL, "Fast C++ reachable hostile extractor"},
    {"bfs_build_walkable", reinterpret_cast<PyCFunction>(py_bfs_build_walkable), METH_FASTCALL, "Fast C++ fused BFS walkable mask builder"},
    {"bfs_build_diag", reinterpret_cast<PyCFunction>(py_bfs_build_diag), METH_FASTCALL, "Fast C++ fused BFS diagonal mask builder"},
    {"find_glyphs", reinterpret_cast<PyCFunction>(py_find_glyphs), METH_FASTCALL, "Fast C++ glyph coord scanner"},
    {"find_masked_glyphs", reinterpret_cast<PyCFunction>(py_find_masked_glyphs), METH_FASTCALL, "Fast C++ masked glyph coord scanner"},
    {"find_flagged_hostiles", reinterpret_cast<PyCFunction>(py_find_flagged_hostiles), METH_FASTCALL, "Fast C++ flagged hostile scanner"},
    {"item_check_coords", reinterpret_cast<PyCFunction>(py_item_check_coords), METH_FASTCALL, "Fast C++ item check + disagreement clear"},
    {"fast_tty_message_and_marker", reinterpret_cast<PyCFunction>(py_fast_tty_message_and_marker), METH_FASTCALL, "Fast C++ tty marker scan & message decode"},
    {"count_reachable", reinterpret_cast<PyCFunction>(py_count_reachable), METH_FASTCALL, "Fast C++ count of dis != -1 cells"},
    {"exit_obstruction", reinterpret_cast<PyCFunction>(py_exit_obstruction), METH_FASTCALL, "Fast C++ orthogonal boulder exit obstruction Dijkstra"},
    {"fast_to_search", reinterpret_cast<PyCFunction>(py_fast_to_search), METH_FASTCALL, "Fast C++ fused search_diff + search_prio kernel"},
    {"monster_tracker_step", reinterpret_cast<PyCFunction>(py_monster_tracker_step), METH_FASTCALL, "Fast C++ fused monster tracker update kernel"},
    {"make_every_counter", reinterpret_cast<PyCFunction>(py_make_every_counter), METH_NOARGS, "Create shared C++ EveryCounter"},
    {"make_preempt_checker", reinterpret_cast<PyCFunction>(py_make_preempt_checker), METH_FASTCALL, "Create native C++ PreemptChecker callable"},
    {"run_on_update", reinterpret_cast<PyCFunction>(py_run_on_update), METH_FASTCALL, "Run on_update callback list in native C++"},
    {"update_level_fused", reinterpret_cast<PyCFunction>(py_update_level_fused), METH_FASTCALL, "Fused single-pass C++ update_level + item verification"},
    {nullptr, nullptr, 0, nullptr}
};

static struct PyModuleDef fastgridmodule = {
    PyModuleDef_HEAD_INIT,
    "_fastgrid",
    "C++17 hot-loop grid kernels for AutoAscend",
    -1,
    FastGridMethods
};

PyMODINIT_FUNC PyInit__fastgrid(void) {
    import_array();
    EveryCounterType.tp_name = "_fastgrid.EveryCounter";
    EveryCounterType.tp_basicsize = sizeof(EveryCounterObject);
    EveryCounterType.tp_dealloc = reinterpret_cast<destructor>(EveryCounter_dealloc);
    EveryCounterType.tp_flags = Py_TPFLAGS_DEFAULT;
    EveryCounterType.tp_methods = EveryCounter_methods;
    if (PyType_Ready(&EveryCounterType) < 0) return nullptr;

    PreemptCheckerType.tp_name = "_fastgrid.PreemptChecker";
    PreemptCheckerType.tp_basicsize = sizeof(PreemptCheckerObject);
    PreemptCheckerType.tp_dealloc = reinterpret_cast<destructor>(PreemptChecker_dealloc);
    PreemptCheckerType.tp_call = reinterpret_cast<ternaryfunc>(PreemptChecker_call);
    PreemptCheckerType.tp_flags = Py_TPFLAGS_DEFAULT;
    PreemptCheckerType.tp_doc = "Fast native C++ strategy preempt checker";
    PreemptCheckerType.tp_methods = PreemptChecker_methods;
    if (PyType_Ready(&PreemptCheckerType) < 0) return nullptr;
    PyObject* m = PyModule_Create(&fastgridmodule);
    if (!m) return nullptr;
    Py_INCREF(&EveryCounterType);
    PyModule_AddObject(m, "EveryCounter", reinterpret_cast<PyObject*>(&EveryCounterType));
    Py_INCREF(&PreemptCheckerType);
    PyModule_AddObject(m, "PreemptChecker", reinterpret_cast<PyObject*>(&PreemptCheckerType));
    return m;
}
