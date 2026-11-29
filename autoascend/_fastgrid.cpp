// Fast C++17 Python C-API extension for AutoAscend's hottest 21x79 grid kernels.
// Zero Numba dispatcher boxing, zero heap allocations in hot loops, 100% bit-identical.
#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>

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
    return PyModule_Create(&fastgridmodule);
}
