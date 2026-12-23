import ctypes, os, numpy as np
L = ctypes.CDLL(os.path.dirname(os.path.abspath(__file__)) + '/libmc.so'); V = ctypes.c_void_p; L.merge_read.argtypes = [ctypes.c_int, V, V, ctypes.c_int, V, V, V, V, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, V, V]
def merge(bp, bq, parts, maxcov, band=48, slack=800):
    A = [(np.ascontiguousarray(p[0], np.float64), np.ascontiguousarray(p[1], np.float32)) for p in parts]; k = len(A); ln = np.array([len(a[0]) for a in A], np.int32); PP = (V * max(k, 1))(*[a[0].ctypes.data for a in A]); PQ = (V * max(k, 1))(*[a[1].ctypes.data for a in A]); sp = np.array([p[2:6] for p in parts], np.float64)
    bp = np.ascontiguousarray(bp, np.float64); bq = np.ascontiguousarray(bq, np.float32); out = ctypes.create_string_buffer(6 * len(bp) + 1); u = ctypes.c_double()
    n = L.merge_read(len(bp), bp.ctypes.data, bq.ctypes.data, k, ln.ctypes.data, PP, PQ, sp.ctypes.data, maxcov, band, slack, 1.5, out, ctypes.byref(u)); return out.raw[:n].decode(), u.value
