"""A private Windows Job Object ties a backend process tree to its gateway."""
import ctypes as c
from ctypes import wintypes as w


class _Basic(c.Structure):
    _fields_ = [("process_time", c.c_longlong), ("job_time", c.c_longlong),
                ("flags", w.DWORD), ("min_ws", c.c_size_t), ("max_ws", c.c_size_t),
                ("processes", w.DWORD), ("affinity", c.c_size_t),
                ("priority", w.DWORD), ("scheduling", w.DWORD)]


class _Extended(c.Structure):
    _fields_ = [("basic", _Basic), ("io", c.c_ulonglong * 6), ("limits", c.c_size_t * 4)]


def own_process(proc):
    kernel = c.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateJobObjectW
    create.restype = w.HANDLE
    job = create(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    job = w.HANDLE(job)
    info = _Extended()
    info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not kernel.SetInformationJobObject(job, 9, c.byref(info), c.sizeof(info))
            or not kernel.AssignProcessToJobObject(job, w.HANDLE(int(proc._handle)))):
        err = c.get_last_error()
        kernel.CloseHandle(job)
        raise c.WinError(err)
    return lambda: kernel.CloseHandle(job)
