"""Reserve the physical car for one R1.5 process in the Windows session."""
from ctypes import WinDLL, get_last_error, wintypes


class HardwareOwner:
    def __init__(self):
        self.handle = None

    def acquire(self):
        if self.handle:
            return
        kernel = WinDLL('kernel32', use_last_error=True)
        create = kernel.CreateEventW
        create.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR)
        create.restype = wintypes.HANDLE
        close = kernel.CloseHandle
        close.argtypes = (wintypes.HANDLE,)
        close.restype = wintypes.BOOL
        handle = create(None, True, False, 'Local\\R1_Experiment_UI_V1_HardwareOwner')
        code = get_last_error()
        if not handle:
            raise OSError(code, '无法建立 Windows 硬件所有权')
        if code == 183:
            close(handle)
            raise RuntimeError('另一个 R1.5 进程仍持有实车会话')
        self.handle, self.close_handle = handle, close

    def release(self):
        if self.handle:
            self.close_handle(self.handle)
            self.handle = None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_):
        self.release()
