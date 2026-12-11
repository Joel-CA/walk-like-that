"""Linux allocation storage accounting and periodic interruption (not a quota)."""
from contextlib import contextmanager
import math
import os
from pathlib import Path
import signal
import stat
import time

from reproduction_serial import OUTPUT_LIMIT, require


class StorageBudget:
    """Count the entire exclusive evaluation root, including logs/partial files.

    Inputs/snapshot must live outside this root. Internal regular-file symlinks
    (scoring views) count only their own bytes; targets are counted in the tree.
    Hard links are counted per name, conservatively. No baseline subtraction.
    """
    def __init__(self, root, *, limit=OUTPUT_LIMIT, reserve=1024**3):
        self.root = Path(root).absolute()
        require(self.root == self.root.resolve() and self.root.is_dir(),
                'Storage root must be an existing canonical directory')
        require(type(limit) is int and 0 < limit <= OUTPUT_LIMIT, 'Invalid storage limit')
        require(type(reserve) is int and reserve > 0, 'Invalid free-space reserve')
        self.limit, self.reserve = limit, reserve
        info = self.root.stat()
        self.identity = (info.st_dev, info.st_ino)
        self.last = None

    def __call__(self, deadline):
        def check_time():
            if time.monotonic() >= deadline:
                raise TimeoutError('Storage scan allocation deadline reached')
        check_time()
        info = self.root.lstat()
        require(stat.S_ISDIR(info.st_mode) and (info.st_dev, info.st_ino) == self.identity,
                'Storage root identity changed')
        total, files = 0, 0
        pending = [self.root]
        while pending:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    check_time()
                    info = entry.stat(follow_symlinks=False)
                    require(info.st_dev == self.identity[0], 'Nested storage filesystem')
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(Path(entry.path))
                    elif stat.S_ISLNK(info.st_mode):
                        target = Path(entry.path).resolve(strict=True)
                        require(target.is_relative_to(self.root) and target.is_file(),
                                'Storage link must target an internal regular file')
                    else:
                        require(stat.S_ISREG(info.st_mode), 'Unsupported storage entry')
                    # Include directory metadata, allocated blocks and sparse logical size.
                    total += max(info.st_size, info.st_blocks * 512)
                    files += 1
                    self.last = dict(bytes=total, entries=files, limit=self.limit)
                    require(total < self.limit, 'Aggregate output storage limit reached')
        free = os.statvfs(self.root)
        available = free.f_bavail * free.f_frsize
        self.last = dict(bytes=total, entries=files, limit=self.limit, available_bytes=available)
        require(available >= self.reserve, 'Output filesystem free-space reserve reached')
        check_time()
        return self.last


@contextmanager
def watchdog(check, deadline, *, interval=5.0):
    """Run checks in the main thread; exceptions unwind active child cleanup.

    SIGALRM is reserved for this context. The one-shot timer is rearmed after
    each scan, avoiding recursive scans. Errors latch even if a nested wrapper
    catches the interruption. Polling cannot replace a hard filesystem quota.
    """
    require(math.isfinite(interval) and 0 < interval <= 5, 'Invalid storage interval')
    require(signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0), 'SIGALRM timer already in use')
    previous = signal.getsignal(signal.SIGALRM)
    failure = []

    def guarded():
        if failure:
            raise failure[0]
        timer = signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            return check(deadline)
        except BaseException as exc:
            failure.append(exc)
            raise
        finally:
            if timer[0] and not failure:
                signal.setitimer(signal.ITIMER_REAL, interval)

    def tick(_signum, _frame):
        guarded()
        signal.setitimer(signal.ITIMER_REAL, interval)

    guarded()
    signal.signal(signal.SIGALRM, tick)
    signal.setitimer(signal.ITIMER_REAL, interval)
    try:
        yield guarded
        signal.setitimer(signal.ITIMER_REAL, 0)
        guarded()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
