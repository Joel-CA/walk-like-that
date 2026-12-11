"""Pure, conservative logical admission; NOT filesystem or crash enforcement.

One trusted broker owns this object. It must reserve before forwarding writes,
complete only after I/O stops, and serialize namespace operations with the actual
backend. Pools/metadata limits are explicit fixture parameters, not site defaults.
No recovery API exists: attaching this empty ledger to retained output is forbidden.
"""
from dataclasses import dataclass
from threading import RLock


MAX_BYTES = 2**63 - 1


def integer(value, *, positive=False):
    if type(value) is not int or not (int(positive) <= value <= MAX_BYTES):
        raise ValueError('Expected bounded integer')
    return value


class AdmissionError(RuntimeError):
    pass


@dataclass
class _Entry:
    pool: str
    extent: int
    linked: bool = True
    handles: int = 0
    pending: int = 0


class AdmissionLedger:
    """Account opaque inode IDs; paths and syscalls belong to a future adapter.

    Every inode incurs a fixed metadata charge and one entry slot. Entry and
    pending-ticket caps apply separately per pool to protect control capacity. Symlink bytes,
    directory metadata and other metadata must be supplied conservatively by the
    adapter. Hard links are unsupported. A private capability selects control pool;
    it is an API boundary, not isolation against hostile code in this process.
    Denial latches ordinary admissions; control records can still be reserved.
    Failed writes retain their entire reservation. Only confirmed truncate/deletion
    releases bytes; neither clears the latch. All methods serialize state changes.
    """
    def __init__(self, *, ordinary_limit, control_limit, max_entries,
                 metadata_charge, max_pending, control_capability, fresh=True):
        if fresh is not True:
            raise AdmissionError('Restart requires durable reconciliation; unsupported')
        if control_capability is None:
            raise ValueError('Control capability required')
        self._limits = {'ordinary': integer(ordinary_limit, positive=True),
                        'control': integer(control_limit, positive=True)}
        self._max_entries = integer(max_entries, positive=True)
        self._max_pending = integer(max_pending, positive=True)
        self._metadata = integer(metadata_charge, positive=True)
        self._capability = control_capability
        self._used = dict.fromkeys(self._limits, 0)
        self._entries = {}
        self._tickets = {}
        self._sequence = 0
        self._failed = False
        self._lock = RLock()

    def _deny(self, reason):
        self._failed = True
        raise AdmissionError(reason)

    def _authorize(self, pool, capability):
        if pool == 'control' and capability is not self._capability:
            self._deny('Protected pool')
        if pool == 'ordinary' and self._failed:
            raise AdmissionError('Admission failure latched')

    def _grow(self, pool, amount):
        if amount > self._limits[pool] - self._used[pool]:
            self._deny('Pool capacity exceeded')
        self._used[pool] += amount

    def create(self, inode, *, extent=0, capability=None):
        """Reserve before create; failed creation remains charged until confirmed absent."""
        integer(extent)
        with self._lock:
            pool = 'control' if capability is self._capability else 'ordinary'
            self._authorize(pool, capability)
            if type(inode) is not int or not 0 <= inode <= MAX_BYTES:
                self._deny('Invalid inode ID')
            if inode in self._entries:
                self._deny('Duplicate inode / hard link unsupported')
            if sum(e.pool == pool for e in self._entries.values()) >= self._max_entries:
                self._deny('Entry capacity exceeded')
            self._grow(pool, extent + self._metadata)
            self._entries[inode] = _Entry(pool, extent)

    def reserve_write(self, inode, length, *, offset=None, capability=None):
        """Return (ticket, offset). None offset appends to reserved high-water extent.

        For truncate growth/fallocate, reserve through the maximum resulting end.
        A future adapter must serialize actual append I/O using returned offsets.
        """
        integer(length)
        if offset is not None:
            integer(offset)
        with self._lock:
            entry = self._entries[inode]
            self._authorize(entry.pool, capability)
            if not entry.linked and not entry.handles:
                self._deny('No live inode reference')
            if self._sequence == MAX_BYTES:
                self._deny('Sequence overflow')
            if sum(self._entries[i].pool == entry.pool
                   for i in self._tickets.values()) >= self._max_pending:
                self._deny('Pending reservation capacity exceeded')
            start = entry.extent if offset is None else offset
            end = start + length
            if end > MAX_BYTES:
                self._deny('Extent overflow')
            # Zero-byte writes do not extend a file, even at a large offset.
            target = max(entry.extent, end) if length else entry.extent
            self._grow(entry.pool, target - entry.extent)
            entry.extent = target
            entry.pending += 1
            self._sequence += 1
            ticket = self._sequence
            self._tickets[ticket] = inode
            return ticket, start

    def complete(self, ticket, *, succeeded=True):
        """Called after I/O quiescence, including partial failure; never refund."""
        with self._lock:
            if type(ticket) is not int or ticket not in self._tickets:
                self._deny('Unknown reservation')
            inode = self._tickets.pop(ticket)
            self._entries[inode].pending -= 1
            if succeeded is not True:
                self._failed = True
            self._collect(inode)

    def open(self, inode, *, capability=None):
        with self._lock:
            entry = self._entries[inode]
            if entry.pool == 'control' and capability is not self._capability:
                self._deny('Protected pool')
            if not entry.linked:
                self._deny('Cannot open unlinked inode')
            if entry.handles == MAX_BYTES:
                self._deny('Handle overflow')
            entry.handles += 1

    def close(self, inode, *, capability=None):
        with self._lock:
            entry = self._entries[inode]
            if entry.pool == 'control' and capability is not self._capability:
                self._deny('Protected pool')
            if not entry.handles:
                self._deny('No open handle')
            entry.handles -= 1
            self._collect(inode)

    def unlink_confirmed(self, inode, *, capability=None):
        """After backend unlink/replace succeeds; old open inode remains charged."""
        with self._lock:
            entry = self._entries[inode]
            if entry.pool == 'control' and capability is not self._capability:
                self._deny('Protected pool')
            entry.linked = False
            self._collect(inode)

    def truncate_confirmed(self, inode, extent, *, capability=None):
        """Refund only a verified shrink after all inode I/O has quiesced.

        Broker must exclude new I/O across backend truncate and this call.
        """
        integer(extent)
        with self._lock:
            entry = self._entries[inode]
            if entry.pool == 'control' and capability is not self._capability:
                self._deny('Protected pool')
            if entry.pending or extent > entry.extent:
                self._deny('Unverified shrink or unreserved growth')
            self._used[entry.pool] -= entry.extent - extent
            entry.extent = extent

    def _collect(self, inode):
        entry = self._entries[inode]
        if not entry.linked and not entry.handles and not entry.pending:
            self._used[entry.pool] -= entry.extent + self._metadata
            del self._entries[inode]

    def snapshot(self):
        """Diagnostic copy only: not a durable checkpoint or restart format."""
        with self._lock:
            return dict(used=dict(self._used), entries=len(self._entries),
                        pending=len(self._tickets), sequence=self._sequence,
                        failed=self._failed)
