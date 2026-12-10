"""Linux process and cgroup measurements; no monitoring dependencies."""
import resource
import sys
from pathlib import Path

def _cgroup_value(*paths):
    for path in paths:
        try:
            return int(Path(path).read_text().strip()) / 1048576
        except (OSError, ValueError):
            pass
    return None

def memory_metrics():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mib = peak / (1048576 if sys.platform == 'darwin' else 1024)
    rss = None
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                rss = int(line.split()[1]) / 1024
                break
    except OSError:
        pass
    return {'rss_mib': rss, 'peak_rss_mib': peak_mib,
            'cgroup_current_mib': _cgroup_value('/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory/memory.usage_in_bytes'),
            'cgroup_peak_mib': _cgroup_value('/sys/fs/cgroup/memory.peak', '/sys/fs/cgroup/memory/memory.max_usage_in_bytes'),
            'cgroup_limit_mib': _cgroup_value('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes')}
