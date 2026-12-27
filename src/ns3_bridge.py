"""Windows <-> Ubuntu-VM bridge: run FAPPT packet schedules through ns-3 over SSH/SCP.

Environment variables (defaults in config.py):
  FAPPT_NS3_USER  Ubuntu user name in the VM (required)
  FAPPT_NS3_DIR   ns-3 root folder in the VM (default ns-allinone-3.45/ns-3.45)
  FAPPT_NS3_PORT  SSH port forwarded by VirtualBox NAT (default 2222)
Key: ~/.ssh/fappt_ns3 (public key must be in the VM's ~/.ssh/authorized_keys)

  python src/ns3_bridge.py check   -> connectivity + ns-3 folder check
  python src/ns3_bridge.py setup   -> copy ns3/fappt-sat.cc into <ns-3>/scratch and build
"""
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import config  # noqa: E402

REMOTE_IO = 'fappt_io'
NS3_BINARY = 'build/scratch/ns3.45-fappt-sat-default'   # produced by `setup`


def _ssh_base():
    user = os.environ.get('FAPPT_NS3_USER', config.NS3_SSH_USER or '')
    if not user:
        raise RuntimeError('Set FAPPT_NS3_USER to the Ubuntu user name')
    port = os.environ.get('FAPPT_NS3_PORT', str(config.NS3_SSH_PORT))
    opts = ['-i', str(config.NS3_SSH_KEY), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'IdentitiesOnly=yes',
            '-o', 'StrictHostKeyChecking=accept-new']
    return user, port, opts


def ns3_dir():
    return os.environ.get('FAPPT_NS3_DIR', config.NS3_DIR)


def ssh(cmd, timeout=1800):
    user, port, opts = _ssh_base()
    r = subprocess.run(['ssh', *opts, '-p', port, f'{user}@{config.NS3_SSH_HOST}', cmd],
                       capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f'ssh failed ({r.returncode}): {r.stderr.strip()[-2000:]}')
    return r.stdout


def scp(src, dst, timeout=600):
    user, port, opts = _ssh_base()
    host = f'{user}@{config.NS3_SSH_HOST}:'
    src = src.replace('REMOTE:', host)
    dst = dst.replace('REMOTE:', host)
    r = subprocess.run(['scp', *opts, '-P', port, src, dst], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f'scp failed: {r.stderr.strip()}')


def check():
    out = ssh(f'whoami; uname -sr; ls -d {ns3_dir()} && ls {ns3_dir()} | head -20')
    return out


def setup():
    ssh(f'mkdir -p ~/{REMOTE_IO}')
    scp(str(config.ROOT / 'ns3' / 'fappt-sat.cc'), f'REMOTE:{ns3_dir()}/scratch/fappt-sat.cc')
    # re-run cmake on the existing cache (keeps enabled modules) so the new scratch file is picked up
    return ssh(f"cd {ns3_dir()} && sed -i 's/\\r$//' scratch/fappt-sat.cc && "
               f"(cd cmake-cache && cmake .. > /tmp/fappt_cmake.log 2>&1) && "
               f"./ns3 build fappt-sat 2>&1 | tail -5", timeout=3600)


class NS3Link:
    """Channel backend: batch of (job_id, schedule, link) -> ns-3 in the VM."""
    name = 'ns-3'

    def __init__(self, seed=1):
        self.seed = seed
        self.calls = 0
        self.sim_seconds = 0.0

    def run_batch(self, jobs, round_idx=0):
        tag = f'r{round_idx}_{int(time.time())}'
        local_jobs = config.NS3_IO / f'jobs_{tag}.csv'
        local_res = config.NS3_IO / f'results_{tag}.csv'
        with open(local_jobs, 'w', newline='') as f:
            for k, (jid, sched, link) in enumerate(jobs):
                f.write(f"J,{jid},{int(link['rate_bps'])},{link['delay_s']},{link['loss']},"
                        f"{self.seed * 1000 + round_idx * 100 + k % 97 + 1}\n")
                for p, t in sched:
                    f.write(f'P,{p.pid},{p.size},{t:.9f}\n')
        t0 = time.time()
        ssh(f'mkdir -p ~/{REMOTE_IO}')
        scp(str(local_jobs), f'REMOTE:{REMOTE_IO}/{local_jobs.name}')
        args = f'--jobs=$HOME/{REMOTE_IO}/{local_jobs.name} --out=$HOME/{REMOTE_IO}/{local_res.name}'
        if os.environ.get('FAPPT_NS3_VIA_WRAPPER') == '1':     # ./ns3 run checks (and may trigger) a rebuild
            log = ssh(f'cd {ns3_dir()} && ./ns3 run "fappt-sat {args}" 2>&1 | tail -5')
        else:                                                  # default: run the already-built program directly
            log = ssh(f'cd {ns3_dir()} && ./{NS3_BINARY} {args} 2>&1 | tail -5')
        if f'{len(jobs)} jobs done' not in log:
            raise RuntimeError(f'ns-3 run failed:\n{log}')
        scp(f'REMOTE:{REMOTE_IO}/{local_res.name}', str(local_res))
        self.calls += 1
        self.sim_seconds += time.time() - t0
        rx = {}
        with open(local_res) as f:
            for r in csv.DictReader(f):
                rx[(r['job'], int(r['pkt']))] = float(r['rx_time'])
        out = []
        for jid, sched, link in jobs:
            out.append([((jid, p.pid) in rx, rx.get((jid, p.pid), float('inf'))) for p, _ in sched])
        return out


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'check'
    print(check() if cmd == 'check' else setup())
