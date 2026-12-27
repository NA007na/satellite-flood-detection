"""Channel backends for FAPPT rounds.

PythonLink : analytic point-to-point model mirroring the ns-3 scenario (serialisation at the
             link rate + propagation delay + i.i.d. packet loss). Used for fast checks and as a
             clearly-labelled fallback when the ns-3 VM is unreachable.
NS3Link    : (ns3_bridge.py) runs the same schedule through ns-3 in the Ubuntu VM.
"""
import zlib

import numpy as np

from fappt import UDP_IP_OVERHEAD


class PythonLink:
    name = 'python-model'

    def __init__(self, seed=1):
        self.seed = seed

    def run(self, sched, link, round_idx=0):
        key = f"{link['rate_bps']}-{link['delay_s']}-{link['loss']}-{round_idx}-{self.seed}"
        rng = np.random.default_rng(zlib.crc32(key.encode()))
        out = []
        for p, t in sched:
            tx = (p.size + UDP_IP_OVERHEAD + 2) * 8 / link['rate_bps']
            ok = rng.random() >= link['loss']
            out.append((ok, t + tx + link['delay_s']))
        return out

    def run_batch(self, jobs, round_idx=0):
        return [self.run(sched, link, round_idx) for _, sched, link in jobs]
