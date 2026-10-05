"""Entry point. See README §7."""
from __future__ import annotations
import time
from qcore import get_backend
from expt.common import parse_args, write_results


def main():
    args = parse_args("TEMPLATE experiment")
    t0 = time.perf_counter()
    be = get_backend(args.backend, seed=args.seed)
    config = {"quick": args.quick}
    metrics = {}
    write_results(args.out, config, metrics, be.name, args.seed, t0)


if __name__ == "__main__":
    main()
