"""Command-line interface for photon orbits, deflection, and tracing."""
import argparse
import json

from .light import deflect, trace
from .census import census_status, load_cases, run_census
from .delivery import create_bundle, selfcheck, verify_bundle
from .matter import isco_radii
from .strong import strong_deflection
from .metric import Metric
from .orbits import photon_orbits


def main(argv=None):
    parser = argparse.ArgumentParser(prog="geod")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("photon", "deflect", "trace", "isco", "strong", "census", "bundle", "verify", "selfcheck"):
        p = sub.add_parser(command)
        if command in ("photon", "deflect", "trace", "isco", "strong"):
            p.add_argument("--f", required=True)
            p.add_argument("--params", default="{}")
        if command == "deflect":
            impact = p.add_mutually_exclusive_group(required=True)
            impact.add_argument("--b", type=float)
            impact.add_argument("--delta", type=float)
        elif command == "trace":
            p.add_argument("--b", required=True, type=float)
        if command == "trace":
            p.add_argument("--out", required=True)
        if command == "census":
            p.add_argument("--cases", required=True)
            p.add_argument("--out", required=True)
            p.add_argument("--status", action="store_true")
        if command == "bundle":
            p.add_argument("--results", required=True)
            p.add_argument("--out", required=True)
        if command == "verify":
            p.add_argument("bundle_dir")
            p.add_argument("--recompute")
    args = parser.parse_args(argv)
    try:
        if args.command == "census":
            cases = load_cases(args.cases)
            if args.status:
                print(json.dumps({"cases": census_status(cases, args.out)}, allow_nan=False))
                return 0
            return run_census(args.cases, args.out)
        if args.command == "bundle":
            create_bundle(args.results, args.out)
            print(json.dumps({"status": "created", "out": args.out}))
            return 0
        if args.command == "verify":
            ok, message = verify_bundle(args.bundle_dir, args.recompute)
            print(message)
            return 0 if ok else 1
        if args.command == "selfcheck":
            print(json.dumps(selfcheck(), allow_nan=False))
            return 0
        metric = Metric(args.f, json.loads(args.params))
        if args.command == "photon":
            result = {"orbits": photon_orbits(metric)}
            print(json.dumps(result, allow_nan=False))
        elif args.command == "isco":
            isco, marginally_bound = isco_radii(metric)
            print(json.dumps({"isco": isco, "marginally_bound": marginally_bound}, allow_nan=False))
        elif args.command == "deflect":
            if args.delta is not None:
                print(json.dumps(deflect(metric, delta=args.delta), allow_nan=False))
            else:
                print(json.dumps(deflect(metric, args.b), allow_nan=False))
        elif args.command == "strong":
            print(json.dumps(strong_deflection(metric), allow_nan=False))
        else:
            result = trace(metric, args.b)
            with open(args.out, "w", encoding="utf-8") as stream:
                json.dump(result, stream, allow_nan=False)
                stream.write("\n")
        return 0
    except Exception as exc:
        parser.error(str(exc))
