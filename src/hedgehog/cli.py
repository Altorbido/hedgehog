"""Command-line interface: ``hedgehog demo | plan | serve``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hedgehog import __version__


def _cmd_demo(args: argparse.Namespace) -> int:
    from hedgehog.synthetic import generate

    df = generate(n_days=args.days, seed=args.seed)
    out = df.assign(date=df["date"].dt.strftime("%Y-%m-%d"))
    out.to_csv(args.out, index=False)
    print(f"Wrote {len(out)} rows ({out['campaign'].nunique()} campaigns) to {args.out}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    from hedgehog.allocate import allocate, marginal_efficiency
    from hedgehog.fit import fit_dataset
    from hedgehog.ingest import IngestError, combine, load_csv

    try:
        data = combine(load_csv(Path(p), platform=args.platform) for p in args.files)
        report = fit_dataset(data.df, args.objective)
        plan = allocate(report.fits, args.budget,
                        min_share=args.min_pct / 100, max_share=args.max_pct / 100)
    except (IngestError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({"campaigns": plan.to_records(),
                          "skipped": [s.__dict__ for s in report.skipped],
                          "notes": list(plan.notes)}, indent=2))
        return 0

    eff = "mROAS" if plan.objective == "revenue" else "mCPA"
    width = max(len(a.fit.key) for a in plan.allocations)
    print(f"{'Campaign':<{width}}  {'Now/day':>9}  {'Plan/day':>9}  {'Change':>7}  "
          f"{eff + ' now→plan':>16}")
    for a in sorted(plan.allocations, key=lambda a: -a.change):
        now = marginal_efficiency(plan.objective, a.current_marginal)
        after = marginal_efficiency(plan.objective, a.recommended_marginal)
        flag = "  ⚠" if a.fit.warnings or a.extrapolated else ""
        print(f"{a.fit.key:<{width}}  {a.current_spend:>9,.0f}  {a.recommended_spend:>9,.0f}  "
              f"{a.change_pct:>+7.0%}  {now:>7.2f} → {after:<6.2f}{flag}")
    unit = "revenue" if plan.objective == "revenue" else "conversions"
    print(f"\nPredicted {unit}/day: {plan.current_response:,.0f} → "
          f"{plan.recommended_response:,.0f} ({plan.lift_pct:+.1%})")
    for note in plan.notes:
        print(f"note: {note}")
    for s in report.skipped:
        print(f"skipped {s.key}: {s.reason}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("hedgehog.web.app:create_app", factory=True, host=args.host, port=args.port,
                reload=args.reload)
    return 0


def _cmd_db(args: argparse.Namespace) -> int:
    from hedgehog.config import Settings
    from hedgehog.db import Database

    settings = Settings.from_env()
    Database(settings.database_url).migrate()
    print(f"Database at {settings.database_url} is up to date.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hedgehog", description="Response curves and budget reallocation for paid media."
    )
    parser.add_argument("--version", action="version", version=f"hedgehog {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="write a synthetic demo dataset to CSV")
    demo.add_argument("--out", default="hedgehog-demo.csv")
    demo.add_argument("--days", type=int, default=120)
    demo.add_argument("--seed", type=int, default=7)
    demo.set_defaults(func=_cmd_demo)

    plan = sub.add_parser("plan", help="fit curves and recommend a budget split")
    plan.add_argument("files", nargs="+", help="one or more CSV exports")
    plan.add_argument("--platform", default="auto",
                      choices=["auto", "meta", "google", "tiktok", "generic"])
    plan.add_argument("--objective", default="revenue", choices=["revenue", "conversions"])
    plan.add_argument("--budget", type=float, help="daily budget (default: current total)")
    plan.add_argument("--min-pct", type=float, default=50, help="floor, %% of current spend")
    plan.add_argument("--max-pct", type=float, default=200, help="ceiling, %% of current spend")
    plan.add_argument("--json", action="store_true", help="print machine-readable JSON")
    plan.set_defaults(func=_cmd_plan)

    serve = sub.add_parser("serve", help="run the web dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=_cmd_serve)

    db = sub.add_parser("db", help="database maintenance")
    db_sub = db.add_subparsers(dest="db_command", required=True)
    db_sub.add_parser("upgrade", help="apply migrations (DATABASE_URL, default ./hedgehog.db)"
                      ).set_defaults(func=_cmd_db)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
