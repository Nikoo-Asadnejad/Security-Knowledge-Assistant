"""Command-line entry point for the project."""

import argparse
import json
import logging
from importlib.metadata import version
from pathlib import Path

from security_rag.bootstrap import (
    chunk_documents,
    download_documents,
    ingest_documents,
    migrate_database,
    storage_statistics,
)
from security_rag.config import Settings
from security_rag.core.application.ingest import IngestionBusy, IngestionError
from security_rag.infrastructure.download import DownloadError


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Security Knowledge Assistant")
    parser.add_argument("--version", action="version", version=version("security-rag"))
    commands = parser.add_subparsers(dest="command")
    download = commands.add_parser("download", help="Download the ten OWASP Markdown documents")
    download.add_argument("--refresh", action="store_true", help="Replace existing documents")
    commands.add_parser("chunk", help="Validate local document chunks and print statistics")
    commands.add_parser("migrate", help="Apply versioned PostgreSQL schema migrations")
    commands.add_parser(
        "ingest", help="Persist parents and embed/index children (API must be stopped)"
    )
    commands.add_parser("stats", help="Print persisted ingestion state and collection counts")
    evaluation = commands.add_parser(
        "evaluate", help="Evaluate fixed retrieval variants and answers"
    )
    evaluation.add_argument("--dataset", type=Path, default=Path("evaluation/questions-all.json"))
    evaluation.add_argument("--output", type=Path, default=Path("evaluation/results/report.json"))
    evaluation.add_argument("--answers", action="store_true", help="Also run local Ollama answers")
    evaluation.add_argument(
        "--validate-only", action="store_true", help="Validate source labels only"
    )
    reranker_case = commands.add_parser(
        "evaluate-reranker", help="Score the isolated API-key rotation example"
    )
    reranker_case.add_argument(
        "--dataset", type=Path, default=Path("evaluation/api-key-rotation.json")
    )
    reranker_case.add_argument(
        "--output", type=Path, default=Path("evaluation/results/api-key-rotation.json")
    )
    reranker_benchmark = commands.add_parser(
        "evaluate-reranker-benchmark", help="Compare rerankers on archived hybrid candidate pools"
    )
    reranker_benchmark.add_argument(
        "--dataset", type=Path, default=Path("evaluation/questions.json")
    )
    reranker_benchmark.add_argument(
        "--baseline", type=Path, default=Path("evaluation/reports/retrieval-v2-2026-12-15.json")
    )
    reranker_benchmark.add_argument(
        "--output", type=Path, default=Path("evaluation/results/reranker-benchmark.json")
    )
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return
    try:
        settings = Settings()
        if args.command == "evaluate-reranker-benchmark":
            from security_rag.evaluation.reranker_experiment import run_experiment

            report = run_experiment(settings, args.dataset, args.baseline, args.output)
            print(json.dumps({"output": str(args.output), "summary": report["summary"]}, indent=2))
            if not all(report["baseline_top_three_reproduced"].values()) or any(
                result["errors"] for result in report["summary"].values()
            ):
                parser.exit(1, "Reranker benchmark recorded errors or baseline drift.\n")
        elif args.command == "evaluate-reranker":
            from security_rag.evaluation.reranker_case import run_case

            report = run_case(settings, args.dataset, args.output)
            print(json.dumps(report, indent=2))
            if any("error_type" in row for row in report["runs"]):
                parser.exit(1, "Reranker evaluation recorded errors; inspect the report.\n")
        elif args.command == "evaluate":
            from security_rag.evaluation.dataset import load_dataset

            if args.validate_only:
                dataset = load_dataset(args.dataset, settings.data_dir)
                print(json.dumps({"valid": True, "questions": len(dataset.questions)}))
                return
            from security_rag.evaluation.runtime import run_evaluation

            report = run_evaluation(settings, args.dataset, args.output, answers=args.answers)
            print(json.dumps({"output": str(args.output), "summary": report["summary"]}, indent=2))
            if any(
                "retrieval_error_type" in row or "error_type" in row.get("ask", {})
                for row in report["rows"]
            ):
                parser.exit(1, "Evaluation recorded errors; inspect the report.\n")
        elif args.command in {"migrate", "ingest", "stats"}:
            logging.basicConfig(level=logging.INFO, format="%(message)s")
            logging.getLogger("httpx").setLevel(logging.WARNING)
            if args.command == "ingest":
                result = ingest_documents(settings).model_dump()
            elif args.command == "migrate":
                result = migrate_database(settings)
            else:
                result = storage_statistics(settings)
            print(json.dumps(result, indent=2, default=str))
        elif args.command == "chunk":
            print(json.dumps(chunk_documents(settings), indent=2))
        else:
            report = download_documents(settings, refresh=args.refresh)
            print(report.model_dump_json(indent=2))
    except IngestionBusy as exc:
        parser.exit(1, f"Ingest failed: {exc}\n")
    except (DownloadError, OSError, ValueError) as exc:
        label = {"chunk": "Chunking", "download": "Download"}.get(
            args.command, args.command.title()
        )
        if args.command in {"migrate", "ingest", "stats"}:
            # Driver messages and configuration values must not disclose credentials.
            parser.exit(1, f"{label} failed ({type(exc).__name__}); check settings and services.\n")
        parser.exit(1, f"{label} failed: {exc}\n")
    except Exception as exc:
        if isinstance(exc, IngestionError):
            print(exc.report.model_dump_json(indent=2))
        parser.exit(
            1,
            f"{args.command.title()} failed ({type(exc).__name__}); "
            "check services and rerun the command.\n",
        )


if __name__ == "__main__":
    main()
