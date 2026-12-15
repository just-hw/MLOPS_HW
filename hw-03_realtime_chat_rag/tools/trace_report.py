import argparse
import json
from statistics import median
from uuid import UUID

from sqlalchemy import select

from nimbusdesk.models import ChatRequest, ChatRequestTrace, Dialog
from nimbusdesk.storage import Session


def load_traces(request_ids):
    query = (
        select(ChatRequestTrace, ChatRequest, Dialog.user_id)
        .join(ChatRequest, ChatRequestTrace.request_id == ChatRequest.request_id)
        .join(Dialog, ChatRequest.dialog_id == Dialog.dialog_id)
        .where(ChatRequest.request_id.in_(request_ids))
    )
    with Session() as db:
        return {
            request.request_id: {
                "request_id": str(request.request_id),
                "dialog_id": str(request.dialog_id),
                "tenant_id": request.tenant_id,
                "user_id": user_id,
                "status": request.status,
                "outcome": request.result["status"] if request.result else None,
                "transport": trace.transport,
                "config_version": trace.config_version,
                "first_text_ms": trace.first_text_ms,
                "duration_ms": trace.duration_ms,
                "sources": trace.details.get("sources", []),
                "events": trace.details.get("events", []),
            }
            for trace, request, user_id in db.execute(query)
        }


def median_ms(values):
    measured = [value for value in values if value is not None]
    return round(median(measured), 3) if measured else None


def summarize(rows):
    eligible = [row for row in rows if row["status"] not in {"running", "cancelled"}]
    errors = sum(row["status"] in {"failed", "timed_out", "dependency_error"} for row in eligible)
    return {
        "requests": len(rows),
        "eligible": len(eligible),
        "cancelled": sum(row["status"] == "cancelled" for row in rows),
        "running": sum(row["status"] == "running" for row in rows),
        "errors": errors,
        "error_rate": errors / len(eligible) if eligible else None,
        "first_text_median_ms": median_ms(row["first_text_ms"] for row in eligible),
        "duration_median_ms": median_ms(row["duration_ms"] for row in eligible),
    }


def main():
    parser = argparse.ArgumentParser(description="Сводка и трассы явно выбранных запросов чата")
    parser.add_argument("--ids", required=True, help="Список request_id через пробел")
    parser.add_argument("--details", action="store_true", help="Показать этапы и идентификаторы")
    args = parser.parse_args()
    try:
        request_ids = list(dict.fromkeys(UUID(value) for value in args.ids.split()))
    except ValueError:
        parser.error("Все request_id должны быть UUID")
    if not request_ids:
        parser.error("Передайте хотя бы один request_id")
    traces = load_traces(request_ids)
    missing = [str(request_id) for request_id in request_ids if request_id not in traces]
    if missing:
        parser.error(f"Трассы не найдены: {', '.join(missing)}")
    rows = [traces[request_id] for request_id in request_ids]
    output = {"summary": summarize(rows)}
    if args.details:
        output["traces"] = rows
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
