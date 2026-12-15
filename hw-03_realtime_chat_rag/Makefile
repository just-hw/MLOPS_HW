COMPOSE := docker compose

.PHONY: env up web health seed chunks index test persistence account trace-report trace-details trace-ticket-retry eval eval-check down
export TRACE_REQUESTS
env:
	python3 -B tools/create_env.py

up: env
	$(COMPOSE) build agent
	$(COMPOSE) up --no-build --wait

web: env
	$(COMPOSE) build frontend
	$(COMPOSE) up --no-build --wait frontend

health:
	$(COMPOSE) exec -T agent /app/.venv/bin/python -m tools.nimbusdesk_cli health

seed:
	$(COMPOSE) exec -T domain /app/.venv/bin/python -m nimbusdesk.seed

chunks:
	@python3 -B -m agent.knowledge chunks

index:
	$(COMPOSE) run --rm --no-deps agent -m agent.knowledge index

test:
	python3 -B tools/validate_data.py
	$(COMPOSE) exec -T agent /app/.venv/bin/python -m pytest -q -p no:cacheprovider tests

persistence:
	@set -e; run_id=$$(python3 -c 'from uuid import uuid4; print(uuid4())'); \
	$(COMPOSE) exec -T agent /app/.venv/bin/python -m tests.persistence prepare "$$run_id"; \
	$(COMPOSE) exec -T domain /app/.venv/bin/python -m nimbusdesk.seed; \
	$(COMPOSE) exec -T agent /app/.venv/bin/python -m tests.persistence check-seed "$$run_id"; \
	$(COMPOSE) rm --stop --force agent domain qdrant db; \
	$(COMPOSE) up --no-build --pull never --wait db qdrant domain agent; \
	$(COMPOSE) exec -T agent /app/.venv/bin/python -m tests.persistence check-restart "$$run_id"

account:
	$(COMPOSE) exec -T agent /app/.venv/bin/python -m tools.nimbusdesk_cli account

trace-report:
	$(COMPOSE) exec -T agent /app/.venv/bin/python -m tools.trace_report --ids "$$TRACE_REQUESTS"

trace-details:
	$(COMPOSE) exec -T agent /app/.venv/bin/python -m tools.trace_report --ids "$$TRACE_REQUESTS" --details

trace-ticket-retry:
	$(COMPOSE) exec -T agent /app/.venv/bin/python -m pytest -q -s -p no:cacheprovider tests/test_ticket_retry.py

eval:
	sh tools/run_evaluation.sh

eval-check:
	sh tools/run_evaluation.sh --check

down:
	$(COMPOSE) --profile web down
