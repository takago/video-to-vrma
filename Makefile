.PHONY: init up down logs test
init:
	@test -f .env || (umask 077; sed "s/REPLACE_ME/$$(openssl rand -hex 32)/" .env.example > .env)
up: init
	docker compose up -d --build
down:
	docker compose down
logs:
	docker compose logs -f
test:
	python -m pytest -q
