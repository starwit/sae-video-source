.PHONY: install test e2e-test check-settings

default: install

install: check-settings
	poetry install

test: install
	poetry run pytest

check-settings:
	./check_settings.sh

e2e-test: install
	poetry run pytest -m e2e tests/e2e -s -v
