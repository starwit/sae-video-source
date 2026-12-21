.PHONY: install test check-settings

default: install

install: check-settings
	poetry install

test: install
	poetry run pytest

check-settings:
	./check_settings.sh
