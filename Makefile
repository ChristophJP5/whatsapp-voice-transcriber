.PHONY: install test clean run daemon setup

VENV_DIR := venv
PYTHON := $(VENV_DIR)/bin/python
PIP := $(VENV_DIR)/bin/pip
NODE := node

install: $(VENV_DIR)
	$(PIP) install -r requirements.txt
	npm install
	$(NODE) -e "console.log('Node version:', process.version)"
	@echo "Dependencies installed. Edit config.yaml and run 'make daemon' or 'make run'"

$(VENV_DIR):
	python3 -m venv $(VENV_DIR)

test:
	PYTHONPATH=. $(PYTHON) -m pytest tests/ -v

run:
	PYTHONPATH=. $(PYTHON) -m src.main --audio $(FILE) --sender $(SENDER)

daemon:
	PYTHONPATH=. $(PYTHON) -m src.main --daemon --config config.yaml

setup:
	@test -f config.yaml || (cp config.example.yaml config.yaml && echo "Created config.yaml — please edit it!")
	@mkdir -p temp logs
	@echo "Setup complete. Run 'make install' then 'make daemon'"

clean:
	rm -rf temp/* logs/* .wa-session/*

fmt:
	$(PYTHON) -m black src/ tests/ 2>/dev/null || echo "black not installed, skipping"
