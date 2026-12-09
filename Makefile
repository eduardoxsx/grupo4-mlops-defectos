PYTHON ?= python
IMAGEN ?= defectos-mlops:1.0

.PHONY: install validate train predict test api monitor docker-build docker-run all

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

validate:
	$(PYTHON) -m src.data_validation

train:
	$(PYTHON) -m src.train

predict:
	$(PYTHON) -m src.predict

test:
	$(PYTHON) -m pytest -q

api:
	$(PYTHON) -m uvicorn src.api:app --reload

monitor:
	$(PYTHON) -m src.monitor

docker-build:
	docker build -t $(IMAGEN) .

docker-run:
	docker run --rm -p 8000:8000 $(IMAGEN)

all: validate train predict test monitor
