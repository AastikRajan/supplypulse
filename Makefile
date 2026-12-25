.PHONY: all install db backtest test app
all: install db backtest test

install:
	pip install -r requirements.txt

db:
	python -m supplypulse.ingest

backtest:
	python -m supplypulse.forecast

test:
	python -m pytest -q

app:
	streamlit run app.py
