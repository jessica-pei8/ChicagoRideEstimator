.PHONY: all test web

all:
	python src/final_project.py

test:
	python -m unittest discover -s tests -v

web:
	streamlit run app/web.py
