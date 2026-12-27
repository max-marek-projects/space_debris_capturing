WORKDIR = .

lint-fix:
	ruff format $(WORKDIR)
	ruff check --fix $(WORKDIR)
	ty check $(WORKDIR)
	mypy $(WORKDIR)

run:
	python main.py
