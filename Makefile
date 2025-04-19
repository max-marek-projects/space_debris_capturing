WORKDIR = .

style:
	isort $(WORKDIR)
	black $(WORKDIR)
	flake8 $(WORKDIR)
	mypy $(WORKDIR)

run:
	python main.py
