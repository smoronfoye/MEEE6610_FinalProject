#   make train   -> bash scripts/run_training.sh   (fit models, tune controllers)
#   make test    -> bash scripts/run_testing.sh    (evaluate, write results/, figures/, tables/)
#   make clean   -> remove Python caches
.PHONY: train test clean
train:
	bash scripts/run_training.sh

test:
	bash scripts/run_testing.sh

clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
