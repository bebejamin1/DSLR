COMMAND = uv run python3 -m dslr



train:
	$(COMMAND) logreg_train

predict:
	$(COMMAND) logreg_predict
