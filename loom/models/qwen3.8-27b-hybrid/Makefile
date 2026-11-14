PYTHON ?= /home/ilintar/venv/bin/python
ROOT := $(abspath ../../..)
BUILD ?= $(ROOT)/build-hybrid
INSTALL ?= $(CURDIR)/.local/install
BIN ?= $(CURDIR)/.local/bin/loom-serve
URL ?= http://127.0.0.1:8082
RESULTS ?= $(CURDIR)/.local/results
export TMPDIR := $(CURDIR)/.local/tmp
MANAGE = $(PYTHON) tools/manage.py --install "$(INSTALL)" --binary "$(BIN)" --url "$(URL)"

.PHONY: verify build install fetch rekey derive derive-i4 probe-i4 serve start stop status bench eval
verify:
	sha256sum -c SHA256SUMS
build:
	BUILD="$(BUILD)" PYTHON="$(PYTHON)" sh tools/build.sh
install fetch:
	$(MANAGE) install $(ARGS)
rekey:
	$(MANAGE) rekey
derive:
	$(MANAGE) derive
derive-i4:
	$(PYTHON) tools/derive_i4.py --source-install "$(INSTALL)" --binary "$(BIN)" --url "$(URL)" $(ARGS)
probe-i4:
	mkdir -p "$(RESULTS)" "$(TMPDIR)"
	$(CURDIR)/.local/bin/loom-compile variants/i4-k/resident_codes.loom --format=xdna --output="$(RESULTS)/resident-codes.xdna" --compile-report=details --compile-report-output="$(RESULTS)/resident-codes.json"
serve:
	$(MANAGE) serve
start:
	$(MANAGE) start
stop:
	$(MANAGE) stop
status:
	$(MANAGE) status
bench:
	mkdir -p "$(RESULTS)" "$(TMPDIR)"
	$(PYTHON) tools/bench.py --url "$(URL)" --trials 3 --decode-tokens 128 --prefill-tokens 16384 --out "$(RESULTS)/bench.json" $(ARGS)
eval:
	mkdir -p "$(RESULTS)" "$(TMPDIR)"
	$(PYTHON) tools/eval.py --url "$(URL)" --out "$(RESULTS)/eval.json" $(ARGS)
