# open-3dgs-core
#   make render_sim          procedural demo scene: prep -> Verilator RTL -> compare (~1-2 min)
#   make render_real PLY=... CAM=... [GT=gt.png] [OUT=out/real] [BG=1,1,1]
#   make lint | sim | test | clean
PYTHON   ?= python3
KEY_BITS ?= 24
CAP      ?= 2048
TSKIP    ?= 0
LANES    ?= 2
JOBS     ?= $(shell nproc 2>/dev/null || echo 2)
OUT      ?= out/demo
PLY      ?= scenes/synthetic.ply
CAM      ?= scenes/synthetic_cam.json
GT       ?=
TB_ARGS  ?=
BG       ?=
# C++ optimisation of the Verilator model: -O1 builds ~7x faster than -O2 (26 s vs
# 3 min on 2 cores) and simulates ~35% slower; use OPT=-O2 for long real-scene runs.
OPT      ?= -O1

RTL := rtl/o3dgs_pkg.sv rtl/o3dgs_bank.sv rtl/o3dgs_loader.sv rtl/o3dgs_sorter.sv rtl/o3dgs_pe.sv \
       rtl/o3dgs_raster.sv rtl/o3dgs_top.sv
OBJ := build/k$(KEY_BITS)_c$(CAP)_t$(TSKIP)_l$(LANES)$(subst -,_,$(OPT))
SIM := $(OBJ)/Vo3dgs_top
export PYTHONPATH := $(CURDIR)/python

VFLAGS := --cc --exe --build -j $(JOBS) -O3 --x-assign fast --x-initial fast \
          -Wno-WIDTHEXPAND -Wno-UNUSEDSIGNAL -Wno-UNSIGNED -Wno-UNUSEDPARAM \
          -Irtl --top-module o3dgs_top \
          -GKEY_BITS=$(KEY_BITS) -GCAP=$(CAP) -GTSKIP=$(TSKIP) -GLANES=$(LANES) \
          -CFLAGS "$(OPT) -std=c++17" -MAKEFLAGS "OPT_FAST=$(OPT) OPT_SLOW=$(OPT) OPT_GLOBAL=$(OPT)"

.PHONY: all sim lint render_sim render_real scene test clean
all: render_sim

$(SIM): $(RTL) rtl/exp2_lut.svh sim/tb_top.cpp
	@mkdir -p $(OBJ)
	verilator $(VFLAGS) --Mdir $(OBJ) $(RTL) $(CURDIR)/sim/tb_top.cpp -o Vo3dgs_top > $(OBJ)/build.log 2>&1 \
	  || (tail -40 $(OBJ)/build.log; false)
	@echo "[make] built $(SIM)"

sim: $(SIM)

lint:
	verilator --lint-only -Wall -Wno-WIDTHEXPAND -Wno-UNUSEDSIGNAL -Wno-UNSIGNED \
	  -Wno-UNUSEDPARAM -Irtl --top-module o3dgs_top $(RTL)

scenes/synthetic.ply scenes/synthetic_cam.json:
	$(PYTHON) -m o3dgs.cli synth --ply scenes/synthetic.ply --cam scenes/synthetic_cam.json

scene: scenes/synthetic.ply

# generic flow: host prep (stream + FP32 + golden) -> RTL simulation -> comparison
define RUN_FLOW
	$(PYTHON) -m o3dgs.cli prep --ply $(1) --cam $(2) --outdir $(3) \
	  --key-bits $(KEY_BITS) --seg-cap $(CAP) --tskip $(TSKIP) $(if $(BG),--bg $(BG),)
	$(SIM) $(3)/stream.bin \
	  $$($(PYTHON) -c "import json;m=json.load(open('$(3)/meta.json'));print(m['tiles_x'],m['tiles_y'])") \
	  $(3)/rtl.rgb $(3)/perf.json \
	  --bg $$($(PYTHON) -c "import json;m=json.load(open('$(3)/meta.json'));print(','.join(map(str,m['bg_fx'])))") $(TB_ARGS)
	$(PYTHON) -m o3dgs.cli compare --outdir $(3) $(if $(4),--gt $(4),)
endef

render_sim: $(SIM) scenes/synthetic.ply
	@START=$$(date +%s); \
	$(MAKE) --no-print-directory _flow PLY_=scenes/synthetic.ply CAM_=scenes/synthetic_cam.json OUT_=$(OUT) GT_= ; \
	RC=$$?; echo "[make] render_sim finished in $$(( $$(date +%s) - START )) s -> $(OUT)/mosaic.png"; exit $$RC

render_real: $(SIM)
	@test -n "$(PLY)" -a -n "$(CAM)" || (echo "usage: make render_real PLY=scene.ply CAM=cam.json [GT=gt.png] [OUT=dir]"; false)
	$(MAKE) --no-print-directory _flow PLY_=$(PLY) CAM_=$(CAM) OUT_=$(if $(filter out/demo,$(OUT)),out/real,$(OUT)) GT_=$(GT)

_flow:
	$(call RUN_FLOW,$(PLY_),$(CAM_),$(OUT_),$(GT_))

test: $(SIM)
	$(PYTHON) tests/test_rtl_random.py

clean:
	rm -rf build out
