// open-3dgs-core : sorted-segment fetch, sub-tile issue, 4x4 PE array, tile output
// SPDX-License-Identifier: MIT
//
// For every sorted Gaussian of the active segment the issue stage emits one
// (Gaussian, sub-tile) pair per cycle for each sub-tile that is (a) inside the
// Gaussian's 3.33-sigma box (host-computed mask) and (b) not yet frozen.  A
// Gaussian with no live sub-tile costs one bubble cycle.  The 16 PEs process
// the 16 pixels of the issued sub-tile in parallel (II = 1).  When every
// sub-tile of a tile is frozen the remaining records of the tile are dropped.
module o3dgs_raster
#(
  parameter int CAP      = 2048,
  parameter int KEY_BITS = 32,
  parameter int TSKIP = 0,
  parameter int LANES = 1,          // number of raster lanes in the core
  parameter int LANE_ID = 0,        // this lane (checkerboard half when LANES = 2)
  parameter int AW       = $clog2(CAP),
  parameter int KIW      = KEY_BITS + AW
) (
  input  logic              clk,
  input  logic              rst_n,
  // active bank
  input  logic              seg_valid,       // bank[rb] holds a sorted segment
  input  logic [AW:0]       seg_n,
  input  logic [15:0]       seg_tile,
  input  logic              seg_tile_last,
  input  logic              seg_in_b,        // sorted list lives in kb
  output logic              seg_release,     // one-cycle pulse: bank[rb] consumed
  output logic [AW-1:0]     ka_ra,
  input  logic [KIW-1:0]    ka_rd,
  output logic [AW-1:0]     kb_ra,
  input  logic [KIW-1:0]    kb_rd,
  output logic [AW-1:0]     rec_ra,
  input  o3dgs_pkg::rec_t              rec_rd,
  // output: one 4x4 sub-tile (16 x RGB888) per beat
  output logic              m_valid,
  input  logic              m_ready,
  output logic [15:0]       m_tile,
  output logic [3:0]        m_sub,
  output logic [16*24-1:0]  m_pix,
  input  logic [3*o3dgs_pkg::COL_W-1:0] bg,   // background {b, g, r}, Q.COL_FB
  // perf
  output logic              busy,
  output logic [63:0]       pc_records,
  output logic [63:0]       pc_issue,
  output logic [63:0]       pc_bubble,
  output logic [63:0]       pc_culled,
  output logic [63:0]       pc_frozen_skip,
  output logic [63:0]       pc_frozen_late,
  output logic [63:0]       pc_blends,
  output logic [63:0]       pc_dropped
);
  import o3dgs_pkg::*;
  localparam int FD = 8;           // prefetch FIFO depth
  // sub-tiles owned by this lane: 2 lanes split the 4x4 sub-tiles as a checkerboard
  localparam logic [15:0] LMASK = (LANES == 1) ? 16'hFFFF : (LANE_ID == 0 ? 16'hA5A5 : 16'h5A5A);
  localparam int NOUT = 16 / LANES;
  localparam int FAW = $clog2(FD);

  typedef enum logic [1:0] {R_WAIT, R_RUN, R_DRAIN, R_OUT} rst_t;
  rst_t st;

  // ---------------- fetch ----------------
  logic [AW:0]  fi;            // next list index to fetch
  logic         f1_v, f2_v;
  logic         tile_done;     // all 16 sub-tiles frozen
  rec_t         fifo [FD];
  logic [FAW:0] fcnt;
  logic [FAW-1:0] fwp, frp;

  wire  [KIW-1:0] srt_rd  = seg_in_b ? kb_rd : ka_rd;
  wire            room    = (32'(fcnt) + 32'(f1_v) + 32'(f2_v)) < FD;
  wire            f0_fire = (st == R_RUN) && (fi < seg_n) && room && !tile_done;

  assign ka_ra  = fi[AW-1:0];
  assign kb_ra  = fi[AW-1:0];
  assign rec_ra = srt_rd[AW-1:0];

  // ---------------- issue ----------------
  logic        cur_v;
  rec_t        cur;
  logic [15:0] cur_rem;
  logic [15:0] frozen_reg;

  wire [15:0] live = cur_rem & ~frozen_reg;
  logic [3:0] pick;
  always_comb begin
    pick = '0;
    for (int i = 15; i >= 0; i--) if (live[i]) pick = 4'(i);
  end
  wire [15:0] live_rest = live & ~(16'd1 << pick);
  wire        issue     = cur_v && (live != 0);
  wire        cur_fin   = cur_v && (live_rest == 0);      // current record done after this cycle
  wire        fifo_ne   = (fcnt != 0);
  wire        pop       = fifo_ne && (!cur_v || cur_fin);
  rec_t       fifo_head;
  assign fifo_head = fifo[frp];

  // ---------------- PE array ----------------
  logic [15:0] low_next, upd;
  logic [15:0] vbs, vls;
  logic [3:0]  sbs [16];
  logic        clr;
  logic [3:0]  out_s, out_k;
  logic [23:0] rgb [16];
  // freeze state of the sub-tile at the blend stage: frozen_reg holds every
  // update older than one cycle, the term below forwards last cycle's update
  logic [15:0] lnq, updq, pmaskq, pfrzq;
  logic        popq;
  logic        vbq;
  logic [3:0]  sbq;
  wire         frozen_now = frozen_reg[sbs[0]] | (vbq && (sbq == sbs[0]) && (&lnq));

  for (genvar p = 0; p < 16; p++) begin : g_pe
    o3dgs_pe #(.PX(p % 4), .PY(p / 4), .TSKIP(TSKIP), .LANES(LANES)) u_pe (
      .clk, .v0(issue), .s0(pick), .r0(cur),
      .low_next(low_next[p]), .frozen(frozen_now),
      .blend_upd(upd[p]), .vb_o(vbs[p]), .sb_o(sbs[p]), .vlast_o(vls[p]),
      .clr, .rd_s(out_s), .bg, .rd_rgb(rgb[p]));
  end

  // pipeline occupancy (all PEs share the valid pipe; PE 0's last-stage valid + a counter)
  logic [4:0] inflight;
  wire        pipe_empty = (inflight == 0);

  for (genvar p = 0; p < 16; p++) begin : g_pix
    assign m_pix[24*p +: 24] = rgb[p];
  end
  assign m_valid = (st == R_OUT);
  assign m_sub   = out_s;
  // k-th sub-tile of this lane (checkerboard order when LANES = 2)
  assign out_s = (LANES == 1) ? out_k : 4'({out_k[2:0], 1'b0} | 4'(out_k[1] ^ 1'(LANE_ID)));
  wire all_frozen = ((frozen_reg | ~LMASK) == 16'hFFFF);

  function automatic logic [4:0] popc(input logic [15:0] x);
    popc = '0;
    for (int i = 0; i < 16; i++) popc += 5'(x[i]);
  endfunction

  assign busy = (st != R_WAIT);
  // segment fully consumed: release the bank in the same cycle (combinational)
  wire seg_end = (st == R_RUN) && (fi >= seg_n || tile_done) && !f0_fire && !f1_v && !f2_v &&
                 !fifo_ne && (!cur_v || cur_fin);
  assign seg_release = seg_end;
  // PE state is cleared once after reset and after every tile has been sent
  logic init_q;
  assign clr  = init_q || ((st == R_OUT) && m_ready && (out_k == 4'(NOUT - 1)));

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      init_q <= 1'b1;
      st <= R_WAIT; fi <= '0; f1_v <= 1'b0; f2_v <= 1'b0; fcnt <= '0; fwp <= '0; frp <= '0;
      cur_v <= 1'b0; cur_rem <= '0; frozen_reg <= '0; vbq <= 1'b0; sbq <= '0; lnq <= '0; updq <= '0; popq <= 1'b0; tile_done <= 1'b0; inflight <= '0;
      out_k <= '0; m_tile <= '0;
      pc_records <= '0; pc_issue <= '0; pc_bubble <= '0; pc_culled <= '0;
      pc_frozen_skip <= '0; pc_frozen_late <= '0; pc_blends <= '0; pc_dropped <= '0;
    end else begin
      init_q <= 1'b0;

      // ---- fetch pipeline: F0 list read -> F1 record read -> F2 push
      f1_v <= f0_fire;
      f2_v <= f1_v;
      if (f0_fire) fi <= fi + 1'b1;
      if (f2_v) begin
        fifo[fwp] <= rec_rd;
        fwp <= fwp + 1'b1;
      end
      fcnt <= fcnt + (f2_v ? 1'b1 : 1'b0) - (pop ? 1'b1 : 1'b0);
      if (pop) frp <= frp + 1'b1;

      // ---- issue
      if (issue) pc_issue <= pc_issue + 1;
      if (cur_v && live == 0) pc_bubble <= pc_bubble + 1;
      if (pop) begin
        cur_v   <= 1'b1;
        cur     <= fifo_head;
        cur_rem <= fifo_head.mask & LMASK;
        pc_records     <= pc_records + 1;
      end else if (cur_v) begin
        if (cur_fin) cur_v <= 1'b0;
        cur_rem <= live_rest;
      end

      // ---- PE pipeline occupancy & freeze tracking
      inflight <= inflight + (issue ? 5'd1 : 5'd0) - (vls[0] ? 5'd1 : 5'd0);
      vbq <= vbs[0]; sbq <= sbs[0]; lnq <= low_next; updq <= upd;
      // perf: popcounts on registered copies (off the issue path)
      popq <= pop; pmaskq <= fifo_head.mask; pfrzq <= frozen_reg;
      if (popq) begin
        pc_culled      <= pc_culled + 64'(popc(LMASK & ~pmaskq));
        pc_frozen_skip <= pc_frozen_skip + 64'(popc(pmaskq & pfrzq & LMASK));
      end
      if (vbq && (&lnq)) frozen_reg[sbq] <= 1'b1;
      if (vbs[0] && frozen_now) pc_frozen_late <= pc_frozen_late + 1;
      if (vbq) pc_blends <= pc_blends + 64'(popc(updq));

      unique case (st)
        R_WAIT: if (seg_valid && !init_q) begin
          st <= R_RUN; fi <= '0; m_tile <= seg_tile;
          tile_done <= all_frozen;
        end
        R_RUN: begin
          if (all_frozen) tile_done <= 1'b1;
          if (seg_end) begin
            pc_dropped <= pc_dropped + 64'(seg_n - fi);
            st <= seg_tile_last ? R_DRAIN : R_WAIT;
          end
        end
        R_DRAIN: if (pipe_empty && !issue) begin st <= R_OUT; out_k <= '0; end
        R_OUT: if (m_ready) begin
          out_k <= out_k + 1'b1;
          if (out_k == 4'(NOUT - 1)) begin
            st <= R_WAIT; frozen_reg <= '0; tile_done <= 1'b0;
          end
        end
        default: st <= R_WAIT;
      endcase
    end
  end
endmodule
