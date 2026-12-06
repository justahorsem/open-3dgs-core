// open-3dgs-core : one pixel processing element
// SPDX-License-Identifier: MIT
//
// PE (PX,PY) owns pixel (4*sx+PX, 4*sy+PY) of every 4x4 sub-tile s = 4*sy+sx of
// the current 16x16 tile.  Each cycle it accepts one (Gaussian, sub-tile) pair
// (II = 1).  Feed-forward evaluation, then a single-cycle transmittance loop,
// then colour accumulation:
//   e1  dx, dy = pixel centre - mean (Q.8)
//   e2  dx^2, dx*dy, dy^2
//   e3  mA dx^2, mB dx dy, mC dy^2
//   e4  q = sum
//   e5  sigma = round(q * 2^-(E+4)) in Q.12, sign / range flags
//   e6  t = sigma * log2(e)
//   e7  e = 2^-frac(t) (257-entry LUT, linear interpolation) >> int(t)
//   e8  alpha = min(round(opac * e), 0.999), alpha >= 1/255 test
//   b9  T loop: read T/done of sub-tile s, T' = round(T (1 - alpha)), vis = round(alpha T)
//   a10 vis * colour
//   a11 colour accumulators += product
// The only same-cycle feedback is the 17x17 T update (b9) and the 32-bit adds (a11).
// Bit-exact with python/o3dgs/fixed.py (render_golden).
module o3dgs_pe #(
  parameter int PX = 0,
  parameter int PY = 0,
  parameter int TSKIP = 0,
  parameter int LANES = 1           // 2: this PE only sees 8 checkerboard sub-tiles
) (
  input  logic                     clk,
  // stage-0 inputs (common to all PEs)
  input  logic                     v0,
  input  logic [3:0]               s0,
  input  o3dgs_pkg::rec_t          r0,
  // sub-tile freeze handshake (blend stage b9)
  output logic                     low_now,    // this pixel done/low before update
  output logic                     low_next,   // ... after the update of this cycle
  input  logic                     frozen,     // AND of low_now over all PEs
  output logic                     blend_upd,  // state updated this cycle (perf)
  output logic                     vb_o,       // pair at blend stage
  output logic [3:0]               sb_o,
  output logic                     vlast_o,    // pair past the last stage
  // state control / readout
  input  logic                     clr,
  input  logic [3:0]               rd_s,
  output logic [23:0]              rd_rgb
);
  import o3dgs_pkg::*;
  `include "exp2_lut.svh"

  localparam int NS = 11;
  // control pipeline: valid / sub-tile / record, index = stage number
  logic       v [1:NS];
  logic [3:0] s [1:NS];
  rec_t       r [1:8];
  logic [COL_W-1:0] cr9, cg9, cb9;

  logic signed [24:0] dx1, dy1;
  logic signed [49:0] dxx2, dxy2, dyy2;
  logic signed [63:0] p3a, p3b, p3c;
  logic signed [63:0] q4;
  logic               neg5, big5;
  logic [14:0]        sig5;
  logic               neg6, big6;
  logic [15:0]        t6;
  logic               ok7;
  logic [16:0]        ex7;
  logic               ok8;
  logic [16:0]        a8;

  // e1 -- pixel centre (x+0.5)*256 = (2x+1)*128
  wire [3:0] x0 = {s0[1:0], 2'(PX)};
  wire [3:0] y0 = {s0[3:2], 2'(PY)};
  wire signed [24:0] pxq = $signed({13'd0, x0, 1'b1, 7'd0});
  wire signed [24:0] pyq = $signed({13'd0, y0, 1'b1, 7'd0});

  // e5 helpers
  wire [6:0]          sh4  = {1'b0, r[4].e} + 7'd4;                // E + 2*MEAN_FB - SIGMA_FB
  wire signed [63:0]  rnd4 = 64'sd1 <<< (sh4 - 7'd1);
  wire signed [63:0]  sig4 = (q4 + rnd4) >>> sh4;

  // e6 helpers
  wire [30:0] tprod5 = sig5 * LOG2E_Q15 + 31'd16384;

  // e7 helpers
  wire [3:0]  k6   = t6[15:12];
  wire [7:0]  idx6 = t6[11:4];
  wire [3:0]  fr6  = t6[3:0];
  wire [16:0] l0   = exp2_lut({1'b0, idx6});
  wire [16:0] l1   = exp2_lut({1'b0, idx6} + 9'd1);
  wire [21:0] mix6 = l0 * (5'd16 - {1'b0, fr6}) + l1 * fr6 + 22'd8;
  wire [16:0] e6   = 17'(mix6 >> 4);

  // e8 helpers
  wire [32:0] ap7   = r[7].opac * ex7 + 33'd32768;
  wire [16:0] ar7   = 17'(ap7 >> 16);
  wire [16:0] amin7 = (ar7 > ALPHA_MAX) ? ALPHA_MAX : ar7;

  always_ff @(posedge clk) begin
    v[1] <= v0;
    s[1] <= s0;
    r[1] <= r0;
    for (int i = 2; i <= NS; i++) begin v[i] <= v[i-1]; s[i] <= s[i-1]; end
    for (int i = 2; i <= 8; i++) r[i] <= r[i-1];
    // e1
    dx1 <= pxq - 25'(r0.mx);
    dy1 <= pyq - 25'(r0.my);
    // e2
    dxx2 <= dx1 * dx1;
    dxy2 <= dx1 * dy1;
    dyy2 <= dy1 * dy1;
    // e3
    p3a <= 64'(r[2].ma) * 64'(dxx2);
    p3b <= 64'(r[2].mb) * 64'(dxy2);
    p3c <= 64'(r[2].mc) * 64'(dyy2);
    // e4
    q4 <= p3a + p3b + p3c;
    // e5
    neg5 <= q4[63];
    big5 <= (sig4 >= 64'(SIGMA_MAX));
    sig5 <= sig4[14:0];
    // e6
    neg6 <= neg5;
    big6 <= big5;
    t6   <= tprod5[30:15];
    // e7
    ok7  <= !neg6 && !big6;
    ex7  <= e6 >> k6;                          // k6 <= 11
    // e8
    ok8  <= ok7 && ((amin7 * 8'd255) >= 25'(T_ONE));
    a8   <= amin7;
  end

  // ---------------- per-sub-tile pixel state ----------------
  localparam int NSUB = 16 / LANES;
  localparam int SW   = $clog2(NSUB);
  // lane-local state index: with 2 lanes each lane owns a checkerboard half and
  // s >> 1 enumerates that half without collisions
  function automatic logic [SW-1:0] sidx(input logic [3:0] st);
    sidx = (LANES == 2) ? SW'(st >> 1) : SW'(st);
  endfunction
  logic [T_W-1:0]   tm [NSUB];
  logic             dm [NSUB];
  logic [ACC_W-1:0] ar [NSUB], ag [NSUB], ab [NSUB];

  // b9: transmittance loop (operands are the stage-8 registers)
  wire [T_W-1:0] tcur = tm[sidx(s[8])];
  wire           dcur = dm[sidx(s[8])];
  wire [33:0] ntp  = tcur * (T_ONE - a8) + 34'd32768;
  wire [16:0] nt   = 17'(ntp >> 16);
  wire [33:0] vsp  = tcur * a8 + 34'd32768;
  wire        act  = v[8] && ok8 && !dcur && !frozen;
  wire        fin  = act && (nt <= T_EPS);
  wire        upd  = act && !fin;

  assign low_now   = dcur || (tcur < 17'(TSKIP));
  assign low_next  = (dcur || fin) || ((upd ? nt : tcur) < 17'(TSKIP));
  assign blend_upd = upd;
  assign vb_o      = v[8];
  assign sb_o      = s[8];
  assign vlast_o   = v[NS];

  // registered blend outputs
  logic        u9;
  logic [15:0] vis9;
  logic        u10;
  logic [29:0] pr10, pg10, pb10;

  always_ff @(posedge clk) begin
    u9   <= upd;
    vis9 <= 16'(vsp >> 16);
    cr9  <= r[8].r; cg9 <= r[8].g; cb9 <= r[8].b;
    // a10
    u10  <= u9;
    pr10 <= vis9 * cr9;
    pg10 <= vis9 * cg9;
    pb10 <= vis9 * cb9;
  end

  always_ff @(posedge clk) begin
    if (clr) begin
      for (int i = 0; i < NSUB; i++) begin
        tm[i] <= T_ONE; dm[i] <= 1'b0; ar[i] <= '0; ag[i] <= '0; ab[i] <= '0;
      end
    end else begin
      if (fin) dm[sidx(s[8])] <= 1'b1;
      if (upd) tm[sidx(s[8])] <= nt;
      // a11: s[10] is the sub-tile of the pair blended two cycles earlier
      if (u10) begin
        ar[sidx(s[10])] <= ar[sidx(s[10])] + 32'(pr10);
        ag[sidx(s[10])] <= ag[sidx(s[10])] + 32'(pg10);
        ab[sidx(s[10])] <= ab[sidx(s[10])] + 32'(pb10);
      end
    end
  end

  // ---------------- readout: Q.27 -> 8 bit ----------------
  function automatic logic [7:0] to8(input logic [ACC_W-1:0] a);
    logic [40:0] m;
    m = a * 9'd255 + 41'(1 << (P + COL_FB - 1));
    m = m >> (P + COL_FB);
    to8 = (m > 41'd255) ? 8'd255 : m[7:0];
  endfunction
  assign rd_rgb = {to8(ab[sidx(rd_s)]), to8(ag[sidx(rd_s)]), to8(ar[sidx(rd_s)])};
endmodule
