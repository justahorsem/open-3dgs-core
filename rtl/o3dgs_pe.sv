// open-3dgs-core : one pixel processing element
// SPDX-License-Identifier: MIT
//
// PE (PX,PY) owns pixel (4*sx+PX, 4*sy+PY) of every 4x4 sub-tile s = 4*sy+sx of
// the current 16x16 tile.  Each cycle it accepts one (Gaussian, sub-tile) pair
// (II = 1).  Deeply pipelined feed-forward evaluation (every multiplier gets an
// M and a P register so it maps onto pipelined DSP48E2s), then a single-cycle
// transmittance loop, then colour accumulation.
//
//   e1      dx, dy = pixel centre - mean (Q.8)
//   e2,e3   dx^2, dx*dy, dy^2                         (25x25, pipelined)
//   e4,e5   mA dx^2, mB dx dy, mC dy^2                (16x50, pipelined)
//   e6,e7   q = sum (two 64-bit adds)
//   e8      q + rounding constant
//   e9      arithmetic shift by E+4  -> sigma (Q.12)
//   e10     sign / range flags, 15-bit sigma
//   e11,e12 t = sigma * log2(e)
//   e13     exp2 LUT reads
//   e14     linear interpolation
//   e15     >> int(t)
//   e16     opac * e
//   e17     alpha = min(round, 0.999), alpha >= 1/255 test, 1 - alpha
//   B       T loop: T' = round(T (1 - alpha)), early stop, write back   (stage index NB_ST)
//   A1      vis = round(alpha T) * colour
//   A2      colour accumulators += product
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
  // sub-tile freeze (blend stage)
  output logic                     low_next,   // this pixel done/low after this cycle's update
  input  logic                     frozen,     // sub-tile of the blend-stage pair is frozen
  output logic                     blend_upd,  // state updated this cycle (perf)
  output logic                     vb_o,       // pair at blend stage
  output logic [3:0]               sb_o,
  output logic                     vlast_o,    // pair past the last stage
  // state control / readout
  input  logic                     clr,
  input  logic [3:0]               rd_s,
  input  logic [3*o3dgs_pkg::COL_W-1:0] bg,   // background {b, g, r}, Q.COL_FB
  output logic [23:0]              rd_rgb
);
  import o3dgs_pkg::*;
  `include "exp2_lut.svh"

  localparam int NB_ST = 17;            // stage holding alpha; the blend happens on it
  localparam int NS    = NB_ST + 3;     // last stage (accumulate) + 1

  // ---------------- control / operand delay lines ----------------
  logic             v  [1:NS];
  logic [3:0]       s  [1:NS];
  logic signed [CONIC_W-1:0] ma_d [1:3], mb_d [1:3], mc_d [1:3];
  logic [EXP_W-1:0] e_d  [1:7];
  logic [P-1:0]     op_d [1:15];
  logic [COL_W-1:0] cr_d [1:NB_ST], cg_d [1:NB_ST], cb_d [1:NB_ST];

  always_ff @(posedge clk) begin
    v[1] <= v0; s[1] <= s0;
    for (int i = 2; i <= NS; i++) begin v[i] <= v[i-1]; s[i] <= s[i-1]; end
    ma_d[1] <= r0.ma; mb_d[1] <= r0.mb; mc_d[1] <= r0.mc;
    for (int i = 2; i <= 3; i++) begin ma_d[i] <= ma_d[i-1]; mb_d[i] <= mb_d[i-1]; mc_d[i] <= mc_d[i-1]; end
    e_d[1] <= r0.e;
    for (int i = 2; i <= 7; i++) e_d[i] <= e_d[i-1];
    op_d[1] <= r0.opac;
    for (int i = 2; i <= 15; i++) op_d[i] <= op_d[i-1];
    cr_d[1] <= r0.r; cg_d[1] <= r0.g; cb_d[1] <= r0.b;
    for (int i = 2; i <= NB_ST; i++) begin cr_d[i] <= cr_d[i-1]; cg_d[i] <= cg_d[i-1]; cb_d[i] <= cb_d[i-1]; end
  end

  // ---------------- evaluation pipeline ----------------
  wire [3:0] x0 = {s0[1:0], 2'(PX)};
  wire [3:0] y0 = {s0[3:2], 2'(PY)};
  wire signed [24:0] pxq = $signed({13'd0, x0, 1'b1, 7'd0});   // (x+0.5)*256
  wire signed [24:0] pyq = $signed({13'd0, y0, 1'b1, 7'd0});

  logic signed [24:0] dx1, dy1;
  logic signed [49:0] dxx2, dxy2, dyy2, dxx3, dxy3, dyy3;
  logic signed [63:0] pa4, pb4, pc4, pa5, pb5, pc5;
  logic signed [63:0] q6ab, q6c, q7, qr8;
  logic [6:0]         sh8;
  logic               neg8, neg9;
  logic signed [63:0] sig9;
  logic               neg10, big10;
  logic [14:0]        sig10;
  logic               bad11, bad12, bad13, bad14, bad15, bad16;
  logic [30:0]        tp11;
  logic [15:0]        t12;
  logic [16:0]        l0_13, l1_13;
  logic [3:0]         fr13, k13, k14;
  logic [16:0]        e14, ex15;
  logic [32:0]        ap16;
  logic               ok17;
  logic [16:0]        a17, oma17;

  wire signed [63:0] rnd7 = 64'sd1 <<< ({1'b0, e_d[7]} + 7'd3);   // 2^(sh-1), sh = E + 4

  always_ff @(posedge clk) begin
    // e1
    dx1 <= pxq - 25'(r0.mx);
    dy1 <= pyq - 25'(r0.my);
    // e2, e3
    dxx2 <= dx1 * dx1;  dxy2 <= dx1 * dy1;  dyy2 <= dy1 * dy1;
    dxx3 <= dxx2;       dxy3 <= dxy2;       dyy3 <= dyy2;
    // e4, e5
    pa4 <= 64'(ma_d[3]) * 64'(dxx3);
    pb4 <= 64'(mb_d[3]) * 64'(dxy3);
    pc4 <= 64'(mc_d[3]) * 64'(dyy3);
    pa5 <= pa4;  pb5 <= pb4;  pc5 <= pc4;
    // e6, e7
    q6ab <= pa5 + pb5;
    q6c  <= pc5;
    q7   <= q6ab + q6c;
    // e8: rounding constant
    qr8  <= q7 + rnd7;
    sh8  <= {1'b0, e_d[7]} + 7'd4;
    neg8 <= q7[63];
    // e9: shift
    sig9 <= qr8 >>> sh8;
    neg9 <= neg8;
    // e10: flags
    neg10 <= neg9;
    big10 <= (sig9 >= 64'(SIGMA_MAX));
    sig10 <= sig9[14:0];
    // e11, e12: t = sigma * log2(e)
    bad11 <= neg10 || big10;
    tp11  <= sig10 * LOG2E_Q15;
    bad12 <= bad11;
    t12   <= 16'((tp11 + 31'd16384) >> 15);
    // e13: LUT
    bad13 <= bad12;
    l0_13 <= exp2_lut({1'b0, t12[11:4]});
    l1_13 <= exp2_lut({1'b0, t12[11:4]} + 9'd1);
    fr13  <= t12[3:0];
    k13   <= t12[15:12];
    // e14: interpolation
    bad14 <= bad13;
    e14   <= 17'((l0_13 * (5'd16 - {1'b0, fr13}) + l1_13 * fr13 + 22'd8) >> 4);
    k14   <= k13;
    // e15: >> int(t)   (k <= 11)
    bad15 <= bad14;
    ex15  <= e14 >> k14;
    // e16: opac * e
    bad16 <= bad15;
    ap16  <= op_d[15] * ex15 + 33'd32768;
    // e17: alpha
    begin : alpha_blk
      logic [16:0] ar, am;
      ar = 17'(ap16 >> 16);
      am = (ar > ALPHA_MAX) ? ALPHA_MAX : ar;
      a17   <= am;
      oma17 <= T_ONE - am;
      ok17  <= !bad16 && ((am * 8'd255) >= 25'(T_ONE));
    end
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

  // B: transmittance loop (operands are the stage-NB_ST registers)
  wire [3:0]     sB   = s[NB_ST];
  wire [T_W-1:0] tcur = tm[sidx(sB)];
  wire           dcur = dm[sidx(sB)];
  wire [33:0] ntp  = tcur * oma17 + 34'd32768;
  wire [16:0] nt   = 17'(ntp >> 16);
  wire        act  = v[NB_ST] && ok17 && !dcur && !frozen;
  wire        fin  = act && (nt <= T_EPS);
  wire        upd  = act && !fin;

  assign low_next  = (dcur || fin) || ((upd ? nt : tcur) < 17'(TSKIP));
  assign blend_upd = upd;
  assign vb_o      = v[NB_ST];
  assign sb_o      = sB;
  assign vlast_o   = v[NS];

  // A1 / A2: colour accumulation, off the T loop
  logic        u1, u2;
  logic [16:0] t1, a1;
  logic [COL_W-1:0] cr1, cg1, cb1;
  logic [15:0] vis2;
  logic [29:0] pr3, pg3, pb3;
  logic        u3;
  always_ff @(posedge clk) begin
    u1 <= upd; t1 <= tcur; a1 <= a17;
    cr1 <= cr_d[NB_ST]; cg1 <= cg_d[NB_ST]; cb1 <= cb_d[NB_ST];
    u2 <= u1;
    vis2 <= 16'((t1 * a1 + 34'd32768) >> 16);
    u3 <= u2;
    pr3 <= vis2 * cr2;  pg3 <= vis2 * cg2;  pb3 <= vis2 * cb2;
  end
  // colours of stage-1/2 must follow vis: delay them alongside
  logic [COL_W-1:0] cr2, cg2, cb2;
  always_ff @(posedge clk) begin cr2 <= cr1; cg2 <= cg1; cb2 <= cb1; end

  always_ff @(posedge clk) begin
    if (clr) begin
      for (int i = 0; i < NSUB; i++) begin
        tm[i] <= T_ONE; dm[i] <= 1'b0; ar[i] <= '0; ag[i] <= '0; ab[i] <= '0;
      end
    end else begin
      if (fin) dm[sidx(sB)] <= 1'b1;
      if (upd) tm[sidx(sB)] <= nt;
      // A2: s[NB_ST+3] is the sub-tile of the pair blended three cycles earlier
      if (u3) begin
        ar[sidx(s[NB_ST+3])] <= ar[sidx(s[NB_ST+3])] + 32'(pr3);
        ag[sidx(s[NB_ST+3])] <= ag[sidx(s[NB_ST+3])] + 32'(pg3);
        ab[sidx(s[NB_ST+3])] <= ab[sidx(s[NB_ST+3])] + 32'(pb3);
      end
    end
  end

  // ---------------- readout: acc + T*bg (Q.27) -> 8 bit ----------------
  function automatic logic [7:0] to8(input logic [ACC_W-1:0] acc, input logic [T_W-1:0] t,
                                     input logic [COL_W-1:0] bgc);
    logic [42:0] m;
    m = (43'(acc) + 43'(t) * 43'(bgc)) * 43'd255 + 43'(1 << (P + COL_FB - 1));
    m = m >> (P + COL_FB);
    to8 = (m > 43'd255) ? 8'd255 : m[7:0];
  endfunction
  wire [T_W-1:0] tr = tm[sidx(rd_s)];
  assign rd_rgb = {to8(ab[sidx(rd_s)], tr, bg[2*COL_W +: COL_W]),
                   to8(ag[sidx(rd_s)], tr, bg[COL_W +: COL_W]),
                   to8(ar[sidx(rd_s)], tr, bg[0 +: COL_W])};
endmodule
