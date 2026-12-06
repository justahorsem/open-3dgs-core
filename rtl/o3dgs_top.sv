// open-3dgs-core : top level
// SPDX-License-Identifier: MIT
//
//   s_* (256-bit Gaussian beats) -> loader -> sorter -> raster -> m_* (4x4 sub-tile beats)
//
// Three segment banks rotate round-robin through FREE -> LOADED -> SORTED -> FREE,
// so loading segment k+2, sorting segment k+1 and rasterising segment k overlap.
//
// Parameters
//   CAP      segment buffer depth (Gaussians per sorted segment)
//   KEY_BITS depth-key bits used by the sorter (8/16/24/32; passes = KEY_BITS/8)
//   TSKIP    relaxed sub-tile freeze threshold in Q0.16 (0 = exact gsplat semantics)
//   LANES    1: one 4x4-PE raster lane; 2: two lanes, each owning a checkerboard half
//            of the 16 sub-tiles (both read the same sorted bank through its 2nd port)
module o3dgs_top #(
  parameter int CAP      = 2048,
  parameter int KEY_BITS = 24,
  parameter int TSKIP    = 0,
  parameter int LANES    = 2
) (
  input  logic                          clk,
  input  logic                          rst_n,
  input  logic                          s_valid,
  output logic                          s_ready,
  input  logic [o3dgs_pkg::BEAT_W-1:0]  s_data,
  output logic                          m_valid,
  input  logic                          m_ready,
  output logic [15:0]                   m_tile,
  output logic [3:0]                    m_sub,
  output logic [16*24-1:0]              m_pix,
  input  logic [3*o3dgs_pkg::COL_W-1:0]  bg,       // background {b, g, r}, Q3.11; 0 = black
  output logic                          overflow,
  // performance counters
  output logic [63:0]       pc_cycles,
  output logic [63:0]       pc_front_busy,   // loader or sorter active
  output logic [63:0]       pc_sort_busy,    // sorter active
  output logic [63:0]       pc_raster_busy,
  output logic [63:0]       pc_in_stall,     // input valid but not accepted
  output logic [63:0]       pc_raster_starve,// raster idle waiting for a sorted segment
  output logic [63:0]       pc_records,
  output logic [63:0]       pc_issue,
  output logic [63:0]       pc_bubble,
  output logic [63:0]       pc_culled,
  output logic [63:0]       pc_frozen_skip,
  output logic [63:0]       pc_frozen_late,
  output logic [63:0]       pc_blends,
  output logic [63:0]       pc_dropped,
  output logic [63:0]       pc_segments
);
  import o3dgs_pkg::*;
  localparam int NB     = 3;
  localparam int AW     = $clog2(CAP);
  localparam int KIW    = KEY_BITS + AW;
  localparam int PASSES = KEY_BITS / 8;
  localparam bit FINAL_IN_B = (PASSES % 2) == 1;
`ifdef VERILATOR
  initial assert ($bits(rec_t) == REC_W) else $fatal(1, "REC_W mismatch");
`endif

  initial assert (LANES == 1 || LANES == 2);
  typedef enum logic [1:0] {B_FREE, B_LOADED, B_SORTED} bst_t;
  bst_t        bst [NB];
  logic [1:0]  cons [NB];             // per-lane "segment consumed" flags
  logic [AW:0] mn  [NB];
  logic [15:0] mt  [NB];
  logic        ml  [NB];
  logic [1:0]  lb, sb;                // loader / sorter bank pointers
  logic [1:0]  rb [2];                // per-lane raster bank pointers
  logic [AW:0] s_n;  logic [15:0] s_t;  logic s_l;   // meta of the segment being sorted

  function automatic logic [1:0] nxt(input logic [1:0] i);
    nxt = (i == 2'(NB - 1)) ? 2'd0 : i + 2'd1;
  endfunction

  // loader
  logic                         l_rec_we, l_ka_we, l_ready, l_tile_last, l_busy;
  logic [AW-1:0]                l_rec_wa, l_ka_wa;
  rec_t                         l_rec_wd;
  logic [KIW-1:0]               l_ka_wd;
  logic [AW:0]                  l_n;
  logic [15:0]                  l_tile;
  logic [PASSES*256*(AW+1)-1:0] l_hist;
  // sorter
  logic                         s_take, s_active, s_done, s_ka_we, s_kb_we, s_ka_we2, s_kb_we2;
  logic [AW-1:0]                s_ka_wa, s_kb_wa, s_ka_ra, s_kb_ra, s_ka_wa2, s_kb_wa2, s_ka_ra2, s_kb_ra2;
  logic [KIW-1:0]               s_ka_wd, s_kb_wd, s_ka_rd, s_kb_rd, s_ka_wd2, s_kb_wd2, s_ka_rd2, s_kb_rd2;
  // raster lanes
  logic [AW-1:0]                r_ka_ra [2], r_kb_ra [2], r_rec_ra [2];
  logic [KIW-1:0]               r_ka_rd [2], r_kb_rd [2];
  rec_t                         r_rec_rd [2];
  logic [1:0]                   rel, r_busy, r_valid, l_mvalid, l_mready;
  logic [15:0]                  l_mtile [2];
  logic [3:0]                   l_msub [2];
  logic [16*24-1:0]             l_mpix [2];
  logic [63:0] lp_records [2], lp_issue [2], lp_bubble [2], lp_culled [2], lp_fskip [2],
               lp_flate [2], lp_blends [2], lp_dropped [2];
  // banks
  rec_t                         b_rec_rd [NB], b_rec_rd2 [NB];
  logic [KIW-1:0]               b_ka_rd [NB], b_kb_rd [NB], b_ka_rd2 [NB], b_kb_rd2 [NB];
  if (LANES == 1) begin : g_tie
    assign r_ka_ra[1] = '0; assign r_kb_ra[1] = '0; assign r_rec_ra[1] = '0;
  end

  for (genvar i = 0; i < NB; i++) begin : g_bank
    wire is_l = (lb == 2'(i)) && (bst[i] == B_FREE);
    wire is_s = (sb == 2'(i)) && s_active;
    wire lw   = is_l && l_ka_we;
    o3dgs_bank #(.CAP(CAP), .KW(KEY_BITS)) u_bank (
      .clk,
      .rec_we(is_l && l_rec_we), .rec_wa(l_rec_wa), .rec_wd(l_rec_wd),
      .rec_ra(r_rec_ra[0]), .rec_rd(b_rec_rd[i]), .rec_ra2(r_rec_ra[1]), .rec_rd2(b_rec_rd2[i]),
      .ka_we(lw || (is_s && s_ka_we)), .ka_wa(lw ? l_ka_wa : s_ka_wa), .ka_wd(lw ? l_ka_wd : s_ka_wd),
      .ka_ra(is_s ? s_ka_ra : r_ka_ra[0]), .ka_rd(b_ka_rd[i]),
      .ka_ra2(is_s ? s_ka_ra2 : r_ka_ra[1]), .ka_rd2(b_ka_rd2[i]),
      .ka_we2(is_s && s_ka_we2), .ka_wa2(s_ka_wa2), .ka_wd2(s_ka_wd2),
      .kb_we(is_s && s_kb_we), .kb_wa(s_kb_wa), .kb_wd(s_kb_wd),
      .kb_ra(is_s ? s_kb_ra : r_kb_ra[0]), .kb_rd(b_kb_rd[i]),
      .kb_ra2(is_s ? s_kb_ra2 : r_kb_ra[1]), .kb_rd2(b_kb_rd2[i]),
      .kb_we2(is_s && s_kb_we2), .kb_wa2(s_kb_wa2), .kb_wd2(s_kb_wd2));
  end

  assign s_ka_rd     = b_ka_rd[sb];
  assign s_kb_rd     = b_kb_rd[sb];
  assign s_ka_rd2    = b_ka_rd2[sb];
  assign s_kb_rd2    = b_kb_rd2[sb];
  assign r_ka_rd[0]  = b_ka_rd[rb[0]];
  assign r_kb_rd[0]  = b_kb_rd[rb[0]];
  assign r_rec_rd[0] = b_rec_rd[rb[0]];
  assign r_ka_rd[1]  = b_ka_rd2[rb[1]];
  assign r_kb_rd[1]  = b_kb_rd2[rb[1]];
  assign r_rec_rd[1] = b_rec_rd2[rb[1]];

  o3dgs_loader #(.CAP(CAP), .KEY_BITS(KEY_BITS)) u_loader (
    .clk, .rst_n, .s_valid, .s_ready, .s_data, .bank_free(bst[lb] == B_FREE),
    .rec_we(l_rec_we), .rec_wa(l_rec_wa), .rec_wd(l_rec_wd),
    .ka_we(l_ka_we), .ka_wa(l_ka_wa), .ka_wd(l_ka_wd),
    .seg_ready(l_ready), .seg_take(s_take), .seg_n(l_n), .seg_tile(l_tile),
    .seg_tile_last(l_tile_last), .seg_hist(l_hist), .busy(l_busy), .overflow);

  o3dgs_sorter #(.CAP(CAP), .KEY_BITS(KEY_BITS)) u_sorter (
    .clk, .rst_n, .seg_ready(l_ready), .seg_take(s_take), .in_n(l_n), .in_hist(l_hist),
    .ka_we(s_ka_we), .ka_wa(s_ka_wa), .ka_wd(s_ka_wd), .ka_ra(s_ka_ra), .ka_rd(s_ka_rd),
    .kb_we(s_kb_we), .kb_wa(s_kb_wa), .kb_wd(s_kb_wd), .kb_ra(s_kb_ra), .kb_rd(s_kb_rd),
    .ka_we2(s_ka_we2), .ka_wa2(s_ka_wa2), .ka_wd2(s_ka_wd2), .ka_ra2(s_ka_ra2), .ka_rd2(s_ka_rd2),
    .kb_we2(s_kb_we2), .kb_wa2(s_kb_wa2), .kb_wd2(s_kb_wd2), .kb_ra2(s_kb_ra2), .kb_rd2(s_kb_rd2),
    .active(s_active), .done(s_done));

  for (genvar l = 0; l < 2; l++) begin : g_lane
    if (l < LANES) begin : g_on
      assign r_valid[l] = (bst[rb[l]] == B_SORTED) && !cons[rb[l]][l];
      o3dgs_raster #(.CAP(CAP), .KEY_BITS(KEY_BITS), .TSKIP(TSKIP), .LANES(LANES), .LANE_ID(l)) u_raster (
        .clk, .rst_n,
        .seg_valid(r_valid[l]), .seg_n(mn[rb[l]]), .seg_tile(mt[rb[l]]), .seg_tile_last(ml[rb[l]]),
        .seg_in_b(FINAL_IN_B), .seg_release(rel[l]),
        .ka_ra(r_ka_ra[l]), .ka_rd(r_ka_rd[l]), .kb_ra(r_kb_ra[l]), .kb_rd(r_kb_rd[l]),
        .rec_ra(r_rec_ra[l]), .rec_rd(r_rec_rd[l]),
        .m_valid(l_mvalid[l]), .m_ready(l_mready[l]), .m_tile(l_mtile[l]), .m_sub(l_msub[l]),
        .m_pix(l_mpix[l]), .bg, .busy(r_busy[l]),
        .pc_records(lp_records[l]), .pc_issue(lp_issue[l]), .pc_bubble(lp_bubble[l]),
        .pc_culled(lp_culled[l]), .pc_frozen_skip(lp_fskip[l]), .pc_frozen_late(lp_flate[l]),
        .pc_blends(lp_blends[l]), .pc_dropped(lp_dropped[l]));
    end else begin : g_off
      assign r_valid[l] = 1'b0; assign rel[l] = 1'b0; assign r_busy[l] = 1'b0;
      assign l_mvalid[l] = 1'b0; assign l_mtile[l] = '0; assign l_msub[l] = '0; assign l_mpix[l] = '0;
      assign lp_records[l] = '0; assign lp_issue[l] = '0; assign lp_bubble[l] = '0;
      assign lp_culled[l] = '0; assign lp_fskip[l] = '0; assign lp_flate[l] = '0;
      assign lp_blends[l] = '0; assign lp_dropped[l] = '0;
    end
  end

  // output arbiter (round robin between lanes)
  logic prio;
  wire  osel = l_mvalid[1] && (!l_mvalid[0] || prio);
  assign m_valid     = l_mvalid[0] || l_mvalid[1];
  assign m_tile      = l_mtile[osel];
  assign m_sub       = l_msub[osel];
  assign m_pix       = l_mpix[osel];
  assign l_mready[0] = m_ready && !osel;
  assign l_mready[1] = m_ready && osel;

  assign pc_records     = lp_records[0] + lp_records[1];
  assign pc_issue       = lp_issue[0] + lp_issue[1];
  assign pc_bubble      = lp_bubble[0] + lp_bubble[1];
  assign pc_culled      = lp_culled[0] + lp_culled[1];
  assign pc_frozen_skip = lp_fskip[0] + lp_fskip[1];
  assign pc_frozen_late = lp_flate[0] + lp_flate[1];
  assign pc_blends      = lp_blends[0] + lp_blends[1];
  assign pc_dropped     = lp_dropped[0] + lp_dropped[1];
  wire [1:0] lane_on = (LANES == 2) ? 2'b11 : 2'b01;
  logic [1:0] cons_nx [NB];           // consumed flags including this cycle's releases
  always_comb begin
    for (int i = 0; i < NB; i++) begin
      cons_nx[i] = cons[i];
      for (int l = 0; l < 2; l++) if (rel[l] && rb[l] == 2'(i)) cons_nx[i][l] = 1'b1;
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (int i = 0; i < NB; i++) begin bst[i] <= B_FREE; cons[i] <= 2'b00; end
      lb <= '0; sb <= '0; rb[0] <= '0; rb[1] <= '0; s_n <= '0; s_t <= '0; s_l <= 1'b0; prio <= 1'b0;
      pc_cycles <= '0; pc_front_busy <= '0; pc_sort_busy <= '0; pc_raster_busy <= '0;
      pc_in_stall <= '0; pc_raster_starve <= '0; pc_segments <= '0;
    end else begin
      if (s_take) begin                       // loader -> sorter hand-over
        bst[lb] <= B_LOADED;
        lb <= nxt(lb);
        s_n <= l_n; s_t <= l_tile; s_l <= l_tile_last;
        pc_segments <= pc_segments + 1;
      end
      if (s_done) begin                       // sorter -> raster
        bst[sb] <= B_SORTED;
        mn[sb] <= s_n; mt[sb] <= s_t; ml[sb] <= s_l;
        sb <= nxt(sb);
      end
      // raster lanes -> free (a bank is freed once every lane has consumed it)
      for (int i = 0; i < NB; i++) begin
        if ((cons_nx[i] & lane_on) == lane_on) begin bst[i] <= B_FREE; cons[i] <= 2'b00; end
        else cons[i] <= cons_nx[i];
      end
      for (int l = 0; l < 2; l++) if (rel[l]) rb[l] <= nxt(rb[l]);
      if (m_valid && m_ready) prio <= !osel;
      pc_cycles <= pc_cycles + 1;
      if (l_busy || s_active) pc_front_busy <= pc_front_busy + 1;
      if (s_active) pc_sort_busy <= pc_sort_busy + 1;
      if (|r_busy) pc_raster_busy <= pc_raster_busy + 1;
      if (s_valid && !s_ready) pc_in_stall <= pc_in_stall + 1;
      if (!r_busy[0] && !r_valid[0]) pc_raster_starve <= pc_raster_starve + 1;
    end
  end
endmodule
