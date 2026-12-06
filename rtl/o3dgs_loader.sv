// open-3dgs-core : stream loader
// SPDX-License-Identifier: MIT
//
// Writes one segment (<= CAP Gaussians of one tile) into a free bank and builds
// the per-pass digit histograms on the fly.  When the segment is complete it
// waits until the sorter takes it (histograms are handed over in one cycle),
// then moves on to the next bank, so loading overlaps sorting and rasterising.
module o3dgs_loader #(
  parameter int CAP      = 2048,
  parameter int KEY_BITS = 24,
  parameter int AW       = $clog2(CAP),
  parameter int KIW      = KEY_BITS + AW,
  parameter int PASSES   = KEY_BITS / 8
) (
  input  logic                          clk,
  input  logic                          rst_n,
  input  logic                          s_valid,
  output logic                          s_ready,
  input  logic [o3dgs_pkg::BEAT_W-1:0]  s_data,
  input  logic                          bank_free,      // bank[lb] is FREE
  output logic                          rec_we,
  output logic [AW-1:0]                 rec_wa,
  output o3dgs_pkg::rec_t               rec_wd,
  output logic                          ka_we,
  output logic [AW-1:0]                 ka_wa,
  output logic [KIW-1:0]                ka_wd,
  // hand-over to the sorter
  output logic                          seg_ready,      // complete segment waiting
  input  logic                          seg_take,       // sorter takes it this cycle
  output logic [AW:0]                   seg_n,
  output logic [15:0]                   seg_tile,
  output logic                          seg_tile_last,
  output logic [PASSES*256*(AW+1)-1:0]  seg_hist,
  output logic                          busy,
  output logic                          overflow
);
  import o3dgs_pkg::*;
  initial assert (KEY_BITS % 8 == 0 && KEY_BITS >= 8 && KEY_BITS <= 32);

  logic [AW:0] n;
  logic        loading;          // accepting beats for the current segment

  wire fire   = s_valid && s_ready;
  wire empty  = s_data[B_EMPTY];
  wire seglst = s_data[B_SEGLAST];
  wire [KEY_BITS-1:0] key_in = s_data[B_KEY_LO + 32 - 1 -: KEY_BITS];

  assign s_ready = loading && bank_free;
  assign busy    = loading ? (n != 0) : 1'b1;

  assign rec_we = fire && !empty;
  assign rec_wa = n[AW-1:0];
  assign rec_wd = rec_t'(s_data[B_REC_LO +: REC_W]);
  assign ka_we  = fire && !empty;
  assign ka_wa  = n[AW-1:0];
  assign ka_wd  = {key_in, n[AW-1:0]};
  assign seg_ready = !loading;
  assign seg_n     = n;

  // histograms: one always block per bucket (no array loops)
  wire ld_inc = fire && !empty;
  for (genvar gp = 0; gp < PASSES; gp++) begin : g_hp
    for (genvar gb = 0; gb < 256; gb++) begin : g_hb
      localparam int I = gp * 256 + gb;
      always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)        seg_hist[I*(AW+1) +: AW+1] <= '0;
        else if (seg_take) seg_hist[I*(AW+1) +: AW+1] <= '0;
        else if (ld_inc && key_in[8*gp +: 8] == 8'(gb))
          seg_hist[I*(AW+1) +: AW+1] <= seg_hist[I*(AW+1) +: AW+1] + 1'b1;
      end
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      n <= '0; loading <= 1'b1; seg_tile <= '0; seg_tile_last <= 1'b0; overflow <= 1'b0;
    end else begin
      if (fire) begin
        seg_tile      <= s_data[B_TILE_LO +: 16];
        seg_tile_last <= s_data[B_TILELAST];
        if (!empty) n <= n + 1'b1;
        if (!empty && n == (AW+1)'(CAP - 1) && !seglst) overflow <= 1'b1;
        if (seglst) loading <= 1'b0;
      end
      if (seg_take) begin
        loading <= 1'b1;
        n <= '0;
      end
    end
  end
endmodule
