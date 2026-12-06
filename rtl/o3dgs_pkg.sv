// open-3dgs-core : shared types and constants
// SPDX-License-Identifier: MIT
package o3dgs_pkg;

  // ---- stream beat (host -> core), see python/o3dgs/stream.py -------------
  localparam int BEAT_W   = 256;
  localparam int MEAN_W   = 24;   // signed Q15.8, tile-relative
  localparam int MEAN_FB  = 8;
  localparam int CONIC_W  = 16;   // signed mantissa
  localparam int EXP_W    = 6;    // shared conic exponent
  localparam int P        = 16;   // fraction bits: opacity, exp, alpha, T
  localparam int COL_W    = 14;   // unsigned Q3.11
  localparam int COL_FB   = 11;
  localparam int SIGMA_FB = 12;
  localparam int ACC_W    = 32;   // per-channel colour accumulator, Q.(P+COL_FB)
  localparam int T_W      = P + 1;

  // derived constants (must match python/o3dgs/fixed.py)
  localparam logic [15:0] LOG2E_Q15 = 16'd47274;      // round(log2(e) * 2^15)
  localparam logic [16:0] ALPHA_MAX = 17'd65470;      // floor(0.999 * 2^16)
  localparam logic [16:0] T_EPS     = 17'd6;          // floor(1e-4 * 2^16)
  localparam logic [16:0] T_ONE     = 17'd65536;
  localparam int          SIGMA_MAX = 8 << SIGMA_FB;  // exp(-8) < 1/255

  typedef struct packed {
    logic [15:0]               mask;   // 4x4 sub-tile overlap mask
    logic [COL_W-1:0]          b;
    logic [COL_W-1:0]          g;
    logic [COL_W-1:0]          r;
    logic [P-1:0]              opac;
    logic [EXP_W-1:0]          e;
    logic signed [CONIC_W-1:0] mc;
    logic signed [CONIC_W-1:0] mb;
    logic signed [CONIC_W-1:0] ma;
    logic signed [MEAN_W-1:0]  my;
    logic signed [MEAN_W-1:0]  mx;
  } rec_t;                              // 176 bits = beat[207:32]

  localparam int REC_W = 176;           // == $bits(rec_t), checked in o3dgs_top

  // beat field positions
  localparam int B_KEY_LO  = 0;
  localparam int B_REC_LO  = 32;
  localparam int B_TILE_LO = 208;
  localparam int B_SEGLAST = 224;
  localparam int B_TILELAST= 225;
  localparam int B_EMPTY   = 226;

endpackage
