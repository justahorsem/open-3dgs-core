// open-3dgs-core : one segment buffer (record RAM + two key/index RAMs)
// SPDX-License-Identifier: MIT
//
// rec: one write + two registered read ports.  ka/kb: true dual port, each
// port read + write (the sorter scatters two elements per cycle; the two raster
// lanes read through one port each).  Writers and readers of a bank never
// overlap in time: a bank is either being loaded/sorted or rasterised.
// The sorter never writes the same address on both ports in one cycle.
//   rec   : written by the loader, read by the raster lanes (indexed by arrival slot)
//   ka/kb : {key, slot} arrays, ping-ponged by the radix sorter, read by the lanes
module o3dgs_bank #(
  parameter int CAP  = 2048,
  parameter int KW   = 24,                // stored key bits
  parameter int AW   = $clog2(CAP),
  parameter int KIW  = KW + AW
) (
  input  logic                   clk,
  // record RAM
  input  logic                   rec_we,
  input  logic [AW-1:0]          rec_wa,
  input  o3dgs_pkg::rec_t        rec_wd,
  input  logic [AW-1:0]          rec_ra,
  output o3dgs_pkg::rec_t        rec_rd,
  input  logic [AW-1:0]          rec_ra2,
  output o3dgs_pkg::rec_t        rec_rd2,
  // key/index RAM A
  input  logic                   ka_we,
  input  logic [AW-1:0]          ka_wa,
  input  logic [KIW-1:0]         ka_wd,
  input  logic [AW-1:0]          ka_ra,
  output logic [KIW-1:0]         ka_rd,
  input  logic [AW-1:0]          ka_ra2,
  output logic [KIW-1:0]         ka_rd2,
  input  logic                   ka_we2,
  input  logic [AW-1:0]          ka_wa2,
  input  logic [KIW-1:0]         ka_wd2,
  // key/index RAM B
  input  logic                   kb_we,
  input  logic [AW-1:0]          kb_wa,
  input  logic [KIW-1:0]         kb_wd,
  input  logic [AW-1:0]          kb_ra,
  output logic [KIW-1:0]         kb_rd,
  input  logic [AW-1:0]          kb_ra2,
  output logic [KIW-1:0]         kb_rd2,
  input  logic                   kb_we2,
  input  logic [AW-1:0]          kb_wa2,
  input  logic [KIW-1:0]         kb_wd2
);
  import o3dgs_pkg::*;
  rec_t           rec_mem [CAP];
  logic [KIW-1:0] ka_mem  [CAP];
  logic [KIW-1:0] kb_mem  [CAP];

  always_ff @(posedge clk) begin
    if (rec_we) rec_mem[rec_wa] <= rec_wd;
    rec_rd  <= rec_mem[rec_ra];
    rec_rd2 <= rec_mem[rec_ra2];
    if (ka_we)  ka_mem[ka_wa]  <= ka_wd;
    if (ka_we2) ka_mem[ka_wa2] <= ka_wd2;
    ka_rd  <= ka_mem[ka_ra];
    ka_rd2 <= ka_mem[ka_ra2];
    if (kb_we)  kb_mem[kb_wa]  <= kb_wd;
    if (kb_we2) kb_mem[kb_wa2] <= kb_wd2;
    kb_rd  <= kb_mem[kb_ra];
    kb_rd2 <= kb_mem[kb_ra2];
  end
endmodule
