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
  // Xilinx true-dual-port BRAM template: one address per port, one process per
  // port.  A port either writes or reads in a given cycle (never both: loader /
  // sorter writes and raster reads of a bank never overlap, and the sorter only
  // reads its source RAM and only writes its destination RAM), so the read
  // address is used unless that port writes.
  (* ram_style = "block" *) rec_t           rec_mem [CAP];
  (* ram_style = "block" *) logic [KIW-1:0] ka_mem  [CAP];
  (* ram_style = "block" *) logic [KIW-1:0] kb_mem  [CAP];

  wire [AW-1:0] rec_a1 = rec_we ? rec_wa : rec_ra;
  wire [AW-1:0] ka_a1  = ka_we  ? ka_wa  : ka_ra;
  wire [AW-1:0] ka_a2  = ka_we2 ? ka_wa2 : ka_ra2;
  wire [AW-1:0] kb_a1  = kb_we  ? kb_wa  : kb_ra;
  wire [AW-1:0] kb_a2  = kb_we2 ? kb_wa2 : kb_ra2;

  /* verilator lint_off MULTIDRIVEN */
  always @(posedge clk) begin
    if (rec_we) rec_mem[rec_a1] <= rec_wd;
    rec_rd <= rec_mem[rec_a1];
  end
  always @(posedge clk) begin
    rec_rd2 <= rec_mem[rec_ra2];
  end
  always @(posedge clk) begin
    if (ka_we) ka_mem[ka_a1] <= ka_wd;
    ka_rd <= ka_mem[ka_a1];
  end
  always @(posedge clk) begin
    if (ka_we2) ka_mem[ka_a2] <= ka_wd2;
    ka_rd2 <= ka_mem[ka_a2];
  end
  always @(posedge clk) begin
    if (kb_we) kb_mem[kb_a1] <= kb_wd;
    kb_rd <= kb_mem[kb_a1];
  end
  always @(posedge clk) begin
    if (kb_we2) kb_mem[kb_a2] <= kb_wd2;
    kb_rd2 <= kb_mem[kb_a2];
  end
  /* verilator lint_on MULTIDRIVEN */
endmodule
