// open-3dgs-core : on-chip LSD radix sorter (8-bit digits, 2 elements/cycle)
// SPDX-License-Identifier: MIT
//
// Takes a loaded segment (with its histograms) and runs KEY_BITS/8 stable
// counting-sort passes ka -> kb -> ka ...  Per pass:
//   prefix : 65 cycles, 4 buckets per cycle (histogram group fetched into
//            registers one cycle ahead of the adder chain)
//   scatter: ceil(n/2) + 3 cycles; elements i and i+1 are read through the two
//            BRAM ports (with an output register) and written through the two
//            ports of the destination RAM.
//            If both carry the same digit they go to off[d] and off[d]+1, so the
//            sort stays stable: result == stable sort on (key, arrival slot).
module o3dgs_sorter #(
  parameter int CAP      = 2048,
  parameter int KEY_BITS = 24,
  parameter int AW       = $clog2(CAP),
  parameter int KIW      = KEY_BITS + AW,
  parameter int PASSES   = KEY_BITS / 8
) (
  input  logic                          clk,
  input  logic                          rst_n,
  // hand-over from the loader
  input  logic                          seg_ready,
  output logic                          seg_take,
  input  logic [AW:0]                   in_n,
  input  logic [PASSES*256*(AW+1)-1:0]  in_hist,
  // bank ports (bank[sb]); port 1 and port 2 of each RAM
  output logic                          ka_we,  ka_we2,
  output logic [AW-1:0]                 ka_wa,  ka_wa2,
  output logic [KIW-1:0]                ka_wd,  ka_wd2,
  output logic [AW-1:0]                 ka_ra,  ka_ra2,
  input  logic [KIW-1:0]                ka_rd,  ka_rd2,
  output logic                          kb_we,  kb_we2,
  output logic [AW-1:0]                 kb_wa,  kb_wa2,
  output logic [KIW-1:0]                kb_wd,  kb_wd2,
  output logic [AW-1:0]                 kb_ra,  kb_ra2,
  input  logic [KIW-1:0]                kb_rd,  kb_rd2,
  output logic                          active,     // owns bank[sb] ports
  output logic                          done        // one-cycle pulse: bank[sb] sorted
);
  localparam int PW = (PASSES > 1) ? $clog2(PASSES) + 1 : 1;
  typedef enum logic [1:0] {S_IDLE, S_PREFIX, S_SCATTER, S_FIN} st_t;
  st_t st;

  logic [PASSES*256*(AW+1)-1:0] hist;
  logic [AW-1:0] off [256];
  logic [AW:0]   n;
  logic [PW-1:0] pass;
  logic [6:0]    pj;          // prefix fetch group (4 buckets), 0..64
  logic [5:0]    pjd;         // group held in hq
  logic          hv;          // hq valid
  logic [AW:0]   hq [4];
  logic [AW:0]   run;
  logic [AW:0]   rd_i;        // next pair read index (even)
  logic          rd_pend, rd_pend2, rd_q, rd_q2;
  logic [KIW-1:0] e0q, e1q;

  assign seg_take = (st == S_IDLE) && seg_ready;
  assign active   = (st != S_IDLE);
  assign done     = (st == S_FIN);

  wire           src_is_b = pass[0];
  wire [KIW-1:0] e0  = e0q;              // registered BRAM outputs
  wire [KIW-1:0] e1  = e1q;
  wire [7:0]     d0  = e0[AW + 8*pass +: 8];
  wire [7:0]     d1  = e1[AW + 8*pass +: 8];
  wire           w0  = (st == S_SCATTER) && rd_q;
  wire           w1  = (st == S_SCATTER) && rd_q2;
  wire           same = (d0 == d1);
  wire [AW-1:0]  a0  = off[d0];
  wire [AW-1:0]  a1  = same ? off[d1] + 1'b1 : off[d1];

  always_comb begin
    ka_we = 1'b0; ka_wa = a0; ka_wd = e0; ka_we2 = 1'b0; ka_wa2 = a1; ka_wd2 = e1;
    kb_we = 1'b0; kb_wa = a0; kb_wd = e0; kb_we2 = 1'b0; kb_wa2 = a1; kb_wd2 = e1;
    ka_ra = rd_i[AW-1:0];  ka_ra2 = AW'(rd_i + 1'b1);
    kb_ra = rd_i[AW-1:0];  kb_ra2 = AW'(rd_i + 1'b1);
    if (src_is_b) begin ka_we = w0; ka_we2 = w1; end
    else          begin kb_we = w0; kb_we2 = w1; end
  end

  // prefix scan: 4 buckets per cycle from registered histogram groups
  function automatic logic [AW:0] hget(input logic [PW-1:0] p, input logic [7:0] b);
    hget = hist[(int'(p) * 256 + int'(b)) * (AW+1) +: AW+1];
  endfunction
  logic [AW:0] pre [5];        // pre[k] = run + sum of the first k buckets of group pjd
  always_comb begin
    pre[0] = run;
    for (int k = 0; k < 4; k++) pre[k+1] = pre[k] + hq[k];
  end
  always_ff @(posedge clk) begin
    for (int k = 0; k < 4; k++) hq[k] <= hget(pass, {pj[5:0], 2'(k)});
    pjd <= pj[5:0];
  end

  for (genvar gb = 0; gb < 256; gb++) begin : g_off
    always_ff @(posedge clk) begin
      if (st == S_PREFIX && hv && pjd == 6'(gb / 4)) begin
        off[gb] <= AW'(pre[gb % 4]);
      end else if (st == S_SCATTER) begin
        if (w0 && d0 == 8'(gb))
          off[gb] <= off[gb] + ((w1 && same) ? AW'(2) : AW'(1));
        else if (w1 && d1 == 8'(gb))
          off[gb] <= off[gb] + 1'b1;
      end
    end
  end

  always_ff @(posedge clk) begin
    e0q <= src_is_b ? kb_rd  : ka_rd;
    e1q <= src_is_b ? kb_rd2 : ka_rd2;
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; n <= '0; pass <= '0; pj <= '0; run <= '0; rd_i <= '0; hv <= 1'b0;
      rd_pend <= 1'b0; rd_pend2 <= 1'b0; rd_q <= 1'b0; rd_q2 <= 1'b0;
    end else begin
      unique case (st)
        S_IDLE: if (seg_take) begin
          hist <= in_hist;
          n    <= in_n;
          pass <= '0; pj <= '0; run <= '0;
          st   <= (in_n == 0) ? S_FIN : S_PREFIX;
        end
        S_PREFIX: begin
          hv <= (pj < 7'd64);
          if (pj < 7'd64) pj <= pj + 1'b1;
          if (hv) run <= pre[4];
          if (hv && pjd == 6'd63) begin
            st <= S_SCATTER; rd_i <= '0; rd_pend <= 1'b0; rd_pend2 <= 1'b0; hv <= 1'b0;
          end
        end
        S_SCATTER: begin
          rd_q     <= rd_pend;
          rd_q2    <= rd_pend2;
          rd_pend  <= (rd_i < n);
          rd_pend2 <= (rd_i + 1'b1 < n);
          if (rd_i < n) rd_i <= rd_i + 2'd2;
          if (rd_i >= n && !rd_pend && !rd_q) begin
            if (pass == PW'(PASSES - 1)) st <= S_FIN;
            else begin st <= S_PREFIX; pass <= pass + 1'b1; pj <= '0; run <= '0; end
          end
        end
        S_FIN: st <= S_IDLE;
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule
