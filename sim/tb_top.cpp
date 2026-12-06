// open-3dgs-core : Verilator testbench
// SPDX-License-Identifier: MIT
//
// usage: Vo3dgs_top <stream.bin> <tiles_x> <tiles_y> <out.rgb> <perf.json>
//                   [--in-throttle PCT] [--out-throttle PCT] [--seed N] [--vcd file]
//                   [--bg R,G,B]   background register, Q3.11 integers (e.g. 2048,2048,2048 = white)
// Feeds 256-bit beats from stream.bin, collects 4x4 sub-tile output beats into a
// (tiles_y*16) x (tiles_x*16) RGB888 raw image, writes performance counters.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "Vo3dgs_top.h"
#include "verilated.h"
#ifdef O3DGS_TRACE
#include "verilated_vcd_c.h"
#endif

int main(int argc, char** argv) {
  if (argc < 6) {
    fprintf(stderr, "usage: %s stream.bin tiles_x tiles_y out.rgb perf.json [opts]\n", argv[0]);
    return 2;
  }
  const char* stream_path = argv[1];
  const int tiles_x = atoi(argv[2]);
  const int tiles_y = atoi(argv[3]);
  const char* out_path = argv[4];
  const char* perf_path = argv[5];
  int in_thr = 0, out_thr = 0;
  unsigned seed = 1;
  const char* vcd = nullptr;
  unsigned bg[3] = {0, 0, 0};
  for (int i = 6; i < argc; i++) {
    if (!strcmp(argv[i], "--in-throttle") && i + 1 < argc) in_thr = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--out-throttle") && i + 1 < argc) out_thr = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned)atoi(argv[++i]);
    else if (!strcmp(argv[i], "--vcd") && i + 1 < argc) vcd = argv[++i];
    else if (!strcmp(argv[i], "--bg") && i + 1 < argc) sscanf(argv[++i], "%u,%u,%u", &bg[0], &bg[1], &bg[2]);
  }

  FILE* f = fopen(stream_path, "rb");
  if (!f) { perror(stream_path); return 1; }
  fseek(f, 0, SEEK_END);
  long nbytes = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (nbytes % 32) { fprintf(stderr, "stream size not a multiple of 32\n"); return 1; }
  const size_t nbeats = nbytes / 32;
  std::vector<uint32_t> beats(nbeats * 8);
  if (fread(beats.data(), 4, beats.size(), f) != beats.size()) { perror("read"); return 1; }
  fclose(f);

  const int W = tiles_x * 16, H = tiles_y * 16;
  const size_t n_out_expected = (size_t)tiles_x * tiles_y * 16;
  std::vector<uint8_t> img((size_t)W * H * 3, 0);
  std::vector<uint8_t> seen(n_out_expected, 0);

  auto ctx = std::make_unique<VerilatedContext>();
  ctx->commandArgs(argc, argv);
  auto top = std::make_unique<Vo3dgs_top>(ctx.get());
#ifdef O3DGS_TRACE
  std::unique_ptr<VerilatedVcdC> tfp;
  if (vcd) { ctx->traceEverOn(true); tfp.reset(new VerilatedVcdC); top->trace(tfp.get(), 99); tfp->open(vcd); }
#endif
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> pct(0, 99);

  top->clk = 0; top->rst_n = 0; top->s_valid = 0; top->m_ready = 0;
  top->bg = (uint64_t)(bg[0] & 0x3fff) | ((uint64_t)(bg[1] & 0x3fff) << 14) | ((uint64_t)(bg[2] & 0x3fff) << 28);
  for (int i = 0; i < 4; i++) { top->clk ^= 1; top->eval(); }
  top->rst_n = 1;

  size_t bi = 0, n_out = 0;
  uint64_t cyc = 0;
  const uint64_t max_cyc = 4000000000ULL;
  bool bad = false;
  while (n_out < n_out_expected && cyc < max_cyc) {
    // drive inputs (before rising edge)
    bool want_in = bi < nbeats && !(in_thr && pct(rng) < in_thr);
    top->s_valid = want_in;
    if (want_in) for (int w = 0; w < 8; w++) top->s_data[w] = beats[bi * 8 + w];
    top->m_ready = !(out_thr && pct(rng) < out_thr);
    top->clk = 0; top->eval();
#ifdef O3DGS_TRACE
    if (tfp) tfp->dump(2 * cyc);
#endif
    // sample handshakes at the rising edge
    bool in_fire = top->s_valid && top->s_ready;
    bool out_fire = top->m_valid && top->m_ready;
    if (out_fire) {
      int tile = top->m_tile, sub = top->m_sub;
      if (tile >= tiles_x * tiles_y) { fprintf(stderr, "bad tile id %d\n", tile); bad = true; break; }
      size_t key = (size_t)tile * 16 + sub;
      if (seen[key]++) { fprintf(stderr, "duplicate output tile %d sub %d\n", tile, sub); bad = true; }
      int tx = tile % tiles_x, ty = tile / tiles_x;
      for (int p = 0; p < 16; p++) {
        int x = tx * 16 + (sub % 4) * 4 + p % 4;
        int y = ty * 16 + (sub / 4) * 4 + p / 4;
        uint32_t rgb = 0;
        for (int b = 0; b < 24; b++) {
          int bit = 24 * p + b;
          rgb |= ((top->m_pix[bit / 32] >> (bit % 32)) & 1u) << b;
        }
        uint8_t* px = &img[((size_t)y * W + x) * 3];
        px[0] = rgb & 0xff; px[1] = (rgb >> 8) & 0xff; px[2] = (rgb >> 16) & 0xff;
      }
      n_out++;
    }
    top->clk = 1; top->eval();
#ifdef O3DGS_TRACE
    if (tfp) tfp->dump(2 * cyc + 1);
#endif
    if (in_fire) bi++;
    if (top->overflow) { fprintf(stderr, "segment overflow (CAP too small)\n"); bad = true; break; }
    cyc++;
  }
#ifdef O3DGS_TRACE
  if (tfp) tfp->close();
#endif
  if (n_out < n_out_expected) {
    fprintf(stderr, "timeout/abort: %zu/%zu output beats, %zu/%zu input beats, %llu cycles\n",
            n_out, n_out_expected, bi, nbeats, (unsigned long long)cyc);
    bad = true;
  }
  if (bi != nbeats) { fprintf(stderr, "not all input consumed: %zu/%zu\n", bi, nbeats); bad = true; }

  FILE* o = fopen(out_path, "wb");
  fwrite(img.data(), 1, img.size(), o);
  fclose(o);

  FILE* pj = fopen(perf_path, "w");
  fprintf(pj, "{\n");
#define PC(name) fprintf(pj, "  \"%s\": %llu,\n", #name, (unsigned long long)top->pc_##name)
  PC(cycles); PC(front_busy); PC(sort_busy); PC(raster_busy); PC(in_stall); PC(raster_starve); PC(records);
  PC(issue); PC(bubble); PC(culled); PC(frozen_skip); PC(frozen_late); PC(blends);
  PC(dropped); PC(segments);
#undef PC
  fprintf(pj, "  \"tb_cycles\": %llu,\n  \"input_beats\": %zu,\n  \"width\": %d,\n  \"height\": %d,\n"
              "  \"ok\": %s\n}\n", (unsigned long long)cyc, nbeats, W, H, bad ? "false" : "true");
  fclose(pj);
  top->final();
  printf("[tb] %s: %llu cycles, %zu beats in, %zu sub-tiles out\n", bad ? "FAIL" : "done",
         (unsigned long long)cyc, bi, n_out);
  return bad ? 1 : 0;
}
