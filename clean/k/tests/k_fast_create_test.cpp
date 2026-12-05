// SPDX-License-Identifier: GPL-3.0-only
// Test aid for clean/k/tests/test_k_fast_create.py: KRuntime::create on the native D3D12 backend (3) against a fake
// device that holds no memory and computes nothing (every download is zeros), with pipeline-preparation or signature
// failures forced for the kernels named on the command line. Prints the result of create, its error and notes, and the
// kernels prepared and launched.
//
//   k_fast_create_test <build dir (dx12/manifest.json)> <model dir (K/model.wgcm)> <map> <options> [fail:<prefix>|badsig:<name>|backend:<n>|--frame|--direct-frame]...
//     fail:<prefix>  prepare(kernel) fails for every kernel whose name starts with <prefix>
//     badsig:<name>  require_d3d12_port(name, ...) fails (the manifest's argument signature does not match)
//     backend:<n>    the device kind create is told (default 3: the native D3D12 device)
//     --frame or --direct-frame  run a frame after create (use k_smx_test=rodd_unchecked on the fake device)
//   output: "created <0|1>", "error <text>", "notes <text>" (newlines as " | "), "prepared <kernel>" per prepare call,
//   "launched <kernel> <count>" per kernel launched
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "runtime_k.h"
#include "runtime_core.h"

using namespace wgrt;

class FakeDevice : public Device {
 public:
  std::vector<std::string> fail_prefixes;
  std::vector<std::string> bad_signatures;
  std::vector<std::string> prepared;
  std::map<std::string, int> launched;
  bool in_frame = false;
  DevPtr next = 4096;

  std::string name() const override { return "fake"; }
  bool alloc(DevPtr* p, size_t bytes) override {
    *p = next;
    next += (bytes + 255) & ~(size_t)255;
    return true;
  }
  void free(DevPtr) override {}
  bool upload(DevPtr, const void*, size_t) override { return true; }
  bool download(void* dst, DevPtr, size_t bytes) override {
    std::memset(dst, 0, bytes);
    return true;
  }
  bool copy(DevPtr, DevPtr, size_t) override { return true; }
  bool memset(DevPtr, int, size_t) override { return true; }
  bool load_module(const std::string&) override { return true; }
  bool load_module_tagged(const std::string&, const std::string&) override { return true; }
  bool launch(const std::string& kernel, unsigned, unsigned block, void** args) override {
    ++launched[kernel];
    // __h / __q forms of the softmax stages: d1 (two windows, with a bias plane) takes KF8Params third; e2, d2 and the
    // wide e3, d3 take it second
    const bool planed = kernel.find("k_stage2_d1__") == 0;
    const bool narrow = kernel.find("k_stage_e2__") == 0 || kernel.find("k_stage_d2__") == 0;
    const bool wide = kernel.find("k_stagew2_e3__") == 0 || kernel.find("k_stagew2_d3__") == 0;
    const auto suffix = kernel.size() >= 3 ? kernel.substr(kernel.size() - 3) : "";
    if (in_frame && (suffix == "__h" || suffix == "__q")) {
      const bool q = suffix == "__q";
      if ((wide && (block != 256 || (args[1] != nullptr) != q || args[2])) ||
          (narrow && (block != 128 || (args[1] != nullptr) != q || args[2])) ||
          (planed && (block != 128 || !args[1] || (args[2] != nullptr) != q))) {
        err_ = "unexpected launch shape for " + kernel;
        return false;
      }
      for (const auto& k : prepared)
        if (k == kernel) return true;
      err_ = "unprepared precision kernel " + kernel;
      return false;
    }
    return true;
  }
  bool require_d3d12_port(const std::string& kernel, const char* sig) override {
    for (const std::string& b : bad_signatures)
      if (kernel == b) {
        err_ = "native D3D12: " + kernel + " has another argument signature than " + sig + " (forced)";
        return false;
      }
    return true;
  }
  bool prepare(const std::string& kernel) override {
    prepared.push_back(kernel);
    for (const std::string& f : fail_prefixes)
      if (kernel.compare(0, f.size(), f) == 0) {
        err_ = "native D3D12: CreateComputePipelineState(" + kernel + ") failed (forced)";
        return false;
      }
    return true;
  }
  bool sync() override { return true; }
  bool record(int) override { return true; }
  bool elapsed_ms(int, int, float* ms) override {
    *ms = 0;
    return true;
  }
  bool reserve_events(int) override { return true; }
  int event_done(int) override { return 1; }
  bool elapsed_done_ms(int, int, float* ms) override {
    *ms = 0;
    return true;
  }
};

static std::string one_line(std::string s) {
  std::string out;
  for (char c : s) out += c == '\n' ? std::string(" | ") : std::string(1, c);
  return out;
}

int main(int argc, char** argv) {
  if (argc < 5) return 2;
  FakeDevice dev;
  bool run_frame = false, direct = false;
  int backend = 3;
  for (int i = 5; i < argc; ++i) {
    if (std::strncmp(argv[i], "fail:", 5) == 0) dev.fail_prefixes.push_back(argv[i] + 5);
    else if (std::strncmp(argv[i], "badsig:", 7) == 0) dev.bad_signatures.push_back(argv[i] + 7);
    else if (std::strcmp(argv[i], "frame") == 0 || std::strcmp(argv[i], "--frame") == 0) run_frame = true;
    else if (std::strcmp(argv[i], "--direct-frame") == 0) run_frame = direct = true;
    else if (std::strncmp(argv[i], "backend:", 8) == 0) backend = std::atoi(argv[i] + 8);
  }
  WgRtConfig c = {};
  c.build_dir = argv[1];
  c.model_dir = argv[2];
  c.map_path = argv[3];
  c.runtime_options = argv[4];
  c.backend = backend;
  c.max_rw = 853, c.max_rh = 480;
  c.ow = 1280, c.oh = 720;
  KRuntime rt;
  std::vector<DevPtr> owned;
  const bool ok = rt.create(c, &dev, [&](DevPtr* p, size_t n) { return dev.alloc(p, n); }, direct, direct);
  std::printf("created %d\n", ok ? 1 : 0);
  if (ok && run_frame) {
    dev.in_frame = true;
    dev.launched.clear();
    WgRtFrame fr = {};
    fr.rw = c.max_rw;
    fr.rh = c.max_rh;
    fr.mv_scale[0] = fr.mv_scale[1] = 1.0f;
    fr.exposure = fr.pre_exposure = 1.0f;
    FrameIo io;
    io.native_direct = direct;
    std::printf("frame %d\n", rt.frame(fr, direct ? &io : nullptr) ? 1 : 0);
    std::printf("kernels %s\n", rt.kernels());
  }
  std::printf("error %s\n", one_line(rt.err()).c_str());
  std::printf("notes %s\n", one_line(rt.notes()).c_str());
  for (const std::string& k : dev.prepared) std::printf("prepared %s\n", k.c_str());
  for (const auto& kv : dev.launched) std::printf("launched %s %d\n", kv.first.c_str(), kv.second);
  return 0;
}
