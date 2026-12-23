// SPDX-License-Identifier: MIT
// Test aid for clean/k/tests/test_k_fast_create.py: KRuntime::create on the native D3D12 backend (3) against a fake
// device that holds no memory and computes nothing (every download is zeros), with pipeline-preparation or signature
// failures forced for the kernels named on the command line. Prints the result of create, its error and notes, and the
// kernels prepared and launched.
//
//   k_fast_create_test <build dir (dx12/manifest.json)> <model dir (K/model.wgcm)> <map> <options> [fail:<prefix>|badsig:<name>|render:<w>x<h>|jitter:<x>,<y>|--frame|--direct-frame|--steady]...
//     fail:<prefix>  prepare(kernel) fails for every kernel whose name starts with <prefix>
//     badsig:<name>  require_d3d12_port(name, ...) fails (the manifest's argument signature does not match)
//     render:<w>x<h>  render size and its maximum (default 853x480; the output is 1280x720)
//     jitter:<x>,<y>  the frame's jitter (default 0,0)
//     --frame or --direct-frame  run a frame after create (use k_smx_test=rodd_unchecked on the fake device)
//     --steady  run a second frame, which is no reset, and list only its launches
//   output: "created <0|1>", "error <text>", "notes <text>" (newlines as " | "), "prepared <kernel>" per prepare call,
//   "launched <kernel> <count>" per kernel launched
#include <cstdio>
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
    const bool narrow_softmax = kernel.find("k_stage_d1__") == 0 || kernel.find("k_stage_e2__") == 0 ||
                                kernel.find("k_stage_d2__") == 0;
    const bool wide = kernel.find("k_stagew2_e3__") == 0 || kernel.find("k_stagew2_d3__") == 0;
    const auto suffix = kernel.size() >= 3 ? kernel.substr(kernel.size() - 3) : "";
    if (in_frame && (suffix == "__h" || suffix == "__q")) {
      if ((wide && (block != 256 || (args[1] != nullptr) != (suffix == "__q") || args[2])) ||
          (narrow_softmax && (block != 128 || !args[1] || (args[2] != nullptr) != (suffix == "__q")))) {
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
  bool run_frame = false, direct = false, steady = false;
  int rw = 853, rh = 480;
  float jx = 0, jy = 0;
  for (int i = 5; i < argc; ++i) {
    if (std::strncmp(argv[i], "fail:", 5) == 0) dev.fail_prefixes.push_back(argv[i] + 5);
    else if (std::strncmp(argv[i], "badsig:", 7) == 0) dev.bad_signatures.push_back(argv[i] + 7);
    else if (std::strcmp(argv[i], "frame") == 0 || std::strcmp(argv[i], "--frame") == 0) run_frame = true;
    else if (std::strcmp(argv[i], "--direct-frame") == 0) run_frame = direct = true;
    else if (std::strcmp(argv[i], "--steady") == 0) steady = true;
    else if (std::strncmp(argv[i], "render:", 7) == 0 && std::sscanf(argv[i] + 7, "%dx%d", &rw, &rh) != 2) return 2;
    else if (std::strncmp(argv[i], "jitter:", 7) == 0 && std::sscanf(argv[i] + 7, "%f,%f", &jx, &jy) != 2) return 2;
  }
  WgRtConfig c = {};
  c.build_dir = argv[1];
  c.model_dir = argv[2];
  c.map_path = argv[3];
  c.runtime_options = argv[4];
  c.backend = 3;
  c.max_rw = rw, c.max_rh = rh;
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
    fr.jitter[0] = jx, fr.jitter[1] = jy;
    fr.mv_scale[0] = fr.mv_scale[1] = 1.0f;
    fr.exposure = fr.pre_exposure = 1.0f;
    FrameIo io;
    io.native_direct = direct;
    bool done = rt.frame(fr, direct ? &io : nullptr);
    if (done && steady) {
      dev.launched.clear();
      done = rt.frame(fr, direct ? &io : nullptr);
    }
    std::printf("frame %d\n", done ? 1 : 0);
    std::printf("kernels %s\n", rt.kernels());
  }
  std::printf("error %s\n", one_line(rt.err()).c_str());
  std::printf("notes %s\n", one_line(rt.notes()).c_str());
  for (const std::string& k : dev.prepared) std::printf("prepared %s\n", k.c_str());
  for (const auto& kv : dev.launched) std::printf("launched %s %d\n", kv.first.c_str(), kv.second);
  return 0;
}
