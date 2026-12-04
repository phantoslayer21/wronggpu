// SPDX-License-Identifier: GPL-3.0-only
// Test aid for clean/k/tests/test_k_split_wide_create.py: KRuntime::create on the native D3D12 backend (3) against a fake
// device that holds no memory and computes nothing (every download is zeros), with a pipeline-preparation failure forced for
// the kernels named on the command line. Prints the result of create, its error and notes, and the kernels launched.
//
//   k_split_wide_create_test <build dir (dx12/manifest.json)> <model dir (K/model.wgcm)> <map> <options> [fail:<prefix>]...
//     fail:<prefix>  prepare(kernel) fails for every kernel whose name starts with <prefix>
//     badsig:<name>  require_d3d12_port(name, ...) fails (the manifest's argument signature does not match)
//   output: "created <0|1>", "error <text>", "notes <text>" (newlines as " | "), "prepared <kernel>" per prepare call,
//   "launched <kernel> <count>" per kernel launched
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "runtime_k.h"

using namespace wgrt;

class FakeDevice : public Device {
 public:
  std::vector<std::string> fail_prefixes;
  std::vector<std::string> bad_signatures;
  std::vector<std::string> prepared;
  std::map<std::string, int> launched;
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
  bool launch(const std::string& kernel, unsigned, unsigned, void**) override {
    ++launched[kernel];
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
  for (int i = 5; i < argc; ++i)
    if (std::strncmp(argv[i], "fail:", 5) == 0) dev.fail_prefixes.push_back(argv[i] + 5);
    else if (std::strncmp(argv[i], "badsig:", 7) == 0) dev.bad_signatures.push_back(argv[i] + 7);
  WgRtConfig c = {};
  c.build_dir = argv[1];
  c.model_dir = argv[2];
  c.map_path = argv[3];
  c.runtime_options = argv[4];
  c.backend = 3;
  c.max_rw = 853, c.max_rh = 480;
  c.ow = 1280, c.oh = 720;
  KRuntime rt;
  std::vector<DevPtr> owned;
  const bool ok = rt.create(c, &dev, [&](DevPtr* p, size_t n) { return dev.alloc(p, n); }, false);
  std::printf("created %d\n", ok ? 1 : 0);
  std::printf("error %s\n", one_line(rt.err()).c_str());
  std::printf("notes %s\n", one_line(rt.notes()).c_str());
  for (const std::string& k : dev.prepared) std::printf("prepared %s\n", k.c_str());
  for (const auto& kv : dev.launched) std::printf("launched %s %d\n", kv.first.c_str(), kv.second);
  return 0;
}
