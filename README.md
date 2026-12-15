<!-- SPDX-License-Identifier: MIT -->
<p>
<a id="wronggpu"></a>
<picture>
  <source media="(max-width: 600px)" srcset="docs/brand/v065/readme-mobile.png">
  <img src="docs/brand/v065/readme.png" width="100%" alt="WrongGPU — DLSS models on Radeon.">
</picture>
</p>

<p>
  <a href="https://github.com/phantoslayer21/wronggpu/releases/tag/v0.6.5"><picture><source media="(max-width: 600px)" srcset="docs/brand/v065/download-mobile.png"><img src="docs/brand/v065/download.png" height="36" alt="Download WrongGPU 0.6.5 from the release page"></picture></a>
  <a href="COMPATIBILITY.md"><picture><source media="(max-width: 600px)" srcset="docs/brand/v065/games-mobile.png"><img src="docs/brand/v065/games.png" height="36" alt="Game compatibility"></picture></a>
  <a href="https://discord.gg/745z9MfKwm"><picture><source media="(max-width: 600px)" srcset="docs/brand/v065/community-mobile.png"><img src="docs/brand/v065/community.png" height="36" alt="Join the WrongGPU Discord"></picture></a>
</p>

**WrongGPU 0.6.5** · Experimental prerelease · AMD Radeon RX 9000 · Windows 10 or 11 · DirectX 12

WrongGPU brings DLSS Super Resolution and Ray Reconstruction to Radeon RX 9000 cards. Its launcher sets up each game
and converts your existing DLSS files on your PC. WrongGPU runs the models with its own code, so image quality can
differ from NVIDIA’s implementation.

[Get started](#get-started) · [Tested games](#tested-games) · [Compare models](#compare-models) · [Troubleshooting](#troubleshooting) · [For developers](#for-developers)

<p>
<picture>
  <source media="(max-width: 600px)" srcset="docs/brand/v065/features-mobile.png">
  <img src="docs/brand/v065/features.png" width="100%" alt="Concept illustrations. Super Resolution brings out the thin cables on a low-resolution bridge. Ray Reconstruction reduces noise in a reflection on a lake.">
</picture>
</p>

*These illustrations explain the two features. They don’t show in-game output.*

**New in 0.6.5** — Choose Model K or L per game. Model M stays the default.

[Release notes](clean/installer/RELEASE-NOTES.md) · [All releases](https://github.com/phantoslayer21/wronggpu/releases)

<a id="for-players"></a>
## Get started

### What you need

- **Radeon RX 9070 or RX 9070 XT** with a recent AMD Adrenalin driver. RX 9060 and RX 9060 XT are supported but untested.
  The team hasn’t tested 8 GB cards. Older Radeon generations are unsupported.
- **A DirectX 12 game without anti-cheat** on Windows 10 or 11. [Check the game list](COMPATIBILITY.md) before installing.
- **Your own DLSS files** from an installed game or app. WrongGPU converts them locally. The download contains no NVIDIA
  files or model weights. Please keep converted models on your PC.
- **The WrongGPU edition of OptiScaler.** The launcher downloads it on first setup. For offline setup, select a local
  copy in **Settings**.

<details>
<summary><strong>Which model files and runtimes do I need?</strong></summary>

| Feature | Local file |
| --- | --- |
| Model M or L | `nvngx_dlss.dll` version 310.5 or newer |
| Model K | `nvngx_dlss.dll` from one of your games |
| Ray Reconstruction | `nvngx_dlssd.dll` version 310.7 or newer |

The files can come from a different game. Without a suitable Ray Reconstruction file, the game keeps its own denoiser.
Super Resolution and Ray Reconstruction run on Direct3D 12 without the AMD HIP runtime. Optional sparkle guard and frame
capture use HIP.

</details>

### Install in three steps

1. **Download and verify.** Get [WrongGPU-0.6.5.zip and its checksum](https://github.com/phantoslayer21/wronggpu/releases/tag/v0.6.5).
   The build is unsigned. Check the SHA-256 before extracting the ZIP and running `WrongGPU-0.6.5.exe`.
2. **Set up a game.** Choose **Install for this user** or **Run portable**. In **Library**, open your game, click
   **Install** and follow its checklist. Existing installations can use **Update**.
3. **Choose the upscaler.** In the game’s graphics settings, select the option the checklist recommends, usually
   **DLSS**. Enable **DLSS Ray Reconstruction** where supported. With upscaling off, WrongGPU can stay idle.

<details>
<summary><strong>How to check the download on Windows</strong></summary>

Open PowerShell in the download folder and run

```powershell
Get-FileHash -LiteralPath .\WrongGPU-0.6.5.zip -Algorithm SHA256
```

Compare the entire hash with the published `WrongGPU-0.6.5.zip.sha256` on the
[0.6.5 release page](https://github.com/phantoslayer21/wronggpu/releases/tag/v0.6.5).
If they differ, **do not run the file**. A matching hash checks the download against the published archive.
Windows may still warn about the unsigned launcher.

</details>

**Did it work?** Play a short scene, quit, then open the game’s page in the launcher. Check **Last run** to see
which features ran.

**Want to undo it?** Close the game and choose **More → Uninstall WrongGPU** on its launcher page. Review any file
warnings, especially if you edited the game folder after installation.

## Tested games

**Cyberpunk 2077** was retested on an RX 9070 XT with 0.6.5 at 1080p. The run covered Model M at Quality and DLAA,
Models K and L at Quality, and Ray Reconstruction with path tracing. The test logged zero failures.

The other results below come from 0.6.0 on the same GPU unless noted. Game updates can change these results.

| Game | Model M | Ray Reconstruction and setup |
| --- | --- | --- |
| [Cyberpunk 2077](COMPATIBILITY.md#cyberpunk-2077-retest) | Yes | Yes, retested in 0.6.5 |
| [Borderlands 4](COMPATIBILITY.md#borderlands-4-notes) | Yes, in 0.4.5 | Yes. The launcher can edit `Engine.ini` and mark it read-only. |
| [RESIDENT EVIL requiem](COMPATIBILITY.md#resident-evil-requiem-notes) | Yes | Experimental. Install REFramework first, then select Path Tracing and DLSS. |
| Hogwarts Legacy | Yes | Unavailable since the November 2026 game update. |
| Marvel’s Spider-Man 2 | Yes, select FSR | Experimental opt-in. We recommend leaving it off because it can freeze or crash. |
| LEGO Batman | Yes | The game offers no Ray Reconstruction option. |
| 007 First Light | Unsupported | The game crashes at startup under OptiScaler. |

Other games are experimental. A game appearing in the launcher doesn’t establish compatibility.

[Full compatibility list](COMPATIBILITY.md) · [How to test another game](docs/TESTING-OTHER-GAMES.md) · [Submit a game report](https://github.com/phantoslayer21/wronggpu/issues/new?template=game-compatibility-report.yml)

<a id="model-l-and-model-k"></a>
## Compare models

**Start with Model M.** Models K and L are experimental Super Resolution options you can set per game.
Ray Reconstruction uses its own network.

- **Model K** used less GPU time than M in the Cyberpunk 2077 test below. Its exact mode is the default when you select K.
- **Model L** uses a larger network with a full-resolution encoder and decoder. The team tested it with HDR input in
  Cyberpunk 2077 and RESIDENT EVIL requiem. Tests with SDR input were limited to offline runs.

<details>
<summary><strong>Convert and select Model K or L</strong></summary>

Open a command prompt in the WrongGPU folder. Run the command for the model you want once.

```bat
WrongGPU.exe model convert --preset=K
WrongGPU.exe model convert --preset=L
```

Select the model in the OptiScaler menu, or replace the example path below with your game’s executable.
Use `model=L` for L or `model=M` to return to the default.

```bat
WrongGPU.exe set "C:\Games\Example\Game.exe" model=K
```

</details>

### GPU time in Cyberpunk 2077

Two tests used the same stationary view on an **RX 9070 XT** at **1080p Quality** (1280 × 720 to 1920 × 1080).
Each chart covers a separate session on a 0–3 ms scale. Lower is faster for the model alone.

<p>
  <picture>
    <source media="(max-width: 600px)" srcset="docs/brand/v065/timings-mobile.png">
    <img src="docs/brand/v065/timings.png" width="100%" alt="Model GPU time in two separate tests. M 1.17 ms and K 1.03 ms on November 15. M 1.17 ms and L 2.67 ms on November 16.">
  </picture>
</p>

These measurements don’t tell you total frame time, game FPS or image quality.

<details>
<summary><strong>Timings and original test records</strong></summary>

| Comparison | Model M | Alternative | Test record |
| --- | ---: | ---: | --- |
| M and K | 1.17 ms | K · 1.03 ms | [November 15](clean/k/records/cp2077-model-k-timing-2026-11-15.json) |
| M and L | 1.17 ms | L · 2.67 ms | [November 16](clean/l/records/cp2077-model-l-timing-2026-11-16.json) |

</details>

<details>
<summary><strong>Kernel improvements in 0.6.5</strong></summary>

The optimized kernels produced the same output in the project’s tests. Each figure is the median time saved per stage
over five offline rounds, with frames run back to back on an RX 9070 XT. In-game savings can differ.

| Stage | 1080p Quality | 1440p Quality |
| --- | ---: | ---: |
| Model L · Swin | 2.5 µs | 7.0 µs |
| Model L · Decoder | 1.0 µs | 2.5 µs |
| Model M · Final stage | 1.5 µs | 2.5 µs |

</details>

<a id="known-issues-and-troubleshooting"></a>
## Troubleshooting

<details>
<summary><strong>The overlay says AMD FSR, or I don’t see an overlay</strong></summary>

With the WrongGPU edition of OptiScaler, enable the FPS overlay before starting the game. Another OptiScaler build can
display AMD FSR even when WrongGPU runs. Some games use a direct path without the OptiScaler overlay.
Check [Last run and the active path](COMPATIBILITY.md#check-what-ran-before-reporting) after quitting.

</details>

<details>
<summary><strong>The game crashes at startup</strong></summary>

Check [known game exceptions](#tested-games) first. A rare startup crash in otherwise supported games can clear after
a restart. If it repeats, report the game, patch, driver and settings. 007 First Light has a separate known startup
failure under OptiScaler.

</details>

<details>
<summary><strong>I see flicker, ghosting or a bright flash</strong></summary>

Some scenes can show artifacts or flicker. Ray Reconstruction can leave trails on thin lines in reflections or
blotches in Cyberpunk 2077 with path tracing. RESIDENT EVIL requiem can occasionally show a single overexposed or
underexposed frame at a scene change. Include a checkpoint and camera move so another player can repeat the test.

</details>

### Get help

Use [Discord](https://discord.gg/745z9MfKwm) in **#bug-reports** or [open a GitHub issue](https://github.com/phantoslayer21/wronggpu/issues).
Include your game, GPU, driver, scene, settings and **Last run** result.

**Collect logs** creates a ZIP on your PC and uploads nothing. Review it before sharing. Logs can contain your Windows
username and local paths. Report security problems [privately](SECURITY.md).

## For developers

WrongGPU is an independent clean-room implementation. The clean team wrote the GPU implementation without seeing
DLSS source code, disassembly or other ports’ kernels. The separate spec team supplied converter maps and synthetic
test vectors in `data/`. A few launcher and front-end helpers were adapted from WrongGPU 0.2.0.
[Read the clean-room process](docs/CLEAN-ROOM.md).

[Build from source](BUILDING.md) · [Release process](RELEASING.md) · [Roadmap](ROADMAP.md) · [Security](SECURITY.md)

### How it works

1. **Conversion.** The converter uses maps such as `data/preset-M.v1.map.json` and `data/preset-F.v1.map.json`
   to locate tensors in the player’s files. The maps contain offsets, strides and digests. The weights stay on the
   player’s PC in a converted model file. WrongGPU distributes neither the original files nor the weights.
2. **Frame processing.** OptiScaler or the game’s FSR interface feeds the FSR front end. The runtime executes the
   network once per frame on the game’s Direct3D 12 device. When WrongGPU can’t run, the front end can fall back to AMD FSR.
3. **Ray Reconstruction.** An ASI plugin in `clean/rr_f/proxy` handles the game’s Ray Reconstruction calls.
   The launcher manages installation, restoration, conversion and reporting.

<a id="repository-layout"></a>

<details>
<summary><strong>Repository layout and implementation notes</strong></summary>

| Path | Purpose |
| --- | --- |
| [clean/converter](clean/converter) | C++ converter and tests |
| [clean/runtime](clean/runtime), [clean/runner](clean/runner), [clean/kernels](clean/kernels) | Model M runtime, runner and HIP kernels |
| [clean/dx12](clean/dx12) | Model M Direct3D 12 kernels and their build script |
| [clean/k](clean/k), [clean/l](clean/l) | Optional Model K and Model L implementations |
| [clean/rr_f](clean/rr_f) | Ray Reconstruction reference, kernels, runtime, plugin and tests |
| [clean/fsr](clean/fsr) | FSR front end and FidelityFX API provider |
| [clean/installer](clean/installer) | Launcher and installer |
| [clean/wgshared](clean/wgshared) | Settings shared by the front end, plugin and launcher |
| [clean/reference](clean/reference), [clean/equiv](clean/equiv), [clean/tests](clean/tests) | NumPy references, equivalence tooling and tests |
| [clean/third_party](clean/third_party) | AMD FidelityFX SDK headers |
| [data](data) | Converter maps and synthetic test vectors |

Model M includes an input encoder, Swin transformer blocks, a coefficient decoder, output reconstruction, filtering and
auto-exposure. Ray Reconstruction adds window blocks, a head, an output stage and a resolve. DXC compiles the
Direct3D 12 shaders. The AMD HIP SDK builds HIP kernels for gfx1201 and gfx1200.

The repository began as a 0.6.0 snapshot. [Tag v0.6.5](https://github.com/phantoslayer21/wronggpu/tree/v0.6.5)
contains the source for this release. Design notes under `clean/` refer to internal specifications and results
that aren’t in this repository. The maintainer keeps per-file provenance records privately.

Tests use synthetic vectors. The exceptions in [clean/installer/tests/logs](clean/installer/tests/logs) are trimmed
project logs with identifying paths, process IDs and device pointers replaced. No model data or game frames are included.

</details>

## Contributing

Start with the [welcome discussion](https://github.com/phantoslayer21/wronggpu/discussions/1) and
[contribution guide](CONTRIBUTING.md). The project owner reviews and merges changes and publishes official builds.

- **Players** can [report a game](COMPATIBILITY.md#how-to-add-your-game) or share a reproducible bug.
- **Developers** can [try a fresh build](https://github.com/phantoslayer21/wronggpu/issues/2) or pick an
  [open issue](https://github.com/phantoslayer21/wronggpu/issues). Follow the clean-room statement requirements
  and include a `Signed-off-by` line on every commit.

CI checks licensing, line endings, CPU builds and Windows tests. A maintainer performs a clean-room scan and review.
Changes to kernels, the runtime, the front end or the Ray Reconstruction plugin also need RX 9000 hardware testing.

Thanks to [j0nsh1n](https://github.com/j0nsh1n) for issue reports, Linux testing notes and work on Ray Reconstruction
under Proton. See the [release credits](clean/installer/RELEASE-NOTES.md#thanks) and [Code of Conduct](CODE_OF_CONDUCT.md).

WrongGPU is free. You can support development through [Ko-fi](https://ko-fi.com/wronggpu).

## Licence

The [MIT licence](LICENSE) covers WrongGPU’s source and official builds from this revision onward.
It does not apply retroactively to earlier packages.
See [third-party notices](THIRD-PARTY-NOTICES). OptiScaler is a separate download under GPL-3.0.

DLSS is a trademark of NVIDIA Corporation. AMD, Radeon, FidelityFX and FSR are trademarks of Advanced Micro Devices, Inc.
WrongGPU is an independent project. Neither company nor any game publisher endorses it or is affiliated with it.
