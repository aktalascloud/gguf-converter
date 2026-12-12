# GGUF Converter for Windows

[Русский](README.ru.md) · [Download latest release](https://github.com/aktalascloud/gguf-converter/releases/latest) · [Build and verify](docs/build.md)

A portable Windows x64 app for converting and quantizing text and media models to GGUF. Python is bundled. Open a GGUF, Safetensors file or Hugging Face model folder, choose Q2, Q4, Q6 or Q8, then check the estimated output size and VRAM fit.

## Vulkan calibration

On supported AMD Polaris GPUs, ACTCAL tunes codes or scales while preserving tensor types. GSQ/RCO selects tensor types within a byte budget. MACaQ-R refines codes with fixed scales. Use matching original weights and recorded activations, or capture activations with a compatible KoboldCpp profile. [Methods and CLI manifests](docs/calibration.md)

## Verification

Each new release links its tagged source, executable SHA-256 and checks run on that executable. [Release history](https://github.com/aktalascloud/gguf-converter/releases)

On November 17, 2026, the RX 580 GSQ/RCO test on 168 UMT5-XXL matrices reduced measured projection error from 60,643 to 37,928. This is a calibration metric on recorded activations. Render results are reported separately. [Measurement data](benchmarks/2026-11-17-whole-gsq-rco-rx580.json) · [Benchmark index](benchmarks/README.md)

[Patches](patches/README.md) · [License and components](NOTICE.md)
