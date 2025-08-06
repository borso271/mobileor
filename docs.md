

1. The first step is QUANTISE A MODEL:
### “Quantising” a model — plain-English version

| Think of it as…                                                                  | What’s really happening                                                                                                              |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| **Turning the dial on image resolution** from 4 K to 1080 p so it streams faster | We store each weight in **8 bits, 4 bits, or 16 bits** instead of 32-bit floats. Same picture, fewer pixels.                         |
| **Zipping a PDF** before you email it                                            | The file on disk shrinks 2–10×, so the app download is smaller.                                                                      |
| **Using shorthand in math class**                                                | The phone’s Neural-Engine / NPU is built for INT8/INT4 math and can finish the job in one pass instead of juggling big FP32 numbers. |

**Why every mobile team does it**

* **Size** – MobileCLIP-B drops from \~600 MB (FP32) → **≈ 95 MB (INT8)** or **≈ 40 MB (4-bit palette)**.
* **Speed** – INT8 fits an entire matrix multiply in the NPU’s registers → 2-5× lower latency.
* **Battery** – lower-precision weights live in on-chip SRAM; fewer DRAM trips = far less mJ per inference.

---

### Does quantisation hurt accuracy?

*Post-training INT8* (per-channel) typically costs **< 1 percentage point** top-1 for vision models.
4-bit palette can drop another 0–2 pp unless you fine-tune or do QAT.
For many apps that trade-off is worth halving size and power.

---

### Two toolchains, same idea

| Step                            | **iOS / Core ML**                                                                                                            | **Android / LiteRT (TFLite)**                                                           |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| **1. Convert**                  | `coremltools.convert(pytorch_model, convert_to="mlprogram")` → `.mlmodel`                                                    | `ai_edge_torch.convert(pytorch_model)` → `.tflite`                                      |
| **2. Quantise** (post-training) | `coremltools.optimize_model(quant_config={"global_quantization":"linear_quantize"})` <br>or Xcode’s **Model Compression** UI | pass `quant_config=quant_recipes.full_int8_dynamic_recipe()` to `ai_edge_torch.convert` |
| **3. Bundle**                   | Drag `.mlmodel` into Xcode (or download via On-Demand Resources)                                                             | Put `.tflite` in `app/src/main/assets` (or Play Asset Delivery)                         |
| **4. Run**                      | `let result = try model.prediction(…)` — Core ML routes to ANE/GPU/CPU                                                       | `EdgeSession(..., delegate = QtiNpuDelegate())` — LiteRT picks NPU/GPU/CPU              |

*Under the hood both compile the quantised graph into device-specific kernels.*

---

### Do you *have* to quantise?

* No — you can ship FP16 on both platforms.
* Yes — you’ll pay with **larger APK/IPA**, **extra RAM**, and **higher latency/power**; some NPUs even refuse FP16 workloads.

In practice almost every production mobile model today is at least **INT8**; many new workloads (LLMs, diffusion) go **4-bit** with minimal tuning.

---

### How to explain it to teammates

> *“We shrink each neural-network weight from 32-bit floats to 8-bit (or 4-bit) integers.
> Phones’ NPUs are built for these tiny numbers, so the model loads faster, runs 2-5× quicker, and burns less battery.
> We lose maybe one percentage point of accuracy, which we check with a small validation set.
> iOS and Android have their own converters (`coremltools`, `ai_edge_torch`), but the concept is identical.”*

That’s the whole story.

###########################################
###########################################
###########################################