Exploring the possibility of running the model on device.

- - -
| Path                                                                                | Runs where?                              | Pros                             | Cons                                                                         | Build changes you’d need                        |
| ----------------------------------------------------------------------------------- | ---------------------------------------- | -------------------------------- | ---------------------------------------------------------------------------- | ----------------------------------------------- |
| **Keep Streamlit** (web app)                                                        | Any phone’s browser (Safari/Chrome)      | Zero extra work; single codebase | Model stays on your server → mobile users need network; inference still 1 s+ | None, but you pay for GPU/CPU time in the cloud |
| **Package Streamlit inside a WebView** (Cordova / Capacitor / React Native WebView) | Hybrid iOS & Android app                 | Re-use your Python+JS UI         | Still cloud inference; WebView ≈ heavier than browser                        | Ship a tiny wrapper app; same server back-end   |
| **Native on-device inference** (Core ML + LiteRT)                                   | Runs **entirely on the phone’s NPU/GPU** | 10-100× faster; private; offline | Requires converting & compressing the model; Swift/Kotlin glue               | Convert, quantise, integrate; new UI layer      |


-- --- ---
1. CONVERT MODEL:
https://ai.google.dev/edge/litert/models/edge_generative
The AI Edge Torch Generative API is a mobile-optimized library for converting transformer-based PyTorch models to the LiteRT format, enabling you to convert Large Language Models (LLMs) for on-device image and text generation with LiteRT and MediaPipe. The AI Edge Torch Generative API is currently CPU-only, with planned GPU and NPU support.

Mobile app developers can use the Edge Generative API to integrate PyTorch LLMs with the MediaPipe LLM Inference API to create apps that run those converted PyTorch models completely on-device.

— — —

- Apple: https://developer.apple.com/documentation/coreml
- Android: https://ai.google.dev/edge/litert/android



---


And google equivalent

2. Model that runs efficiently on small CPU

— — —
— — —
— — —

2.
Model…



