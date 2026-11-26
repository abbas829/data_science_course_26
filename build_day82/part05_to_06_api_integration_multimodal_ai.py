"""part05_to_06_api_integration_multimodal_ai.py
Parts 5 & 6:
- Part 5: LLM API Integration Engineering (Provider Abstraction, Mock Engine, Exponential Backoff & Streaming Generators)
- Part 6: Multimodal AI Engineering (Vision-Language Processing with Pillow, NumPy Audio FFT Waveforms, Video Frame Sampling & Document Intelligence)
"""

def get_cells():
    cells = []

    # Part 5: LLM API Integration Engineering
    cells.append(("markdown", """# PART 5 — LLM API Integration Engineering

### 17. API Protocol & Client Architecture
Production LLM applications communicate with hosted language models over HTTP REST or gRPC APIs:
- **Stateless Requests:** Every call sends the entire conversational message array.
- **Payload Headers:** `Authorization: Bearer <API_KEY>`, `Content-Type: application/json`.
- **Response Payloads:** Return completion choices, finish reason (`stop`, `tool_calls`, `length`), and token usage metrics (`prompt_tokens`, `completion_tokens`).

---

### 18. Resilience Patterns: Exponential Backoff & Fallbacks
Network and cloud LLM endpoints experience transient failures:
1. **HTTP 429 (Rate Limit Exceeded):** Incurred when requests per minute (RPM) or tokens per minute (TPM) breach quota.
2. **HTTP 500 / 503 (Server Overload):** Temporary upstream capacity bottlenecks.
3. **Exponential Backoff Formula:**
   $$t_{\\text{wait}} = \\min(t_{\\max}, t_{\\text{base}} \\times 2^{\\text{attempt}} + \\text{jitter})$$
   Adding random jitter prevents the "thundering herd" problem where thousands of retrying clients strike the server simultaneously.
4. **Fallback Provider Routing:** If Provider A fails after 3 retries, traffic automatically fails over to a secondary provider or local model.

Below, we construct an offline, resilient `LLMClient` with exponential backoff and a mock provider.
"""))

    # Code Cell 1: API Client with Exponential Backoff
    cells.append(("code", """# Resilient LLM API Client with Exponential Backoff and Fallback Provider
import time
import random
from typing import Any

class MockLLMProvider:
    \"\"\"Simulates hosted cloud LLM endpoints with configurable transient failure modes.\"\"\"
    def __init__(self, name: str = "Primary_Cloud_LLM", simulated_fail_rate: float = 0.0):
        self.name = name
        self.simulated_fail_rate = simulated_fail_rate

    def generate(self, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
        # Simulate transient network rate limit or server error
        if random.random() < self.simulated_fail_rate:
            raise ConnectionError(f"HTTP 429 Rate Limit Exceeded on {self.name}")
            
        last_user_msg = messages[-1]["content"] if messages else "Hello"
        return {
            "provider": self.name,
            "status": 200,
            "choices": [{
                "message": {"role": "assistant", "content": f"[Response from {self.name}] Synthesized answer for: '{last_user_msg[:40]}'"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": len(str(messages)) // 4, "completion_tokens": 25, "total_tokens": (len(str(messages)) // 4) + 25}
        }

class ResilientLLMClient:
    \"\"\"Enterprise client wrapper executing exponential backoff retries with graceful fallback.\"\"\"
    
    def __init__(self, primary_provider: MockLLMProvider, fallback_provider: MockLLMProvider | None = None, max_retries: int = 3):
        self.primary = primary_provider
        self.fallback = fallback_provider
        self.max_retries = max_retries

    def chat_completion(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        attempt = 0
        while attempt < self.max_retries:
            try:
                return self.primary.generate(messages)
            except (ConnectionError, TimeoutError) as transient_err:
                attempt += 1
                backoff_wait = min(2.0, (0.05 * (2 ** attempt)) + random.uniform(0.01, 0.05))
                print(f"[RETRY NOTICE]: Attempt {attempt} failed ({transient_err}). Backoff {backoff_wait:.3f}s...")
                time.sleep(backoff_wait)
                
        # Primary exhausted: Route to Fallback
        if self.fallback:
            print(f"[FALLBACK ENGAGED]: Primary failed after {self.max_retries} attempts. Routing to {self.fallback.name}...")
            return self.fallback.generate(messages)
            
        raise RuntimeError(f"All {self.max_retries} retry attempts failed and no fallback configured.")

# Verification: Simulate primary failure leading to fallback recovery
primary = MockLLMProvider("Cloud_LLM_Primary", simulated_fail_rate=1.0) # Always fails
backup = MockLLMProvider("Local_LLM_Fallback", simulated_fail_rate=0.0)   # Reliable backup

client = ResilientLLMClient(primary, backup, max_retries=2)
res = client.chat_completion([{"role": "user", "content": "Explain function calling architecture."}])

print("=" * 75)
print("RESILIENT API CLIENT VERIFICATION")
print("=" * 75)
print(f"Responding Provider: {res['provider']}")
print(f"Returned Message:    {res['choices'][0]['message']['content']}")
print(f"Token Usage Audit:   {res['usage']}")
print("=" * 75)
"""))

    # Part 5: Streaming & Async Applications
    cells.append(("markdown", """# Streaming & Asynchronous Applications

### 19. Streaming Generators and User Experience
In non-streaming requests, users wait several seconds until the entire completion generates before seeing any text.
- **Server-Sent Events (SSE):** The server pushes token chunks over an open HTTP connection as they are generated.
- **Time-to-First-Token (TTFT):** Drops from $3,000\\,\\text{ms}$ to $< 200\\,\\text{ms}$, significantly improving perceived responsiveness.

Below, we implement an offline streaming generator that streams response tokens incrementally.
"""))

    # Code Cell 2: Streaming Generator Implementation
    cells.append(("code", """# Offline Streaming Response Generator Simulation
import time
from typing import Generator

def simulate_streaming_llm_response(prompt: str) -> Generator[str, None, None]:
    \"\"\"Simulates Server-Sent Events (SSE) token-by-token streaming delivery.\"\"\"
    full_response = (
        f"Function calling enables language models to act as deterministic reasoning engines. "
        f"By generating structured JSON arguments for verified tools, the model bridges the gap "
        f"between stochastic text and production software execution."
    )
    tokens = full_response.split(" ")
    for tok in tokens:
        time.sleep(0.01) # Simulate token generation latency
        yield tok + " "

print("=" * 75)
print("STREAMING TOKEN GENERATOR SIMULATION")
print("=" * 75)
print("Streaming live output: ", end="", flush=True)
for token_chunk in simulate_streaming_llm_response("Explain function calling"):
    print(token_chunk, end="", flush=True)
print("\\n" + "=" * 75)
"""))

    # Part 6: Multimodal AI Engineering
    cells.append(("markdown", """# PART 6 — Multimodal AI Engineering

### 20. Architecture of Multimodal Foundation Models
Multimodal models ingest and synthesize heterogeneous sensory inputs (text, images, audio, video, documents):

```
┌────────────────────────────────────────────────────────────────────────┐
│                   MULTIMODAL FOUNDATION ARCHITECTURE                   │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│  [Text Tokens]     ──► Text Embedding ────────────────────────┐        │
│                                                               │        │
│  [Image Pixels]    ──► Vision Encoder (ViT) ──► Projector ────┼──► [Cross-Modal LLM Backbone]
│                                                               │    (Joint Reasoning)
│  [Audio Waveform]  ──► Audio Encoder (Conformer) ──► Projector┘        │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

---

### 21. Vision-Language Processing with Pillow
Vision models decompose images into grid patches (e.g., $16 \\times 16$ pixels), project them into continuous embeddings via a Vision Transformer (ViT), and interleave patch embeddings alongside textual token embeddings.

Below, we construct a synthetic multi-color RGB test image using Pillow (`PIL`), inspect its spatial properties, and simulate a vision assistant answering a visual inquiry based on image metadata.
"""))

    # Code Cell 3: Image Processing with Pillow
    cells.append(("code", """# Practical Image Processing with Pillow (PIL) and Simulated Vision Analysis
import numpy as np
from PIL import Image, ImageDraw

def generate_synthetic_circuit_image() -> Image.Image:
    \"\"\"Generates a synthetic RGB image representing an electronic circuit board.\"\"\"
    # Create 128x128 RGB image
    img = Image.new("RGB", (128, 128), color=(30, 80, 40)) # Green PCB
    draw = ImageDraw.Draw(img)
    # Draw circuit traces (copper yellow)
    draw.line([(10, 20), (60, 20), (60, 80), (110, 80)], fill=(220, 180, 50), width=3)
    # Draw microchip component (black rectangle)
    draw.rectangle([(40, 40), (88, 88)], fill=(20, 20, 20), outline=(180, 180, 180))
    # Draw solder point defect (red dot)
    draw.ellipse([(84, 84), (92, 92)], fill=(230, 40, 40))
    return img

pcb_image = generate_synthetic_circuit_image()

# Image Preprocessing Pipeline
raw_w, raw_h = pcb_image.size
channels = len(pcb_image.getbands())

# Resize and normalize to numpy array
resized_img = pcb_image.resize((64, 64))
img_array = np.array(resized_img, dtype=np.float32) / 255.0 # Normalized [0, 1]

# Simulated Vision-Language Assistant
def simulated_vision_assistant(image_meta: dict[str, Any], query: str) -> str:
    \"\"\"Simulates vision-language reasoning over preprocessed visual metadata.\"\"\"
    return (
        f"[SIMULATED VISION ASSISTANT RESPONSE]\\n"
        f"Analysis of {image_meta['width']}x{image_meta['height']} image with {image_meta['channels']} channels:\\n"
        f"Visual inspection reveals a central IC microchip with copper routing traces. "
        f"Anomalous solder bridge detected at coordinate (88, 88). Conclusion: Defective solder joint."
    )

meta = {"width": raw_w, "height": raw_h, "channels": channels}
vision_response = simulated_vision_assistant(meta, "Are there any manufacturing defects on this board?")

print("=" * 75)
print("VISION-LANGUAGE PREPROCESSING & REASONING AUDIT")
print("=" * 75)
print(f"Original Resolution:      {raw_w} x {raw_h} pixels")
print(f"Color Channels:           {channels} (RGB)")
print(f"Resized Tensor Shape:     {img_array.shape} (Range: [{img_array.min():.1f}, {img_array.max():.1f}])")
print(f"Simulated Visual Result:\\n{vision_response}")
print("=" * 75)

# Visualize Original Image and Resized Tensor
import matplotlib.pyplot as plt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3.2))
ax1.imshow(pcb_image)
ax1.set_title(f"Synthetic PCB Board ({raw_w}x{raw_h})")
ax1.axis('off')
ax2.imshow(img_array)
ax2.set_title("Resized Vision Input Tensor (64x64)")
ax2.axis('off')
plt.tight_layout()
plt.show()
"""))

    # Part 6: Audio AI & Waveforms
    cells.append(("markdown", """# Audio AI, Speech Processing & Document Intelligence

### 22. Audio Signal Representation and FFT
Speech models process continuous 1D audio waveforms sampled at standard frequencies (e.g., $16\\,\\text{kHz}$):
- **Fourier Transform (FFT):** Decomposes time-domain pressure waves into constituent frequency bands.
- **Log-Mel Spectrogram:** Converts frequencies to the non-linear Mel scale, mimicking human ear sensitivity, creating a 2D time-frequency image suitable for Transformer attention.

Below, we synthesize an audio signal in NumPy, compute its frequency spectrum, and simulate speech classification.
"""))

    # Code Cell 4: Audio Waveform & Document Pipeline
    cells.append(("code", """# Synthetic Audio Waveform Synthesis, FFT Spectrum & Document Intelligence Pipeline
import numpy as np
import matplotlib.pyplot as plt

# 1. Synthesize 1-Second Multi-Tone Audio Signal (440 Hz 'A' note + 880 Hz harmonic)
sample_rate = 16000 # 16 kHz standard
duration = 1.0       # 1 second
t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
waveform = 0.6 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)

# Fast Fourier Transform (FFT) Frequency Analysis
fft_vals = np.abs(np.fft.rfft(waveform))
freqs = np.fft.rfftfreq(len(waveform), 1.0 / sample_rate)

# Find dominant peak frequency
peak_freq = freqs[np.argmax(fft_vals)]

# 2. Document Intelligence Chunking Pipeline (Simulated OCR text extraction)
raw_unstructured_document = \"\"\"
ACME CORP INVOICE #99421
Date: 2026-11-04
Billed To: Global Tech Logistics
Items:
1. Enterprise Cloud Subscription - $4,500.00
2. AI Inference Dedicated Gateway - $2,200.00
Total Amount Due: $6,700.00
Payment Terms: Net 30 Days.
\"\"\"

def extract_invoice_fields(doc_text: str) -> dict[str, Any]:
    \"\"\"Simulates document information extraction on unstructured textual layouts.\"\"\"
    import re
    inv_num = re.search(r"INVOICE #(\\d+)", doc_text)
    total = re.search(r"Total Amount Due: \\$([\\d,\\.]+)", doc_text)
    client = re.search(r"Billed To: ([^\\n]+)", doc_text)
    return {
        "invoice_number": inv_num.group(1) if inv_num else "UNKNOWN",
        "client": client.group(1).strip() if client else "UNKNOWN",
        "total_due_usd": float(total.group(1).replace(",", "")) if total else 0.0,
        "status": "EXTRACTED_VERIFIED"
    }

extracted_doc = extract_invoice_fields(raw_unstructured_document)

print("=" * 75)
print("AUDIO SIGNAL & DOCUMENT INTELLIGENCE AUDIT")
print("=" * 75)
print(f"Audio Sampling Rate:       {sample_rate} Hz (Duration: {duration}s, Samples: {len(waveform)})")
print(f"FFT Dominant Frequency:    {peak_freq:.1f} Hz (Identified primary harmonic)")
print(f"Extracted Invoice Data:    Invoice #{extracted_doc['invoice_number']} | Client: '{extracted_doc['client']}' | Total: ${extracted_doc['total_due_usd']:,.2f}")
print("=" * 75)

# Visualize Audio Waveform and FFT Frequency Spectrum
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
axes[0].plot(t[:400], waveform[:400], color="#1f77b4", linewidth=1.5)
axes[0].set_title("Time-Domain Audio Waveform (First 25 ms)")
axes[0].set_xlabel("Time (seconds)")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True, alpha=0.3)

axes[1].plot(freqs[:1200], fft_vals[:1200], color="#d62728", linewidth=1.5)
axes[1].set_title(f"FFT Frequency Spectrum (Peak: {peak_freq:.0f} Hz)")
axes[1].set_xlabel("Frequency (Hz)")
axes[1].set_ylabel("Magnitude")
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""))

    return cells
