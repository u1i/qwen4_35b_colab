# Qwen4 35B on a free Colab GPU

<a href="https://colab.research.google.com/github/u1i/qwen4_35b_colab/blob/main/qwen4_35b_a3b_free_t4.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

This notebook runs **Qwen4-35B-A3B**, a 35-billion-parameter open-weight model that Alibaba released in December 2026,
on the **free T4 GPU** in Google Colab. You don't need a paid account or your own hardware.
Once the model is running, you call it through an **OpenAI-compatible API**, the same interface used by OpenAI,
Anthropic and most AI tools.

![The notebook open in Colab](01.png)

---

## What you'll learn

- **Mixture of experts (MoE):** the model has 35B parameters but uses only about **3B per token**. That's why it runs fast
  and why it can fit on a small GPU at all.
- **Quantization:** at 16 bits the model would be about 70 GB. The 4-bit version used here
  ([Unsloth `UD-IQ4_XS`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) is about 20 GB.
- **llama.cpp:** the most widely used open-source engine for running models on ordinary hardware.
  `llama-server` makes any GGUF model available as an API.
- **Using the API:** chat, streaming, "thinking" mode, tool calling, structured JSON output, and image input.

## How it fits on a 15 GB GPU

The T4 has 15 GB of GPU memory, but the 4-bit model needs about 32 GB in total. Two tricks make it fit:

| Part | Size | Where it goes |
|---|---|---|
| Main model weights | 20.5 GB | Mostly GPU; the **experts of some layers stay in system RAM** (`--n-cpu-moe`) |
| "Engram" n-gram table | 11.5 GB | Stays **on disk** and is read when needed (memory-mapped) |
| Vision encoder | 0.9 GB | GPU |

Only a few experts are active for each token, so keeping some of them in RAM costs some speed, but the model still works.

---

## The notebook, step by step

| Step | What happens | Time |
|---|---|---|
| 1. Check hardware | Confirms you have a T4 GPU, enough RAM and enough disk | seconds |
| 2. Install llama.cpp | Downloads a **prebuilt** CUDA build, which avoids about an hour of compiling | ~1 min |
| 3. Understand the model | Explains MoE, quantization and the memory tricks (no code) | – |
| 4. Download the model | About 32 GB from Hugging Face, then checks that every file arrived | ~2–5 min |
| 5. Start the server | Starts `llama-server` in the background and waits until it's ready | ~2 min |
| 6. Say hello | First chat through the official `openai` Python library | |
| 7. Thinking | Turns on reasoning mode and shows the model's private "thinking" | |
| 8. Streaming | Prints the answer token by token, like a chat app | |
| 9. Tool calling | The model calls a Python function (a fake weather service) and uses the result | |
| 10. JSON output | Makes the model's output follow a JSON schema | |
| 11. Vision | Draws a picture in Python and asks the model about it | |
| 12. Exercises | Five experiments: speed vs. memory, context, temperature, building an agent, thinking vs. not | |

The download is fast because Colab's network is fast:

![Downloading 32.9 GB from Hugging Face](02.png)

Step 5 starts the server and waits until it reports that it's ready:

![The server is ready](03.png)

From Step 6 on you talk to the model through the OpenAI API:

![The first answer from Qwen4](04.png)

---

## How to use it

1. Click **Open in Colab** above (you need a Google account).
2. Go to **Runtime → Change runtime type → T4 GPU → Save**.
3. Run the cells **in order**: click ▶ or press **Shift+Enter**.
4. *Optional:* for faster downloads, add a free Hugging Face token as a Colab secret named `HF_TOKEN`
   (🔑 icon in the left sidebar).
5. When you're done: **Runtime → Disconnect and delete runtime**. Free GPU time is shared by everyone.

### Tips & troubleshooting

- **"Too many sessions":** Colab allows only one T4 at a time. Close other Colab notebooks (Runtime → Manage sessions).
- **"No GPU found":** you are on a CPU runtime. Change the runtime type to T4 GPU.
- **Download incomplete:** run the Step 4 cell again. It resumes where it stopped.
- **Session disconnected:** free sessions end after inactivity or a few hours. Start again from the top.
- **Out of GPU memory in Step 5:** raise `N_CPU_MOE` (more experts in RAM) and run the cell again.

---

## Files

| File | Purpose |
|---|---|
| `qwen4_35b_a3b_free_t4.ipynb` | The notebook |
| `build_notebook.py` | Generates the notebook (edit this, then run `python3 build_notebook.py`) |
| `01.png` – `04.png` | Screenshots |

## Credits

- Model: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen team (Alibaba), Apache-2.0
- Quantization: [Unsloth](https://unsloth.ai) ([GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF))
- Inference engine: [llama.cpp](https://github.com/ggml-org/llama.cpp)
