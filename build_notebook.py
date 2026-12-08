#!/usr/bin/env python3
"""Builds qwen4_35b_a3b_free_t4.ipynb from the cell list below. Edit here, then re-run:
    python3 student/build_notebook.py
"""
import json, os

GITHUB_REPO = os.environ.get("GITHUB_REPO", "u1i/qwen4_35b_colab")  # set before publishing
NB_PATH = "qwen4_35b_a3b_free_t4.ipynb"

cells = []
def md(s):   cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

# ---------------------------------------------------------------------------------------------
md(f"""
# Qwen4 35B: Run a 35-billion-parameter AI model on a free Colab GPU

<a href="https://colab.research.google.com/github/{GITHUB_REPO}/blob/main/{NB_PATH}" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

In this notebook you will download **Qwen4-35B-A3B** — an open-weight model released by Alibaba in December 2026 —
and run it yourself on the **free T4 GPU** that Google Colab gives every user. Then you'll talk to it through the same
API that OpenAI, Anthropic and most AI tools use.

**What you'll learn**
1. What a *mixture-of-experts* (MoE) model is, and why that lets a 35B model run on a small GPU
2. What *quantization* is (why "4-bit" makes a model 4× smaller)
3. How to run a model with **llama.cpp**, the most popular open-source inference engine
4. How to call a model through an **OpenAI-compatible API**: chat, streaming, "thinking", tool calling, JSON output and images

**Before you start**
- Go to **Runtime → Change runtime type** and choose **T4 GPU**. Click **Save**.
- Run the cells **in order**, top to bottom (click ▶ or press **Shift+Enter**).
- Total setup time: about **10–15 minutes** (mostly downloading ~32 GB).
- Free Colab sessions end after a period of inactivity or a few hours. If that happens, just start again from the top.
""")

md("""
## Step 1 — Check your hardware

Every Colab runtime is a virtual machine in a Google data centre. Let's see what we got.
You should see a **Tesla T4** with about **15 GB** of GPU memory (called *VRAM*).
""")
code(r"""
import shutil, subprocess, os

gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
ram_gb  = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
disk_gb = shutil.disk_usage("/content").free / 1e9

print(f"GPU : {gpu or 'NONE - go to Runtime > Change runtime type > T4 GPU'}")
print(f"RAM : {ram_gb:.1f} GB")
print(f"Disk: {disk_gb:.0f} GB free")
print(f"CPUs: {os.cpu_count()}")

assert gpu, "No GPU found. Select Runtime > Change runtime type > T4 GPU, then run this cell again."
assert disk_gb > 40, "Not enough disk space: you need about 40 GB free."
""")

md("""
## Step 2 — Install llama.cpp

[**llama.cpp**](https://github.com/ggml-org/llama.cpp) is an open-source program that runs language models efficiently
on ordinary hardware. It reads models in the **GGUF** file format and includes `llama-server`, a small web server that
speaks the OpenAI API.

Compiling llama.cpp ourselves would take about an hour on a free runtime, so we download a ready-made (pre-compiled)
version for Linux + NVIDIA GPUs from the official releases page instead.
""")
code(r"""
LLAMA_BUILD = "b13042"   # pinned version (Dec 2026) - known to support Qwen4
url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/llama-{LLAMA_BUILD}-bin-ubuntu-cuda-12.8-x64.tar.gz"

!mkdir -p /content/llama && cd /content/llama && wget -q --show-progress -O llama.tgz "$url" && tar xzf llama.tgz && rm llama.tgz
LLAMA_SERVER = subprocess.run("find /content/llama -name llama-server -type f", shell=True,
                              capture_output=True, text=True).stdout.split()[0]
LLAMA_DIR = os.path.dirname(LLAMA_SERVER)
os.environ["LD_LIBRARY_PATH"] = LLAMA_DIR + ":" + os.environ.get("LD_LIBRARY_PATH", "")
!"$LLAMA_SERVER" --version 2>&1 | tail -2
""")

md("""
## Step 3 — Understand the model before we download it

**Qwen4-35B-A3B** — the name tells you a lot:

| Part | Meaning |
|---|---|
| **35B** | 35 billion parameters (the numbers the model learned during training) |
| **A3B** | only ~**3 billion are Active** for each word it generates |

### Mixture of experts (MoE)
Instead of one huge network, most layers contain **256 small "expert" networks**. For every token (≈ word piece),
a tiny *router* picks just a handful of experts to use. So the model *knows* as much as a 35B model, but each step
*costs* about as much as a 3B model. That's why it's fast.

### Quantization
Each parameter is normally stored as a 16-bit number (2 bytes) → 35B × 2 bytes ≈ **70 GB**. Far too big.
*Quantization* stores each number with fewer bits. At **~4 bits** the model shrinks to about **20 GB** with only a small
loss in quality. We'll use the `UD-IQ4_XS` 4-bit version made by [Unsloth](https://unsloth.ai).

### But our GPU only has 15 GB…
Two tricks make it fit:
1. **The "engram" table stays on disk.** Qwen4 has an 11.5 GB lookup table of word combinations that it only reads a
   little of at a time, so llama.cpp reads it from disk when needed instead of loading it into memory.
2. **Some experts live in normal RAM.** We keep most of the model on the GPU and put the experts of a few layers in the
   computer's regular memory, where the CPU processes them. Because only a few experts are used per token, this costs
   some speed but works well.
""")

md("""
## Step 4 — Download the model (~32 GB, about 5–10 minutes)

We download from [Hugging Face](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), the main website for sharing AI models.

*Optional:* downloads can be faster with a free Hugging Face token. In Colab, click the 🔑 **Secrets** icon in the left
sidebar, add a secret named `HF_TOKEN` with your token, and allow this notebook to access it. Without it, the download
still works.
""")
code(r"""
!pip install -q -U "huggingface_hub[hf_xet]"

try:  # use the HF_TOKEN Colab secret if the student added one
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    print("Using your HF_TOKEN secret.")
except Exception:
    print("No HF_TOKEN secret found - downloading anonymously (that's fine).")

MODEL_DIR = "/content/qwen4"
# Note: every pattern needs its own --include. A bare filename would make hf download ignore --include.
!hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --include "mmproj-F16.gguf" --local-dir {MODEL_DIR}

import glob
shards = sorted(glob.glob(f"{MODEL_DIR}/UD-IQ4_XS/*.gguf"))
for f in shards + [f"{MODEL_DIR}/mmproj-F16.gguf"]:
    print(f"{os.path.getsize(f)/1e9:5.1f} GB  {os.path.basename(f)}")
assert len(shards) == 2 and os.path.exists(f"{MODEL_DIR}/mmproj-F16.gguf"), \
    "Download incomplete - run this cell again (it resumes where it stopped)."
print("Download complete.")
""")

md("""
## Step 5 — Start the model server

This starts `llama-server` in the background. Important settings:

| Setting | What it does |
|---|---|
| `-ngl 99` | put all layers on the GPU… |
| `--n-cpu-moe N` | …except the **experts** of the first *N* layers, which stay in RAM (this is how 20 GB fits in 15 GB) |
| `-c 16384` | the *context window*: how many tokens of conversation the model can see at once |
| `-ctk q8_0 -ctv q8_0` | store the model's working memory (*KV cache*) in 8-bit to save space |
| `--mmproj` | the image encoder that lets the model see pictures |
| `--jinja` | use the model's own chat template (needed for tool calling) |

Loading takes about a minute. The cell waits until the server says it is ready.
""")
code(r"""
import time, urllib.request

N_CPU_MOE = 14       # experts of this many layers stay in RAM. Lower = faster but needs more VRAM.
CONTEXT   = 16384    # context window in tokens

model_file  = f"{MODEL_DIR}/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
cmd = [LLAMA_SERVER, "--model", model_file, "--mmproj", f"{MODEL_DIR}/mmproj-F16.gguf",
       "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
       "-ngl", "99", "--n-cpu-moe", str(N_CPU_MOE),
       "-c", str(CONTEXT), "-np", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
       "--jinja", "--alias", "qwen4", "--host", "127.0.0.1", "--port", "8000"]
server = subprocess.Popen(cmd, stdout=open("/content/server.log", "w"), stderr=subprocess.STDOUT)

for i in range(300):
    try:
        if b"ok" in urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2).read():
            print(f"Server ready after {i*2} s"); break
    except Exception:
        pass
    if server.poll() is not None:
        print("Server stopped! Last lines of the log:"); print(open("/content/server.log").read()[-3000:]); break
    time.sleep(2)

!nvidia-smi --query-gpu=memory.used,memory.total --format=csv
""")

md("""
## Step 6 — Say hello

`llama-server` speaks the **OpenAI API**. That means we can use the official `openai` Python library —
the same code works with OpenAI's servers, other providers, or our own model. We just point `base_url`
at our server. (No real API key is needed, but the library requires *something*.)

Qwen4 is a **thinking model**: by default it first reasons privately, then answers. For quick questions we
turn thinking off with `reasoning_effort="off"`.
""")
code(r"""
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="not-needed")

def ask(question, think=False, **kwargs):
    extra = {} if think else {"reasoning_effort": "off"}
    t = time.time()
    r = client.chat.completions.create(
        model="qwen4",
        messages=[{"role": "user", "content": question}],
        temperature=1.0 if think else 0.7, top_p=0.95 if think else 0.8,
        extra_body={"top_k": 20, **extra}, **kwargs)
    tokens = r.usage.completion_tokens
    print(r.choices[0].message.content)
    print(f"\n[{tokens} tokens in {time.time()-t:.1f} s = {tokens/(time.time()-t):.1f} tokens/s]")
    return r

ask("Explain in three sentences what a GPU is, for a 12-year-old.");
""")

md("""
## Step 7 — Let it think

Now with thinking **on**. The model's private reasoning comes back separately in `reasoning_content`,
so you can look at *how* it reached its answer.
""")
code(r"""
r = ask("A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
        "How much does the ball cost?", think=True, max_tokens=2000)

print("\n----- the model's thinking -----")
print(getattr(r.choices[0].message, "reasoning_content", None) or "(none returned)")
""")

md("""
## Step 8 — Streaming

Chat apps show the answer word by word as it is generated. That's called **streaming**.
""")
code(r"""
stream = client.chat.completions.create(
    model="qwen4", stream=True,
    messages=[{"role": "user", "content": "Write a short poem about learning to code."}],
    temperature=0.7, top_p=0.8, extra_body={"top_k": 20, "reasoning_effort": "off"})
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
""")

md("""
## Step 9 — Tool calling: letting the model use your functions

A model can't check today's weather by itself. But we can *describe* a function to it, and it will reply with a
**request to call that function** with the right arguments. Our code runs the function and sends the result back.
This is the basis of every "AI agent".
""")
code(r"""
import json

def get_weather(city):                     # a fake weather service for the demo
    return {"city": city, "temperature_c": 31, "condition": "humid, thunderstorms later"}

tools = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]

messages = [{"role": "user", "content": "Should I bring an umbrella in Singapore today?"}]
r = client.chat.completions.create(model="qwen4", messages=messages, tools=tools,
                                   temperature=0.7, top_p=0.8, extra_body={"top_k": 20, "reasoning_effort": "off"})
call = r.choices[0].message.tool_calls[0]
print("The model asked to call:", call.function.name, call.function.arguments)

# run the function, give the model the result, and let it answer
result = get_weather(**json.loads(call.function.arguments))
messages += [r.choices[0].message, {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)}]
r = client.chat.completions.create(model="qwen4", messages=messages, tools=tools,
                                   temperature=0.7, top_p=0.8, extra_body={"top_k": 20, "reasoning_effort": "off"})
print("\nFinal answer:", r.choices[0].message.content)
""")

md("""
## Step 10 — Structured output (JSON)

Programs need data in a fixed format, not prose. We can give the server a **JSON schema**, and it forces the model's
output to match it exactly.
""")
code(r"""
schema = {"type": "object",
          "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
                         "city": {"type": "string"}, "hobbies": {"type": "array", "items": {"type": "string"}}},
          "required": ["name", "age", "city", "hobbies"]}

r = client.chat.completions.create(
    model="qwen4",
    messages=[{"role": "user", "content": "Extract the details: 'Aiko is 19, studies in Osaka and loves climbing and jazz.'"}],
    response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": schema}},
    temperature=0.7, top_p=0.8, extra_body={"top_k": 20, "reasoning_effort": "off"})
data = json.loads(r.choices[0].message.content)
print(data)
print("Age + 1 =", data["age"] + 1, " <- it's real data now, not text")
""")

md("""
## Step 11 — Vision: show it a picture

Qwen4 is *multimodal*: it can read images. We draw a simple picture with Python and ask the model about it.
Try replacing it with your own image (upload one with the 📁 Files sidebar and change the path).
""")
code(r"""
import base64, io
from PIL import Image, ImageDraw

img = Image.new("RGB", (320, 200), "white")
d = ImageDraw.Draw(img)
d.rectangle([20, 40, 120, 160], fill="red")
d.ellipse([150, 50, 250, 150], fill="blue")
d.polygon([(270, 160), (300, 40), (315, 160)], fill="green")
display(img)

buf = io.BytesIO(); img.save(buf, format="PNG")
image_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

r = client.chat.completions.create(
    model="qwen4",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "What shapes and colours do you see, from left to right?"},
        {"type": "image_url", "image_url": {"url": image_url}}]}],
    temperature=0.7, top_p=0.8, extra_body={"top_k": 20, "reasoning_effort": "off"})
print(r.choices[0].message.content)
""")

md("""
## Step 12 — Exercises

1. **Speed vs. memory.** Change `N_CPU_MOE` in Step 5 (try 10 and 18), restart the server (run the cell below first to
   stop it), and compare tokens/s and GPU memory. Why does the speed change? What happens if you go too low?
2. **Context.** What is a context window? Paste a long text (e.g. a Wikipedia article) and ask questions about it.
   What happens when the text is longer than `CONTEXT` tokens?
3. **Temperature.** Ask the same creative question five times with `temperature=0.2` and five times with `1.2`.
   What changes?
4. **Build an agent.** Add a second tool (e.g. a calculator or a fake "search_library_catalog") and ask a question that
   needs both tools.
5. **Compare.** Ask a tricky logic question with `think=False` and `think=True`. When is thinking worth the extra time?
""")
code(r"""
# Stop the server (run this before restarting it with different settings)
server.terminate(); server.wait(); print("Server stopped.")
""")

md("""
## When you're done

Free GPU time is shared by everyone, so please release it: **Runtime → Disconnect and delete runtime**.

### Where to go next
- The same model on a bigger GPU (all of it on the GPU, no experts in RAM) is about 2–3× faster.
- `llama-server` also has a built-in chat web page; on your own computer you can open it at `http://localhost:8000`.
- Try other GGUF models from Hugging Face. Look for one whose file size fits your GPU + RAM.
""")

# ---------------------------------------------------------------------------------------------
nb = {"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), NB_PATH)
for c in nb["cells"]:  # nbformat wants source as a list of lines
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
json.dump(nb, open(out, "w"), indent=1, ensure_ascii=False)
print("wrote", out, f"({len(cells)} cells)")
