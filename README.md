<p align="center"><img src="docs/banner.svg" alt="weight-editor: reads and edits the weights of a language model while it runs" width="100%"></p>

<p align="center">
<img alt="status: experimental" src="https://img.shields.io/badge/status-experimental-ffa64d">
<img alt="platform: Linux" src="https://img.shields.io/badge/platform-Linux-3a7bd5">
<img alt="engine: Gufo and llama.cpp" src="https://img.shields.io/badge/engine-Gufo%20%7C%20llama.cpp-5fd0ff">
<img alt="python 3" src="https://img.shields.io/badge/python-3-8fa3cf">
<a href="https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J"><img alt="donate with PayPal" src="https://img.shields.io/badge/donate-PayPal-0070ba?logo=paypal&logoColor=white"></a>
<a href="https://discord.gg/Xqzf6Md7jb"><img alt="chat on Discord" src="https://img.shields.io/badge/chat-Discord-5865f2?logo=discord&logoColor=white"></a>
</p>

**weight-editor** changes the weights of a language model while it is running. Pick a tensor, change a number, ask the model, undo. No reload and no training, and the file on disk only changes if you export an edit to it.

<p align="center"><img src="docs/page.jpg" alt="The page of weight-editor" width="100%"></p>

<p align="center"><sub>Qwen3-4B on llama-server, on the processor.</sub></p>

<a id="about-the-method"></a>

## About the method: exploratory experimentation

The studies and tests in this repository are done by *exploratory experimentation*: they start from an initial concept, not from ready-made theory, and follow what the experiments show. You cannot reach a completely new place with a manual that already tells you what the road is like and how it works.

So you will find fanciful names and analogies inside scientific parts, sometimes for things that already have a technical name. The name shows how the idea was explored. What supports each result is the measurements, controls and limits written next to it.

## What you can do

- **Read** any tensor as numbers or as an image, straight from the memory of the engine.
- **Change** one value, a row, a block, an expert or a whole tensor: multiply, add, set, or turn off an expert.
- **Ask** the model before and after, on the same screen.
- **Undo** step by step, restore one tensor, or restore everything from the file. **Check restore** compares the weights, the answers and the state.
- **Search** weights by value, **save** an edit to use it again, and **export** it to a GGUF file.

## Quick start

You need Linux, root, Python 3 and a GGUF model already running on **Gufo** or on **llama.cpp** (`llama-server`). The program finds the engine by itself.

```
git clone https://github.com/Aero-by-AI/weight-editor
cd weight-editor
python3 -m venv venv
venv/bin/pip install -r requirements.txt
sudo venv/bin/python -u live_weights_server.py
```

Then open http://127.0.0.1:8198. To open it from another computer, start it with the networks you trust, as there is no password: `sudo PESOS_REDES=127.0.0.0/8,192.168.1.0/24 venv/bin/python -u live_weights_server.py`. To edit K-quant tensors such as Q4_K, point `PESOS_GGML` to `libggml-base.so` from llama.cpp.

With Gufo, the model is expected on `127.0.0.1:8091`; if yours differs, change `MODELO_API` in `live_weights_server.py`.

## Limits

- **It writes to the memory of another program, as root.** Use it on a machine and a model you can afford to restart.
- **llama.cpp on the processor repacks some tensors:** editing those does not change the answer. The page marks them; start the engine with `--no-repack` to edit everything.
- **A small change can disappear in a quantized tensor.** The page says how much of it was really applied.
- The experts of the last question and the concepts work only on Gufo.
- **What was tested in this separate version:** edit, answer and restore with Qwen4-35B-A3B on Gufo, on the GPU, and with Qwen3-4B on `llama-server`, on the processor. On Gufo it finds 648 of the 882 tensors of that model, the same as live-weights.

## Run the tests

```
python3 tests.py
```

They use small files made on the spot, without a model and without root.

## Credits

### Made by Josué Iñaki Pico (Aero-by-AI)

**weight-editor** is created and maintained by [Josué Iñaki Pico (Aero-by-AI)](https://github.com/Aero-by-AI). It is the **Weight editor** tab of [live-weights](https://github.com/Aero-by-AI/live-weights), with the same code and the same screen, running on its own.

### The idea behind these tools

Editing the weights of a model in real time, directly in GPU memory while it runs, is the idea by Josué Iñaki Pico (Aero-by-AI) that started all of this. It became [live-weights](https://github.com/Aero-by-AI/live-weights). Other ideas of ours in that project, with the name each one has there:

- **Partial load:** send layers from VRAM to RAM and back while the model stays loaded, or start the engine from a skeleton, a copy of the model that is almost empty, and pull in only the weights you want.
- **Agent sandbox:** a closed place where the model studies and edits its own weights.
- **Validation:** plain code, not an AI, decides whether an edit made the model better.
- **Pulse:** fix a wrong answer with the smallest change it can find, starting where touching the model helps most.
- **Steering directions:** find the direction of a behavior and turn it on or off.
- **Targeted answer edit:** change one answer and measure how far the change spreads.
- **Persistent edits:** put the chosen edits back when the model reloads.
- **Expert pruning:** cut pieces of the model for as long as harder and harder sums stay exact.
- **Tensor names:** the model names its own parts, from what breaks when each one is zeroed.
- **State map:** every test adds to a map of the model, like charting a brain.
- **Activation trace:** follow each word through the layers and see which parts of the model a question used.
- **Debugger:** stop a running model at a layer, look at its state, change it and let it go on.

In progress, not published yet:

- **A language for weights:** a programming language that compiles straight into weight edits, applied while the model is loaded.
- **Layer rotation:** turn a whole layer to shorten the way to the answer. An experiment: so far it has not improved the model.
- **Live region search:** run [Heretic](https://github.com/p-e-w/heretic) (by p-e-w, AGPL-3.0) on a model that is already loaded, to find regions such as emotions. Running it live is our idea; Heretic is not ours.

### From others

The code is our own; no third-party file was copied. The model runs on [Gufo](https://github.com/gufo-org/gufo) or on [llama.cpp](https://github.com/ggml-org/llama.cpp), which also gave the GGUF format. The Qwen team made the models it was tested on.

## Other tools by Josué Iñaki Pico (Aero-by-AI)

- [live-weights](https://github.com/Aero-by-AI/live-weights): edit the weights of a model while it is running.
- [weight-shapes](https://github.com/Aero-by-AI/weight-shapes): see the weights of a model as shapes.
- [moe-scanner](https://github.com/Aero-by-AI/moe-scanner): look inside every expert of a GGUF model without loading it.
- [weight-edits](https://github.com/Aero-by-AI/weight-edits): the editing methods as a small numpy library.
- [model-debugger](https://github.com/Aero-by-AI/model-debugger): breakpoints for a language model that is already running.
- [partial-load](https://github.com/Aero-by-AI/partial-load): decide how much of a model is really loaded, while it runs.
- [eval-mutation](https://github.com/Aero-by-AI/eval-mutation): test your tests by damaging the model on purpose.
- [gguf-diff](https://github.com/Aero-by-AI/gguf-diff): what changed between two GGUF files, tensor by tensor.
- [Learn AI](https://github.com/Aero-by-AI/Didactic-AI-Tools-Learn-AI): learn how a model works inside, with interactive 3D pages.
- [model-inspection](https://github.com/Aero-by-AI/model-inspection): everything a GGUF file says about a model.
- [layer-twins](https://github.com/Aero-by-AI/layer-twins): finds which experts of one layer match the experts of another, from the model file alone.
- [trail-map](https://github.com/Aero-by-AI/trail-map): shows how long each SSM head of a model tends to remember, from the model file alone.
- [part-cards](https://github.com/Aero-by-AI/part-cards): says what each type of tensor in a model reads, writes and computes, with the line of engine code that shows it.
- [agent-sandbox](https://github.com/Aero-by-AI/agent-sandbox): lets the model work on its own weights inside a closed box, and undoes everything at the end.

## Updates

- **30 Dec 2026:** First public version, taken from live-weights.

## Community

Questions, results and ideas are welcome on the [Live weights Discord](https://discord.gg/Xqzf6Md7jb).

## Support this project

Help me improve my lab, my experiments and these tools. Every donation goes to equipment, RAM and the electricity bill.

[![Donate with PayPal](https://img.shields.io/badge/Donate-PayPal-0070ba?style=for-the-badge&logo=paypal&logoColor=white)](https://www.paypal.com/donate?hosted_button_id=W2V4UD4SEXW6J)

**Bitcoin (BTC), Bitcoin network only:**

```
16RsnRRLSuAVhqcXRdu5DExvowZJoKYmBg
```

Send more than 0.000005 BTC: smaller amounts may not be credited.

**USDT, BNB Smart Chain (BEP20) only:**

```
0x4b8c1866b75fa5ce2c740e8a3137169c208a47a1
```

Send more than 0.01 USDT: smaller amounts may not be credited.

**USDT, Tron (TRC20) only:**

```
TPh1GhLk9bC9vWNHUDiBszjtZwGUcE8ZvG
```

Send more than 0.01 USDT: smaller amounts may not be credited.

## License

[AGPL-3.0](LICENSE). Copyright (C) 2026 Josué Iñaki Pico (Aero-by-AI).
