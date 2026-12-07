# StudySnapAI 3.8B --- Technical Project Documentation

> **Documentation status:** This document separates facts visible in the
> supplied LM Studio screenshot and recoverable project history from
> details that have not yet been verified. It is intentionally
> conservative: it does not invent training datasets, fine-tuning runs,
> hyperparameters, or evaluation results.

## 1. Project overview

**StudySnapAI** is an AI-powered study assistant project intended to
help learners work with academic content. The broader application
concept includes capabilities such as:

-   Answering questions about study material.
-   Explaining academic concepts in accessible language.
-   Summarizing learning content.
-   Turning lecture content into structured notes.
-   Supporting question-answering over educational material.

The project history also describes a lecture-to-notes workflow using a
speech transcription service (Whisper API) and a retrieval-augmented
generation (RAG) approach. Those are application-level capabilities and
should not automatically be attributed to the local 3.8B model itself.

### Important distinction

The supplied screenshot confirms a local model entry with Llama
architecture, GGUF format, Q4_K_M quantization, and a file size of 2.32
GB. It does **not** prove that the model was trained from scratch,
fine-tuned on a custom educational dataset, or trained by the project
owner.

## 2. Confirmed model configuration

The following information is directly visible in the supplied LM Studio
screenshot.

  ----------------------------------------------------------------------------------------
  Property                            Confirmed value
  ----------------------------------- ----------------------------------------------------
  Project/model label                 `my_custom_model_gguf/Anish/EducationalAssista...`
                                      (truncated in UI)

  Model file                          `my_custom_model.Q4_K_M.gguf`

  Model format                        GGUF

  Quantization                        Q4_K_M

  Architecture shown by LM Studio     `llama`

  Domain label shown by LM Studio     `llm`

  File size on disk                   2.32 GB
  ----------------------------------------------------------------------------------------

### About the "3.8B" designation

The project is being referred to as **StudySnapAI 3.8B**. The screenshot
itself does not show the parameter count. Therefore, 3.8B is retained as
the project/model designation supplied in the conversation, but it
should be independently verified from the model configuration or
metadata before being described as an exact parameter count in formal
technical documentation.

### Model file

``` text
my_custom_model.Q4_K_M.gguf
```

The displayed model/repository label is truncated by LM Studio:

``` text
my_custom_model_gguf/Anish/EducationalAssista...
```

Do not assume the truncated portion is the complete repository name.

## 3. Architecture: Llama

The identity of the model architecture is Llama.
Llama-family language models use a decoder-only Transformer design for
autoregressive text generation.

At a high level, a decoder-only language model:

1.  Receives a sequence of input tokens.
2.  Represents those tokens as embeddings.
3.  processes the sequence through repeated Transformer blocks.
4.  Uses attention to incorporate relevant preceding context.
5.  Produces a probability distribution for the next token.
6.  Generates subsequent tokens autoregressively until a stopping
    condition is reached.

Common components in Llama-family Transformer implementations include:

-   Token embeddings.
-   Causal self-attention.
-   Feed-forward/MLP layers.
-   Normalization layers.
-   Rotary positional information (RoPE).
-   An output projection/head for next-token prediction.

**Verification note:** The screenshot confirms the architecture family,
not the exact model revision or every internal configuration value. The
precise layer count, hidden size, number of attention heads, key/value
head count, context length, vocabulary size, and tokenizer must be read
from the model's metadata/configuration. They are intentionally not
guessed here.

## 4. GGUF model format

The model is stored as a `.gguf` file.

GGUF is a model-file format used by llama.cpp-compatible inference
tools. It packages model tensors and associated metadata in a format
that supported local inference runtimes can load.

For this project, the confirmed benefits of using a GGUF build are:

-   A single model artifact that LM Studio can identify and load.
-   Compatibility with supported llama.cpp-based local inference
    workflows.
-   Support for quantized model weights.
-   Practical local deployment without requiring a hosted inference
    endpoint for every generation request.

The exact conversion tool and conversion command used for this
particular 3.8B file are not established by the available evidence.

## 5. Quantization: Q4_K_M

The screenshot explicitly reports:

``` text
Quantization: Q4_K_M
```

Q4_K_M is a 4-bit K-quantization variant used in GGUF/llama.cpp model
distributions. Quantization represents model weights using a lower-bit
representation than common full-precision formats.

### Why quantize?

Quantization is commonly used to:

-   Reduce model storage requirements.
-   Reduce memory required to load model weights.
-   Make local inference practical on more modest hardware.
-   Trade some numerical precision for lower resource consumption.

### What the screenshot establishes

-   Quantization label: `Q4_K_M`.
-   File size on disk: `2.32 GB`.

The screenshot does not provide a benchmark comparing quantized and
unquantized output quality, memory use, tokens per second, or latency.
Those should be measured rather than estimated.

## 6. Local inference with LM Studio

The screenshot is from LM Studio's model information interface. It shows
the model's Info tab and the available Load and Inference tabs.

The confirmed workflow is that the GGUF artifact is being inspected/used
in LM Studio. A local inference workflow generally consists of:

1.  Making the GGUF file available to LM Studio.
2.  Selecting the model from the local model list.
3.  Loading the model into the inference runtime.
4.  Setting inference options such as context length and generation
    limits, where supported.
5.  Sending a prompt and reviewing the generated response.

**Do not treat the workflow above as a record of exact settings used for
this screenshot.** The screenshot does not show context length, GPU
offload, CPU thread count, temperature, top-p, repeat penalty, or
generation speed for this 3.8B model.

### Hardware context from project history

The user's development machine has previously been described as:

-   16 GB system RAM.
-   NVIDIA GeForce RTX 4050 Laptop GPU.
-   6 GB GPU VRAM.
-   Windows.

This is useful deployment context, but it does not prove which device
layers or how many GPU layers LM Studio used for this particular model
run. Actual offload settings and runtime memory should be recorded from
LM Studio.

## 7. StudySnapAI application context

The broader StudySnapAI application has been described as an AI-powered
study assistant with a technology direction that includes:

-   React for the user interface.
-   Node.js and Express for backend services.
-   MongoDB for application data.
-   Whisper API for lecture-audio transcription.
-   RAG (retrieval-augmented generation) for grounding answers in
    supplied learning material.

The project concept is to convert lecture audio into useful, structured
study notes. Language selection for the transcription/notes workflow was
intended to be restricted to English and Hinglish.

### Model versus application responsibilities

It is important to distinguish the local LLM from the surrounding
application:

  -----------------------------------------------------------------------
  Layer                               Responsibility
  ----------------------------------- -----------------------------------
  StudySnapAI frontend                User interaction and presentation
                                      of study workflows

  Backend/API                         Coordinates requests and
                                      application logic

  Audio transcription                 Converts lecture audio into text;
                                      project history mentions Whisper
                                      API

  Retrieval/RAG layer                 Retrieves relevant material to
                                      provide context to a language model

  Local LLM                           Generates text based on the prompt
                                      and context it receives

  Database                            Stores application data, depending
                                      on the implemented schema
  -----------------------------------------------------------------------

The above is the documented project direction. It should not be read as
proof that every component was already integrated with the exact GGUF
model shown in the screenshot.

## 8. Earlier model configuration in project history --- keep separate

An earlier StudySnapAI setup discussed in August 2026 used a different
model:

  ---------------------------------------------------------------------------------------
  Property                            Earlier setup
  ----------------------------------- ---------------------------------------------------
  Model family                        Qwen3

  Model size                          8B

  Quantization                        Q8_0

  Format                              GGUF

  Approximate file size discussed     8.11 GiB estimate

  LM Studio identifier                `studysnapai`

  Context setting recorded            8192

  Parallel setting recorded           4

  Import destination recorded         `D:\LM Studio\Anish\StudySnapAI\StudySanpAI.gguf`

  Import method recorded              LM Studio CLI import with
                                      `--copy --user-repo Anish/StudySnapAI`
  ---------------------------------------------------------------------------------------

This is a separate historical configuration and must **not** be merged
with the current screenshot's Llama / Q4_K_M / 2.32 GB configuration.

The historical Qwen3-8B setup was recorded as successfully loaded in LM
Studio. Prior guidance for that setup emphasized preserving the original
architecture, tokenizer, weights, quantization, context settings, chat
template, and attribution when changing display branding/metadata.

## 9. What is not yet verified

The following details are not available in the screenshot or recovered
project history. They must be confirmed from source files, training
logs, model metadata, or the developer's records before being stated as
facts.

### Training and fine-tuning

-   Exact original base-model name and model-card identifier for the
    3.8B Llama model.
-   Exact model revision/checkpoint.
-   Whether the model was fine-tuned at all.
-   Whether training was full fine-tuning, LoRA, QLoRA, or another
    method.
-   Training framework and library versions.
-   Training dataset names, sources, licenses, and sizes.
-   Number of training examples and tokens.
-   Dataset cleaning, deduplication, and preprocessing steps.
-   Train/validation/test split.
-   Training epochs and batch size.
-   Learning rate, optimizer, scheduler, warm-up, and sequence length.
-   LoRA rank/alpha/dropout/target modules, if applicable.
-   Training hardware and elapsed training time.
-   Training loss and validation metrics.

### Model conversion and packaging

-   Exact source checkpoint used to produce the GGUF file.
-   Conversion script/tool and version.
-   Exact conversion command.
-   Exact quantization command and llama.cpp version.
-   Whether the 3.8B label is exact or rounded.
-   Complete model repository path and model-card details.

### Evaluation and inference

-   Standard evaluation benchmarks and scores.
-   Educational question-answering test set.
-   Hallucination/factuality evaluation.
-   Response-quality comparison against the base model.
-   Measured tokens per second and time to first token.
-   Peak RAM and VRAM use.
-   Exact LM Studio runtime settings.
-   Chat template and stop-token configuration.

### Application integration

-   Whether the 3.8B GGUF model is called directly by the StudySnapAI
    backend.
-   Whether the model is exposed through an LM Studio local server/API.
-   Whether RAG retrieval is implemented and connected to this model.
-   Whether lecture transcription, note generation, and question
    answering use the same model or different services.

## 10. Recommended reproducibility record

To make the project independently reproducible, preserve the following
information in the repository:

``` text
StudySnapAI/
├── README.md
├── model/
│   ├── model-card.md
│   ├── model-config.json
│   ├── tokenizer/
│   └── gguf/
│       └── my_custom_model.Q4_K_M.gguf
├── training/
│   ├── dataset-card.md
│   ├── preprocessing.md
│   ├── training-config.yaml
│   ├── training-logs/
│   └── evaluation/
├── inference/
│   ├── lm-studio-settings.md
│   ├── prompt-template.txt
│   └── benchmark-results.md
└── app/
    ├── frontend/
    ├── backend/
    └── rag/
```

This is a suggested documentation layout, not a claim that these exact
folders already exist.

## 11. Validation checklist

Before publishing a final technical report, verify:

-   [ ] Confirm the exact base model and model revision.
-   [ ] Confirm whether custom training or fine-tuning was performed.
-   [ ] If fine-tuned, identify the method and training configuration.
-   [ ] Document the educational dataset and its licensing.
-   [ ] Confirm the exact parameter count.
-   [ ] Record the GGUF conversion and Q4_K_M quantization commands.
-   [ ] Record LM Studio version and runtime settings.
-   [ ] Test a fixed set of educational prompts.
-   [ ] Record answer quality, latency, tokens per second, RAM, and
    VRAM.
-   [ ] Confirm whether the local model is integrated with the
    StudySnapAI application and RAG pipeline.
-   [ ] Include base-model attribution and applicable license terms.

## 12. Accurate project description for a resume

Use this wording if you want to describe only what is currently
confirmed:

> Worked on StudySnapAI, an AI-powered educational assistant, and
> prepared a local Llama-architecture language-model build in GGUF
> format with Q4_K_M quantization (2.32 GB), inspected and deployed
> through LM Studio. The broader application direction includes lecture
> transcription, structured study-note generation, and
> retrieval-augmented question answering.

If custom fine-tuning is later verified, add the exact method, dataset,
and training contribution. Do not claim training a 3.8B model from
scratch unless that is what actually happened.

## 13. Short technical summary

-   Project: StudySnapAI.
-   Current model designation: StudySnapAI 3.8B.
-   Architecture shown in LM Studio: Llama.
-   Model format: GGUF.
-   Quantization: Q4_K_M.
-   File size: 2.32 GB.
-   Local model interface: LM Studio.
-   Broader application direction: educational assistance, lecture
    transcription, structured notes, and RAG-based question answering.
-   Earlier, separate experiment: Qwen3-8B Q8_0 GGUF, loaded in LM
    Studio under the identifier `studysnapai`.

------------------------------------------------------------------------

**Final accuracy note:** The model information screenshot is evidence
for the current Llama/GGUF/Q4_K_M configuration. The earlier Qwen3-8B
configuration is historical and separate. The available records do not
establish the exact training or fine-tuning process for the current 3.8B
model. Keep that distinction in public documentation until the original
training artifacts are checked.
