# Section F · MLLM Deployment

এই section-এর প্রশ্ন: **একটি ছবি দিলে কি service সঠিক উত্তর দেয়, ব্যবহারকারী কতক্ষণ অপেক্ষা করেন, আর একই GPU-তে দ্বিতীয় request এলে কী হয়?** একই ফুলের ছবি দিয়ে notebook, FastAPI, streaming আর vLLM—চার জায়গায় উত্তর নেওয়ায় প্রতিটি নতুন স্তর কী বদলেছে বোঝা গেছে।

**কাজের অবস্থা:** Day 1–5-এর inference, validation, streaming, cancellation ও vLLM ফল পাওয়া গেছে। Day 6-এর Dockerfile, mount, tests ও benchmark-এর পদ্ধতি দেওয়া হয়েছে; GPU container থেকে prediction বা final benchmark-এর ফল এখনও রিপোর্ট করা হয়নি। নিচে কোনো notebook-এর সংখ্যাকে Docker-এর ফল হিসেবে দেখানো হয়নি।

## ১ মিনিটে পুরো section

| প্রশ্ন | যে ধারণাটি মনে করবে |
|---|---|
| GPU-তে model ধরবে? | Weight precision, visual-token budget এবং KV cache—তিনটিই memory-তে প্রভাব ফেলে। |
| ছোট JPEG পাঠালেই inference সস্তা? | Upload bytes, decoded pixels আর model-এর visual tokens তিনটি আলাদা সংখ্যা। |
| পরের token দ্রুত আসে কীভাবে? | Prefill-এ context process হয়; decode-এ KV cache আগের tokens-এর তৈরি করা keys/values ফের ব্যবহার করে। |
| একসঙ্গে কাজ দিলে লাভ? | Throughput দিয়ে server-এর লাভ; request latency দিয়ে একজনের অপেক্ষা মাপো। |
| Stream সফল বুঝব কীভাবে? | প্রথম লেখা আসা শুরু হওয়া বোঝায়। আমাদের API-তে `done` এলে উত্তর সম্পূর্ণ। |
| কোথায় কোন service? | Receipt-এর নিয়ম ও schema: আমাদের FastAPI। সাধারণ image chat ও scheduling: vLLM। Docker হলো service চালানোর packaging। |

## Day 1 · Precision ও ছবির budget

**Weight storage আর runtime memory আলাদা।** NF4-এ নির্বাচিত weights 4-bit-এ থাকে; matrix multiplication-এ আলাদা compute dtype ব্যবহার করা যায়। পুরো model, image inputs, activations, KV cache ও temporary buffers সব 4-bit হয়ে যায় না। Model load করার পরের memory আর request চলার সর্বোচ্চ memory তাই আলাদাভাবে মাপি।

তোমার setup-এ 8-bit model load হওয়ার পর **2.284 GiB**, NF4-এ **1.557 GiB** allocated ছিল। দুই mode-এই ৩০০টি linear module quantized হয়েছিল, যার ১০৪টি vision অংশে। এই GPU ও উদাহরণগুলোতে NF4 দ্রুত ছিল; অন্য GPU বা workload-এ আবার মাপতে হবে।

**একই ছবি তিন রকম খরচ তৈরি করে:**

1. **Upload bytes:** network ও upload limit-এর বিষয়। সংক্ষিপ্ত JPEG বড় resolution লুকিয়ে রাখতে পারে।
2. **Decoded pixels:** মূল ছবির width × height। GPU-তে যাওয়ার আগেই CPU memory ও image decoding-এর জন্য গুরুত্বপূর্ণ।
3. **Visual tokens:** processor resize করে patches বানায়, model কিছু patches merge করে। এই চূড়ান্ত visual positions-ই LLM context-এর অংশ। একই ফাইলকে আলাদা processor budget দিলে token সংখ্যা বদলায়।

**নিজের উদাহরণ:** ফুলের রং ১১৭ ও ৩০০ visual tokens—দুই ক্ষেত্রেই ঠিক। Receipt `X51005442375`-তে ১১৭ tokens-এ দুই precision-ই total ভুল করেছে; ৭৩৬-এ total ঠিক হলেও তিনটি field একসঙ্গে ঠিক হয়নি। তাই VQA-তে compact budget (cap ১২৮), receipt-এ detail budget (cap ৭৬৮) দিয়ে শুরু করেছিলে। **Cap আর actual count এক নয়।** বাজেট ঠিক করতে schema pass-এর পাশাপাশি যে ছোট লেখাটা দরকার, সেটি পড়া যাচ্ছে কি না দেখো।

## Day 2 · KV cache ও batching

**Prefill:** model প্রথমবার পুরো প্রশ্ন ও visual context পড়ে। **Decode:** ইতিমধ্যে পাওয়া context ব্যবহার করে পরের token তৈরি করে। Cache না থাকলে পরবর্তী step-এ আগের অংশের অনেক হিসাব আবার হয়। Cache চালু রাখলে সেই পুনরাবৃত্তি কমে, তবে keys ও values রাখতে memory লাগে। এটি আগের request-এর তৈরি উত্তর মুখস্থ করে রাখার ব্যবস্থা নয়।

একই input ও **একই ২৪টি output tokens**: cache on-এ **১.৮৪ s**, off-এ **১০.৪২ s**। প্রায় **৫.৭ গুণ** সময়ের পার্থক্য; on-এ peak ছিল ১.৭২৯ বনাম off-এ ১.৬৯৯ GiB। Token count ও token IDs মেলানোর কারণ: একটি run ছোট উত্তর দিয়ে আগে শেষ করে ফেললে তুলনাটা cache-এর প্রভাব দেখাত না।

**Batch size 2** মানে দুজনের স্বাধীন প্রশ্ন → দুটি উত্তর। **এক prompt-এ দুই ছবি** মানে দুটি ছবি নিয়ে একটি প্রশ্ন → একটি উত্তর। Batched generation-এ প্রতিটি উত্তর তার `request_id`-এর সঙ্গে ফেরত দাও।

ফুলের prompt ৩২১ tokens, receipt-এর ৮২৪। একই batch-এ ছোটটির বাঁয়ে **৫০৩টি padding slot** বসেছিল। Attention mask model-কে জানায় কোনটি padding। Transformers-এর এই decoder-only batched output থেকে নতুন উত্তর নেওয়ার সময় পুরো batch-এর padded input width বাদ দিয়েছিলে:

```python
prompt_width = inputs["input_ids"].shape[1]  # এই batch-এ 824
new_ids = output_ids[:, prompt_width:]       # ফুলের জন্যও 321 থেকে কাটবে না
```

তোমার request list-এ batch ১/২/৪-এ throughput ছিল **০.৫৪০ / ০.৪১০ / ০.৭১৬ req/s**। Batch ৪-এ সর্বোচ্চ throughput, সঙ্গে সর্বোচ্চ peak memory (**২.১৪৯ GiB**)। Batch ২ যে ধীর হয়েছিল তার সম্ভাব্য কারণ অসমান prompt ও উত্তর; এক run থেকে padding-ই একমাত্র কারণ বলা যায় না। একই দৈর্ঘ্যের request একত্র করে পুনরায় মাপা যায়।

## Day 3 · FastAPI: inference-কে service বানানো

একটি request অনুসরণ করো: **upload → file ও pixels যাচাই → processor → context budget যাচাই → generation → response যাচাই**। Processor-এর `input_ids`-এ image positions আগেই আছে; context budget-এ সেগুলো দ্বিতীয়বার যোগ কোরো না। Prompt-এর পরে যত tokens তৈরি করতে দিচ্ছ, তাদের জন্যও জায়গা রাখতে হবে।

| ফল | আমাদের service-এ এর মানে |
|---|---|
| Flower → `200`, `Yellow` | Notebook-এর উত্তর API-তেও মিলেছে। ১৩৮ input tokens-এর **মধ্যেই** ১১৭ visual tokens; নতুন output ২ tokens। |
| Corrupt JPEG → `400` | নাম বা MIME যথেষ্ট নয়; bytes থেকে বৈধ ছবি decode হচ্ছে কি না দেখো। |
| >৫ MiB upload অথবা >৮ মিলিয়ন decoded pixels → `413` | দুটো আলাদা limit। Byte limit পার হলেও pixel limit-এ আটকাতে পারে। |
| `max_new_tokens=129` → `422` | এই service সর্বোচ্চ ১২৮টি নতুন token অনুমোদন করে। |
| GPU ব্যস্ত → `503` | আমাদের এক-slot FastAPI design-এ পরের generation সঙ্গে সঙ্গে শুরু হয় না; busy ফেরানোর নিয়ম। |
| Receipt output parse/schema ব্যর্থ → `502` | ফাইল গ্রহণযোগ্য হলেও model-এর output ব্যবহারযোগ্য না-ও হতে পারে। |

**Model lifecycle:** startup-এ model ও processor একবার load; প্রতি request-এ নয়। এক GPU-তে এক worker ও এক generation slot দিয়ে শুরু করেছি। সাধারণ VQA-তে base path, receipt-এ নির্ধারিত prompt ও adapter। একই model-এ adapter enable/disable করলে পাশাপাশি requests যেন একে অন্যের mode না বদলায়, তাই generation জুড়ে slot ধরে রাখি।

**Receipt-এর তিন বিচার:** raw text সরাসরি JSON কি? অনুমোদিত fence cleanup-এর পরে `company/date/total` ঠিক type-এ আছে কি? সবশেষে **ছবি অনুযায়ী মান** ঠিক কি? `"total": "8.00"` একটি বৈধ string; reference `"8.50"` হলে API usable হলেও extraction ভুল। Section D/E-এর adapter অন্য precision-এ চালালে সেই আগের accuracy নতুন deployment-এর প্রমাণ নয়।

## Day 4 · Streaming: লেখা দেখানো, শেষ হওয়া ও থামানো

Day 3-এর `generate_one()`-ই ব্যবহৃত হয়েছে। Generation worker উত্তর বানায়; streamer পাঠযোগ্য text queue-তে দেয়; HTTP route অংশগুলো client-এ পাঠায়। Client প্রতিটি `text` আগেরটির পাশে বসায়। যোগ করার আগে প্রতিটি chunk-এ `strip()` দিলে মাঝের প্রয়োজনীয় space চলে যেতে পারে।

| তোমার flower run | কী শিখলে |
|---|---|
| প্রথম দৃশ্যমান লেখা **০.২৪২ s** | Client তখন পড়া শুরু করতে পেরেছে। Streamer কয়েকটি token জমিয়ে text দিতে পারে; একে token-level TTFT বলব না। |
| সাধারণ উত্তর **৪.১৯৯ s**; stream শেষ **৫.১৩২ s** | ব্যবহারকারী আগে পড়া শুরু করেছেন, যদিও এই run-এ পুরো stream শেষ হয়েছে পরে। |
| **৬০ text chunks**, final text একই | Chunk সংখ্যা output token সংখ্যা নয়। চূড়ান্ত উত্তর কী দাঁড়াল তাও পরীক্ষা করতে হবে। |

**কেন `text / done / error` আলাদা?** Timeout test-এ প্রথমে “The”, তারপর stream-এর মধ্যে `error` event-এ code ৫০৪ এসেছে। HTTP response শুরু হয়ে গেলে এই event আগের HTTP status বদলায় না। তাই প্রথম text দেখে কাজ সম্পূর্ণ ঘোষণা করা যাবে না। Receipt-এর partial JSON-ও final fields হিসেবে ফেরত দিই না।

**Disconnect-এর দুই প্রমাণ:** `stream_stop: disconnect` log দেখায় worker থামার signal পেয়েছে; পরের flower request-এ `200` দেখায় GPU আবার কাজ নিচ্ছে। Client চলে গেছে বলেই GPU-র চলমান কাজ শেষ হয়েছে ধরে নিও না। Worker generation থেকে বের হলে slot ছাড়বে।

## Day 5 · vLLM ও OpenAI-compatible client

FastAPI service-এ তুমি request validation ও error-এর নিয়ম লিখেছিলে। vLLM server নিজে model চালায়, KV cache পরিচালনা করে এবং আসা request কোন step-এ একসঙ্গে process হবে তা schedule করতে পারে। **Static batching**-এ তুমি আগে batch বানাও; **continuous batching**-এ active requests বদলালে engine চলতি কাজের মধ্যে নতুন request নিতে পারে।

```python
client = OpenAI(base_url="http://127.0.0.1:8020/v1", api_key="local")
# সাধারণ উত্তর: reply.choices[0].message.content
# streaming:    chunk.choices[0].delta.content
```

`base_url` ঠিক করে request কোথায় যায়। এখানে SDK নিজের Colab runtime-এর Qwen-কে ডেকেছে; OpenAI model চালেনি। Base64 শুধু image bytes-কে JSON-এ বহনের উপযোগী করে। Day 4-এর নিজস্ব `/predict/stream` আর Day 5-এর `/v1/chat/completions` একই কাজের ভিন্ন interface।

**তোমার ছোট পরীক্ষা:** একই 2B **FP16** base, একটি ছবি/request, video বন্ধ, context cap ২,০৪৮, একসঙ্গে সর্বোচ্চ দুটি sequence। Flower-এর সাধারণ উত্তরে ৪৩ output tokens, stream-এর final text মিলে গেছে।

| Client concurrency | সফল | গড় request latency | সফল requests/sec |
|---:|---:|---:|---:|
| ১ | ৪/৪ | ১.৬৭৮ s | ০.৫৯৬ |
| ২ | ৪/৪ | ৩.২৯৩ s | ০.৬০৬ |

Throughput প্রায় **১.৭%** বেড়েছে, কিন্তু ব্যবহারকারীর গড় অপেক্ষা প্রায় **৯৬%** বেড়েছে। এই চারটি একই ধরনের request-এ interactive chat-এর জন্য concurrency ১ দিয়ে শুরু করার যুক্তি আছে। ভিন্ন traffic-এ আবার মাপবে। Day 2-এর static batch ৪-এর ফলের সঙ্গে এর বিরোধ নেই: engine, precision, workload এবং “কতজন একসঙ্গে পাঠাচ্ছে” বনাম “কয়টি এক batch-এ”—সব একই পরীক্ষা নয়।

## Day 6 · Docker: কী যাচাই করলে deployment প্রমাণিত হবে?

**Docker image** হলো app ও dependencies-এর প্যাকেজ। **Container** হলো সেটির চলমান instance। **Named volume**-এ model cache রাখলে container বদলালেও downloaded weights থাকে। **Read-only bind mount** দিয়ে বাইরে রাখা recipe ও adapter container-কে পড়তে দাও। Model ভারী বলেই প্রতিবার app rebuild-এর সময় weights image-এ কপি করার দরকার হয় না।

| ক্রম | পরীক্ষা | কী প্রমাণ করে |
|---:|---|---|
| ১ | Host-এ `nvidia-smi`; তারপর `docker run --rm --gpus all ubuntu nvidia-smi` | প্রথমটি host-এর GPU দেখে; দ্বিতীয়টি container-এর GPU access পরীক্ষা করে। |
| ২ | Recipe + adapter mount; server চালু; `/health` | App শুরু হয়েছে। এটাই inference বা extraction correctness-এর প্রমাণ নয়। |
| ৩ | **Host port ৮০৩০**-এ flower, corrupt JPEG, একটি পরিচিত receipt | যথাক্রমে real inference, error handling, structured response। Receipt values আলাদা করে reference দিয়ে দেখো। |
| ৪ | একই port-এ description stream ও terminal `done` | Container-এর streaming path শেষ পর্যন্ত কাজ করেছে। |
| ৫ | Warm-up বাদ দিয়ে fixed requests; latency, সফল req/s, failures, sampled GPU memory লেখো | বাস্তবে এই deployment-এ ব্যবহারকারীর অপেক্ষা ও resource cost কত। |

**ঠিকানা মনে রাখো:** এই unit-এ Day 3–4 FastAPI `8010`, Day 5 vLLM `8020`, Day 6 Docker-এর host port `8030` → container port `8000`। `127.0.0.1` সবসময় client যে machine-এ চলছে সেই machine। Colab client আর Docker host আলাদা হলে একই localhost address দিয়ে তাদের জোড়া যাবে না।

**এখনকার সঠিক status:** GPU container verification **pending**। Host না পেলে আগের সফল inference ও vLLM results ব্যবহারযোগ্য থাকে; Docker benchmark-এর ঘরে সংখ্যা বসবে চালানোর পরে।

## Benchmark কীভাবে পড়ব?

| Metric | হিসাব বা অর্থ | যে ভুলটি এড়াব |
|---|---|---|
| E2E latency | Client request শুরু → final usable response | Model load time মিশিয়ে দেওয়া |
| First visible chunk | Request শুরু → প্রথম পড়ার মতো লেখা | HTTP headers আসা বা token-level TTFT বলে চালানো |
| P50 / P95 | মাঝামাঝি / ধীর দিকের request latency | অল্প sample-এর P95-কে স্থায়ী service guarantee বলা |
| সফল req/s | সফল request সংখ্যা ÷ পুরো run-এর wall time | `503` বাদ দিয়ে failure rate গোপন করা |
| Output tok/s | নতুন output tokens ÷ ঘোষিত সময় | এক জায়গায় `generate()` time, অন্য জায়গায় E2E wall time দিয়ে সরাসরি তুলনা |
| VRAM | PyTorch peak allocated বনাম `nvidia-smi`-তে দেখা device memory | Cached/reserved memory ও অন্য process-সহ device reading-কে tensor peak বলা |

**Fair comparison:** একই GPU-তে একবারে একটি server; একই checkpoint/revision, adapter state, precision, images, prompt, processor budget, output cap ও concurrency। Warm-up বাদ দাও, actual output length রাখো। গুরুত্বপূর্ণ ফল: **আমাদের FastAPI NF4 বনাম vLLM FP16 তুলনা দুইটি setup-এর তুলনা। শুধু engine-এর লাভ জানতে দুটিকেই matching precision-এ মাপতে হবে।**

## সমস্যা দেখলে কোথা থেকে শুরু করব?

- **GPU out of memory:** আগের server এখনও GPU ধরে আছে কি? তারপর active sequences, context ও visual-token budget দেখো। Receipt-এর budget কমালে total আবার evaluate করো।
- **Container চলে না:** `docker logs` → GPU visible কি → recipe/adapter path container-এর *ভেতর* থেকে মেলে কি → package/CUDA versions। Client code বদলে startup error ঠিক হবে না।
- **Stream একসঙ্গে paragraph দেখায়:** client আসলেই streaming mode-এ পড়ছে কি? প্রথম non-empty chunk-এর timestamp নাও; ২-token “Yellow” দিয়ে streaming বোঝা কঠিন।
- **Valid JSON, ভুল total:** service response-এর সঙ্গে reference মিলিয়ে দেখো। Format ঠিক করতে parser লাগে; কোন amount final total সেটি বাছতে model-এর prediction ও ছবি পরীক্ষা করতে হয়।

## Interview-তে নিজের কাজ দিয়ে উত্তর

**“How did you choose the serving configuration?”**  
“I tested the same inputs under controlled settings. On my T4, NF4 used less memory, but reducing the image budget made a receipt total wrong. I picked a compact budget for simple image questions and kept more detail for receipts.”

**“Did streaming make the model faster?”**  
“The first visible text arrived in about 0.24 seconds, but the stream finished in 5.13 seconds versus 4.20 without streaming. In that run the user could start reading sooner, even though the full answer took longer.”

**“Would you increase concurrency?”**  
“On four requests per setting, going from one to two concurrent requests barely changed throughput and nearly doubled mean latency. I would start at one for interactive use and retest with realistic traffic.”

**কোডে ফিরতে:** `01_loading_cache_and_batching.ipynb` → memory, cache ও batching; `02_api_and_streaming_client.ipynb` + `app.py` → validation, worker ও streaming; `03_engine_and_deployment_benchmark.ipynb` + `deploy/Dockerfile` → vLLM, container ও benchmark।

## ঐচ্ছিক: Looped Transformer — এক মিনিটের স্মারক

একই Transformer block-এর **একই learned weights** দিয়ে hidden state কয়েকবার update করা যায়: `h = block(h)`। পরের loop আগের loop-এর পরিবর্তিত state পায়। একটি block চারবার চালালে ওই block-এর parameters এক সেটই থাকে, computation হয় চারবার। এই internal steps চারটি নতুন output token বোঝায় না। Recurrence-এর জন্য তৈরি model-এ loop count বদলে fixed প্রশ্নে quality ও latency পাশাপাশি মেপে দেখবে; বেশি loop-এ সঠিকতার নিশ্চয়তা নেই। এটি Section F-তে চালানো Qwen service-এর কোনো toggle ছিল না।

**আরও পড়তে:** [Recurrent-depth language model: Geiping et al.](https://arxiv.org/abs/2502.05171) · [Hugging Face: KV cache](https://huggingface.co/docs/transformers/en/kv_cache) · [vLLM: Qwen3-VL serving recipe](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen3-VL.html) · [NVIDIA: GPU container smoke test](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html)
