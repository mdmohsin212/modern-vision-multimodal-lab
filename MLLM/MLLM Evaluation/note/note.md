# Section E — MLLM Evaluation

**Study note · Day 1–6 · Qwen3-VL-2B-Instruct Base বনাম Step 8 LLM LoRA**

এই section-এর মূল দক্ষতা: **উত্তর কেন ভুল হলো, কোন metric সেই ভুল ধরল, আর ফল দেখে কোন model বেছে নেওয়া যুক্তিযুক্ত—তিনটিই প্রমাণসহ বলা।**

**আমাদের সিদ্ধান্ত:** ৩০টি receipt-এ LoRA তিনটি field-ই ঠিক করেছে **২১টিতে**, base **১৯টিতে**। Tesla T4-তে এর বিনিময়ে প্রতি request-এ গড়ে **প্রায় ২৫৯ ms** বেশি লেগেছে। `total` extraction উন্নত হয়নি। তাই এই setup-এ receipt accuracy জরুরি হলে LoRA, response time বেশি জরুরি হলে base।

## ১ মিনিটে পুরো workflow

1. **পরীক্ষা স্থির করো:** sample IDs, references, prompt, parser, metric ও inference settings লিখে রাখো।
2. **একই inputs দাও:** Base ও LoRA-তে একই samples। Reference শুধু scorer পাবে।
3. **Raw answer রাখো:** পরে বোঝা যাবে ভুলটা model-এর উত্তরে, parser-এ, নাকি scorer-এ।
4. **দুই স্তরে তুলনা করো:** aggregate score এবং একই sample-এ gained/lost আলাদা দেখো।
5. **খরচ পাশে রাখো:** accuracy-এর সঙ্গে latency, VRAM ও tokens/sec দেখে use case অনুযায়ী সিদ্ধান্ত নাও।

| দিন | কাজ | মূল প্রশ্ন |
|---|---|---|
| 1 | Protocol ও correctness | Raw answer থেকে score কীভাবে তৈরি হলো? |
| 2 | Perception ও hallucination | Model কী মিস করেছে, আর কী না দেখেও দাবি করেছে? |
| 3 | OCR, grounding ও extraction | ভুলটা লেখা পড়ায়, box বসাতে, field বাছতে, নাকি format-এ? |
| 4 | Latency, VRAM ও tokens/sec | একই কাজ করতে দুই model-এর খরচ কত? |
| 5 | LMMS-Eval ও VLMEvalKit | Framework কোন prompt, parser ও metric ব্যবহার করেছে? |
| 6 | Paired failure analysis | LoRA কোথায় সাহায্য করেছে, কোথায় ক্ষতি করেছে, কোথায় দুটোই ব্যর্থ? |

## Day 1 — Evaluation protocol ও correctness

**Sample:** `sample_id`, image reference, task/category, question ও expected answer। **Prediction log:** model setting, raw answer, parsed answer, score, status এবং দরকার হলে error message। `sample_id` ধরে যেকোনো score থেকে আসল উত্তরে ফিরে যাওয়া যায়।

| ফলের ধরন | উদাহরণ | অর্থ |
|---|---|---|
| Correct | Expected `yes`, raw `Yes.`, parsed `yes` | নির্ধারিত normalization-এর পরে উত্তর মিলে গেছে |
| Wrong answer | Expected `no`, parsed `yes` | উত্তর valid, কিন্তু ভুল |
| Invalid output | Expected `no`, raw `yes?` | আমাদের strict rule-এ কোনো allowed choice নয় |
| Pipeline error | Timeout, image read error, scorer exception | কোথায় run ভেঙেছে সেটি আলাদা করে inspect করতে হবে |

**Normalization metric-এর অংশ।** Closed choice-এ Unicode, case ও whitespace normalize করেছি; শেষের একটি period সরিয়েছি। তাই `Blue.` আর `blue` মেলে, কিন্তু `yes?` জোর করে `yes` হয়ে যায় না। Receipt-এ `8.00` আর `8.50`-কে একই করলে scorer একটি বাস্তব ভুল ঢেকে দেবে।

**Fair comparison:** একই base revision, image processor, prompt, image budget, precision, decoding settings ও sample IDs। এই section-এ Section D-এর **Step 8 LLM LoRA** ব্যবহার হয়েছে; Section C-এর **NF4 QLoRA** ছিল আলাদা পরীক্ষা। Reproducibility-এর জন্য seed, package versions, GPU, sample manifest ও model/adapter identity রাখো।

**Development বনাম evaluation:** Development examples দিয়ে prompt ও scoring rules স্থির করো। আগে দেখা samples পরে আবার চালানো হলো **regression check**। Evaluation output দেখার পর নিয়ম বদলালে ওই ফল আর একইভাবে স্বাধীন পরীক্ষা থাকে না। Cached prediction reuse করার আগে IDs, references এবং inference settings মিলিয়ে নাও।

## Day 2 — Perception, counting ও hallucination

- **Object existence:** অনুপস্থিত বস্তুতে `yes` হলো **false positive (FP)**; উপস্থিত বস্তুতে `no` হলো **false negative (FN)**।
- **Attribute, count ও spatial relation:** বস্তু চিনেও তার রং, সংখ্যা বা অবস্থান ভুল হতে পারে। “তিনটি গাড়ি আছে কি?” আর “কয়টি গাড়ি আছে?” আলাদা test; প্রথমটি yes/no claim, দ্বিতীয়টি সরাসরি সংখ্যা চায়।
- **MME pair:** একই image-এর দুই প্রশ্নই সঠিক হলে pair correct। একটি সঠিক হলে question accuracy-তে credit আছে, pair accuracy-তে নেই।
- **POPE adversarial:** ছবিতে নেই, কিন্তু উপস্থিত অন্য বস্তুর সঙ্গে প্রায়ই দেখা যায়—এমন object নিয়ে প্রশ্ন। এতে ছবির বদলে সাধারণ association ধরে উত্তর দেওয়ার প্রবণতা ধরা পড়তে পারে।

| Metric | হিসাব |
|---|---|
| Question accuracy | সঠিক questions ÷ মোট questions |
| Pair accuracy | দুই উত্তরই সঠিক এমন pairs ÷ মোট pairs |
| False-positive rate | absent object-এ `yes` ÷ মোট absent-object questions |
| Positive recall | present object-এ `yes` ÷ মোট present-object questions |
| Invalid-answer rate | invalid answers ÷ মোট questions |

সব প্রশ্নে `no` বললে FPR শূন্য হতে পারে, কিন্তু positive recall-ও শূন্য হবে। তাই **FPR আর recall পাশাপাশি** পড়ো।

**আমাদের result:** MME-তে দুটোই **৪৭/৫৬ (৮৩.৯%)**। সবচেয়ে দুর্বল category ছিল position: **১০/১৪ questions**, **৩/৭ pairs**। Balanced POPE-এ দুটোই **৪৪/৫০**; **৩/২৫ FP (১২%)**, **২২/২৫ positive recall (৮৮%)**। Direct count-এ শুরুতে `scorer_error` থেকে **০/৪** দেখা গিয়েছিল। Saved answers `2, 2, 3, 4` আবার score করলে দুটোই **৪/৪**। Model-এর উত্তর বদলায়নি; scorer ঠিক হয়েছে।

## Day 3 — OCR, grounding ও receipt extraction

**OCR = কী লেখা? Grounding = কোথায়? Extraction = কোন তথ্যটা দরকার?** Receipt-এ subtotal `8.00` ঠিক পড়ে সেটিই final total `8.50`-এর জায়গায় দিলে OCR ঠিক, extraction ভুল।

**OCR.** SROIE-এর দেওয়া box থেকে text crop নিয়ে recognition মেপেছি। Model পুরো document থেকে অঞ্চলটি নিজে খুঁজে পেয়েছে, এমন দাবি করিনি। Reference uppercase হওয়ায় case ignore করা হয়েছে; whitespace normalize করলেও digits ও punctuation রেখেছি।

- **Normalized exact match:** normalize করার পরে পুরো text মেলে কি না। একটি ভুল digit-এও score 0।
- **Character Error Rate (CER):** সব crop-এর minimum character edits (insert, delete, substitute) যোগ করে মোট reference characters দিয়ে ভাগ। Per-crop CER-এর গড় নয়। `8.00` বনাম `8.50`-এ exact match ব্যর্থ, edit count ১।
- **ফল:** ৮টি receipt থেকে ২৪টি crop। দুটোই **১৯/২৪ exact match** ও **১৭/৩৯৫ = ৪.৩০৪% CER**। `GOODS SOLD ARE NOT RETURNABLE`-এর সঙ্গে `, THANK YOU.` যোগ হওয়ায় exact match ভেঙেছে। Crop না দেখে বাড়তি অংশকে hallucination বলা যাবে না।

**Grounding.** GT ও prediction-কে original image-এর একই pixel coordinate system-এ আনো। GT-এর `[x, y, w, h]` থেকে `[x, y, x+w, y+h]` বানাও। Qwen-এর `0–1000` scale-এ x-কে width/1000, y-কে height/1000 দিয়ে গুণ করো। উদাহরণ: ২০০×১০০ image-এ `[0, 0, 500, 500]` → `[0, 0, 100, 50]`।

- **IoU** = intersection area ÷ union area। **Success@0.5** = IoU ≥ 0.5 এমন cases ÷ মোট cases।
- Missing বা invalid box success denominator-এ থাকে এবং আমাদের mean IoU-তে ০ পায়। Invalid-box rate আলাদা রাখো। Valid box-এ কম IoU হলে overlay দেখে বুঝো: ভুল object, ঢিলা box, নাকি coordinate conversion-এর ভুল?
- **ফল:** ২০টি RefCOCO phrase-এ দুটোই **১৯/২০** সফল; invalid box **০%**; mean IoU **০.৮৮১ → ০.৮৮০**। `ground_1537681`-এ দুটো model-ই মাঝের bowl ধরেছে, target ছিল ওপরের ডানে আংশিক দেখা bowl। Valid box হলেও **wrong object instance**, IoU ০।

**Receipt output.** তিনটি check আলাদা রাখো:

| Check | কী যাচাই করে | উদাহরণ |
|---|---|---|
| Raw JSON validity | Raw text সরাসরি JSON হিসেবে parse হয় কি? | Markdown fence থাকলে raw parse fail করতে পারে |
| Schema validity | নির্ধারিত cleanup-এর পর keys ও types ঠিক কি? | Keys: `company`, `date`, `total`; values string বা null |
| Field correctness | Values reference-এর সঙ্গে মেলে কি? | Valid JSON হলেও subtotal-কে final total বললে `total` ভুল |

**All-fields-correct** হবে শুধু তিনটি field-ই ঠিক হলে। Unparseable output accuracy থেকে বাদ দিলে score কৃত্রিমভাবে বাড়তে পারে। Receipt test-এ আগের Section D-এর **৩০টি matching regression records** reuse করেছি।

## Day 4 — Inference efficiency

**একই ৩০টি receipt, একই Tesla T4, batch 1।** Drive থেকে images local disk-এ copy করা হয়েছে timing-এর আগে। প্রতি model-এ ৩টি warm-up বাদ। Model loading time আলাদা। CUDA asynchronous হওয়ায় timer-এর boundary-তে synchronize করে GPU কাজ শেষ হওয়ার অপেক্ষা করেছি।

| Metric | কী মাপে |
|---|---|
| End-to-end latency | Local image open → preprocessing → generate → decode → JSON parse। Reference scoring ও model loading আলাদা। |
| Generation latency | `generate()`-এর সময়, প্রথম token তৈরির আগের prompt/image processing-সহ। |
| P50 / P95 | Median / 95th percentile। মাত্র ৩০ sample-এ P95 আনুমানিক। |
| Output tokens/sec | মোট নতুন tokens ÷ মোট generation seconds। Prompt tokens বাদ। এটি pure decode speed নয়। |
| Peak allocated VRAM | Warm-up-এর পরে peak reset করে PyTorch tensor memory-এর peak। Loaded weights-সহ; `nvidia-smi`-এর মোট usage থেকে আলাদা। |

**ফল:** LoRA ছোট উত্তর দিয়েছে (**৪৭ → ৪১ গড় output tokens**), তবু generation **২.৬১ → ২.৮৮ s**, end-to-end mean **২.৮০ → ৩.০৬ s**, P95 **৩.৫১ → ৩.৭৭ s**। Output rate **১৭.৯৯ → ১৪.২২ tok/s**। কম tokens মানেই কম latency নয়; এই মাপ দিয়ে pure decoding বা concurrent production speed নিশ্চিত করা যায় না।

## Day 5 — LMMS-Eval ও VLMEvalKit

**Framework-এর তিন অংশ:** **model wrapper** image ও prompt model-এ পাঠায়; **task config** dataset, split ও prompt ঠিক করে; **scorer** sample আর aggregate metrics বের করে। ফল অপ্রত্যাশিত হলে **ID → prompt → raw answer → filtered answer → score** দেখো।

- **LMMS-Eval:** আলাদা environment, `lmms-eval==0.7.4`, `qwen3_vl` backend, Qwen3-VL-2B-Instruct base, MME test, batch 1, `--limit 8`, `--log_samples`। Log-এর `filtered_resps` থেকে framework parser-এ ঢোকা text নিয়ে একই text strict scorer-এ দিয়েছি।
- **ফল:** scorers **৮/৮-এ একমত**; model **৬/৮ (৭৫%)** সঠিক। দুই scorer একই ভুলকেও ভুল বলতে পারে। সব উত্তর সরাসরি `Yes` বা `No` ছিল; অস্পষ্ট উত্তরে parsers সমান আচরণ করবে কি না, জানা যায়নি।
- **MME score scale:** subtask score = question accuracy (০–১০০) + pair accuracy (০–১০০)। **৭৫%** এই আটটি প্রশ্নের accuracy; full MME score নয়। Day 2-এর subset আলাদা ছিল। Framework-এর `doc_id` split-এর row index; নিজের `sample_id` ধরে join করবে না।
- **VLMEvalKit:** workflow দেখেছি; দ্বিতীয় পূর্ণ benchmark চালাইনি। Registered model key ও dataset name দিয়ে `run.py`; `--mode infer` predictions তৈরি করে, `--mode all` scoring-ও চালায়। Open-ended scoring-এ judge নিলে rubric ও judge identity-ও report করো।

[LMMS-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) · [VLMEvalKit QuickStart](https://github.com/open-compass/VLMEvalKit/blob/main/docs/en/Quickstart.md)

## Day 6 — Paired failures ও model decision

একই `sample_id` দিয়ে **one-to-one outer join** করো: outer join missing predictions দেখায়, one-to-one validation duplicate IDs ধরে। তারপর references একই কি না পরীক্ষা করো।

| Base | LoRA | Pair outcome |
|---|---|---|
| ঠিক | ঠিক | `both_correct` |
| ভুল | ঠিক | `gained` |
| ঠিক | ভুল | `lost` |
| ভুল | ভুল | `both_wrong` |

**নেট লাভ = gained − lost।** Receipt-এ ১৯ → ২১ থেকে **নেট +২** নিশ্চিত; gain/loss-এর আলাদা সংখ্যা `paired_counts.csv` থেকে নিতে হবে। Visual tasks-এ aggregate score একই হলেও কোনো sample-এ gain অন্য sample-এ loss দিয়ে কাটতে পারে। মোট **১৮৪টি paired samples/queries** ছিল; সবগুলো আলাদা image নয়। Day 5-এর base-only run এই comparison-এ মেশানো হয়নি।

| Failure | আমাদের example | কোথায় দেখবে |
|---|---|---|
| False positive / missed object | নেই এমন chair-এ `yes`; আছে এমন dining table-এ `no` | FPR ও positive recall পাশাপাশি |
| Wrong spatial relation | Cricket bat batter-এর body-এর ওপরে কি না, উল্টো উত্তর | Relation-specific result |
| OCR extra text | `, THANK YOU.` যোগ হয়েছে | Crop boundary এবং transcription |
| Wrong object instance | Bowl-এর box valid, কিন্তু IoU ০ | GT ও prediction overlay |
| Receipt gained | `X51005442375`: base ভুল → LoRA ঠিক | পূর্ণ outputs খুলে কোন field বদলেছে দেখো |
| Receipt shared error | `X51005230648`: দুটোতেই `total` ভুল | ভুল digit, নাকি subtotal/অন্য amount নির্বাচন? |

| Receipt scorecard (n = ৩০) | Base | LoRA | কী বদলেছে |
|---|---:|---:|---|
| তিনটি field-ই সঠিক | ১৯/৩০ (৬৩.৩%) | ২১/৩০ (৭০.০%) | **+৬.৭ percentage points** |
| Company / date / total সঠিক | ২৬ / ২৫ / ২৬ | ২৭ / ২৭ / ২৬ | Company ও date-এ লাভ |
| Raw JSON / schema valid | ১০০% / ১০০% | ১০০% / ১০০% | Format আগেও ঠিক ছিল |
| Mean / P95 latency | ২.৮০ / ৩.৫১ s | ৩.০৬ / ৩.৭৭ s | গড়ে প্রায় ২৫৯ ms বাড়তি |
| Peak allocated VRAM | ৪.১৭৮ GiB | ৪.১৮৪ GiB | প্রায় ০.০০৬ GiB বাড়তি |

**পরের কাজ:** আরও fine-tune করার আগে ভুল `total` cases-কে **লেখা পড়তে ভুল**, **ঠিক সংখ্যা পড়েও ভুল field বাছা**, বা **কারণ অস্পষ্ট** হিসেবে tag করো। প্রথমটির জন্য image resolution/crop পরীক্ষা কাজে লাগতে পারে; দ্বিতীয়টির জন্য receipt layout, prompt বা task examples দেখো। নতুন সিদ্ধান্ত যাচাই করতে আলাদা evaluation set রাখো। ছোট subset-এ visual scores স্থির থাকায় সব visual input-এ regression নেই—এমন সিদ্ধান্ত নিও না।

## Notebook-এ কোথায় ফিরবে

| Notebook / output | Code map |
|---|---|
| `01_eval_setup_and_perception.ipynb` · Day 1–2 | Protocol → sample manifest → inference → scorer → MME/POPE tables |
| `02_task_quality_and_efficiency.ipynb` · Day 3–4 | Crop/box preparation → `score_day3()` → `time_receipt()` → efficiency summary |
| `03_framework_and_failure_analysis.ipynb` · Day 5–6 | Framework command → JSONL audit → paired join → scorecard |
| `scorer_audit.csv` | একই scored text-এ framework ও strict scorer-এর verdict |
| `paired_counts.csv`, `failure_review.csv`, `final_scorecard.csv` | Gained/lost, paired raw answers এবং quality/cost summary |

**Debug করার ক্রম:** IDs ও references মেলে? → Raw output পাওয়া গেছে? → Parser কী বের করেছে? → Scorer-এর rule ও denominator ঠিক? → Image-এ আসল failure দেখা যাচ্ছে? এই ক্রম অনুসরণ করলে scorer bug-কে model failure বলা এড়ানো যায়।

## Interview recall

1. **How did you make the comparison fair?** Same samples, prompts, and inference settings. I paired the predictions by sample ID and kept the raw outputs for auditing.
2. **Why measure hallucination and recall together?** A model can have zero false positives by answering “no” to everything, while missing every present object.
3. **Why can valid JSON still be wrong?** Syntax and schema check structure. Correctness checks the actual values; a valid receipt JSON can still put the subtotal in the total field.
4. **What would you ship?** “On 30 paired receipts, LoRA increased fully correct extractions from 19 to 21 at about 259 ms of extra average latency on a Tesla T4. I’d choose it when accuracy matters more and investigate total extraction next, because that field did not improve.”
