# %% [0] 配置：使用本机 HF 缓存里的 Qwen2.5-0.5B-Instruct，离线运行
import json, os, random
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers.trainer_callback import PrinterCallback

# 离线时按 repo id 加载，transformers 4.57.3 仍会请求 Hub API，所以用本地快照路径；Colab 上直接写 "unsloth/Meta-Llama-3.1-8B-Instruct"
MODEL_ID = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)
DATA = r"C:\Users\dli\Projects\MyTest\FineTunningWithUnsloth\SFTDataPrepartion\dataset_clean.jsonl"
OLD_TOK = r"C:\Users\dli\.cache\huggingface\hub\models--meta-llama--CodeLlama-7b-Instruct-hf\snapshots\4ce0c40b2ea823bd1d8f1f3fd5bc8a7e80d749bc"
SYSTEM = "Answer ONLY from the context."
MAX_LEN, N_TRAIN, N_EVAL, STEPS = 320, 120, 16, 30
random.seed(0)
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"


def show(title):
    print(f"\n{'=' * 16} {title} {'=' * 16}")


def tokstr(t, tk):
    return "-100" if t == -100 else repr(tk.decode([t]))


# %% [1] 模型卡：特殊 token 与 chat_template
tok = AutoTokenizer.from_pretrained(MODEL_ID)
show("1. 模型卡 / tokenizer")
for name in ("bos", "eos", "pad"):
    print(f"{name}_token = {getattr(tok, name + '_token')!r:<18} id = {getattr(tok, name + '_token_id')}")
print("pad == eos ?", tok.pad_token_id == tok.eos_token_id)
print("chat_template 里自带 bos_token ?", "bos_token" in tok.chat_template)


# %% [2] JSONL -> messages：数据只管内容，分隔符交给模板
rows = [json.loads(line) for line in open(DATA, encoding="utf-8")]


def to_msgs(r):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Question:\n{r['instruction']}\n\nContext:\n{r['input']}"},
            {"role": "assistant", "content": r["output"]}]


show("2. 一条原始 JSONL")
print(json.dumps(rows[0], ensure_ascii=False)[:300], "...")


# %% [3] 按模板渲染，再分词
# 把整个 SFT 数据工程彻底简化成一个清晰的两段式解耦结构：
# 1. 上游存储层（随你怎么顺手怎么存）：
# JSONL 里的字段名没有任何强制规范——不管是 instruction / input / output、question / context / answer，还是多轮对话的 turns、带工具调用的 steps，怎么方便你洗数据、怎么方便你用脚本校验质量，就怎么设计 JSONL 结构。
# 2. 下游适配层（唯一必须遵守的契约）：
# 在送进模型前的映射函数（比如你的 to_msgs + encode）里，只需要做好两件事：
#	• 角色归位：把属于规则设定的塞进 system，把属于外部输入的塞进 user（以及多轮里的 tool 返回），把需要模型模仿生成的塞进 assistant。
#	• 算账分明（Loss Masking）：无论前面拼了多少轮上下文，最后组装 labels 时，只对 assistant 亲自生成的内容（含结尾停止符）保留真实 Token ID，其余所有角色和补齐位一律刷成 -100。
# 只要守住这两条底线，上面任凭你换什么垂直领域、换什么基座模型，底层数据管道都不会再出错。
def encode(msgs):
    full_text = tok.apply_chat_template(msgs, tokenize=False)
    prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    print("full_text:", repr(full_text))
    print("prompt_text:", repr(prompt_text))
    # 打印answer
    print(repr(full_text[len(prompt_text):]))
    # 模板已含所需特殊 token，再让分词器加一遍会重复（Llama 3 就会出现双 BOS）
    full = tok(full_text, add_special_tokens=False)["input_ids"]
    prompt = tok(prompt_text, add_special_tokens=False)["input_ids"]
    return full_text, full, prompt, full[:len(prompt)] == prompt

print(to_msgs(rows[0]))

# prompt截至到<|im_start|>assistant\n 
full_text, full, prompt, ok = encode(to_msgs(rows[0]))
show("3. 模板渲染结果（repr 可见每个换行）")
print(repr(full_text))
print(f"token 总数 {len(full)} = prompt {len(prompt)} + answer {len(full) - len(prompt)}；prompt 是 full 的前缀：{ok}")


# %% [4] 核心：labels 与 input_ids 是同一条序列，prompt 位置置 -100
labels = [-100] * len(prompt) + full[len(prompt):]
show("4. mask：HF 内部就是 nanoGPT 的 x = ids[:-1], y = labels[1:]")
print(f"{'t':>4} | {'x = input_ids[t]':<26} | {'y = labels[t+1]':<26} | 计入 loss")
b, n = len(prompt), len(full)
for t in sorted(set(range(max(0, b - 6), min(n - 1, b + 6))) | set(range(n - 4, n - 1))):
    y = labels[t + 1]
    print(f"{t:>4} | {tokstr(full[t], tok):<26} | {tokstr(y, tok):<26} | {'YES' if y != -100 else 'no'}")
print(f"计入 loss 的位置 {sum(y != -100 for y in labels[1:])} / {n - 1}；eos 在 labels 里：{tok.eos_token_id in labels}")


# %% [5] 对照：两年前 FineTunningWithLoRA.ipynb 的 labels 构造（CodeLlama tokenizer）
# 注意：第5节就是一个反面教材，展示了旧的 preprocess_function 如何导致输入是 pad 却要预测答案 token 的问题
show("5. 对照：原 preprocess_function 的写法")
try:
    old = AutoTokenizer.from_pretrained(OLD_TOK)
except Exception as e:
    old = None
    print("跳过，旧 tokenizer 加载失败：", e)
if old is not None:
    print(old.pad_token_id, old.eos_token_id)
    old.pad_token = old.eos_token
    q, a = rows[0]["instruction"], rows[0]["output"]
    print("q:", repr(q))
    print("a:", repr(a))
    inp = old(q, truncation=True, max_length=512, padding="max_length")["input_ids"]
    lab = old(a, truncation=True, max_length=512, padding="max_length")["input_ids"]
    lab = [-100 if t == old.pad_token_id else t for t in lab]
    s = next(i for i, t in enumerate(inp) if t != old.pad_token_id)
    print(f"padding_side = {old.padding_side}；pad == eos ? {old.pad_token_id == old.eos_token_id}")
    print(f"{'t':>4} | {'input_ids[t]（问题）':<22} | {'labels[t+1]（答案）':<22}")
    for t in range(s, s + 8):
        print(f"{t:>4} | {tokstr(inp[t], old):<22} | {tokstr(lab[t + 1], old):<22}")
    blind = sum(x == old.pad_token_id and y != -100 for x, y in zip(inp[:-1], lab[1:]))
    print(f"输入是 pad（attention_mask=0）却要预测答案 token 的位置数 = {blind}")
    print(f"labels 里 </s> 的个数 = {sum(t == old.eos_token_id for t in lab)}")


# %% [6] 训练前：同一条样本 prompt 区 vs answer 区的 loss
# 第6节是故意展示训练前 prompt 区 vs answer 区的 loss 差异  
model = AutoModelForCausalLM.from_pretrained(MODEL_ID).float().to(dev)


@torch.no_grad()
def region_loss(full, prompt):
    ids = torch.tensor([full], device=dev)
    per_tok = torch.nn.functional.cross_entropy(
        model(input_ids=ids).logits[0, :-1], # 预测的每个 token 的 logits，去掉最后一个位置，因为后面没有对应的真实 token 了
        ids[0, 1:], # 真实的每个 token id，但是是 shifted 了一个位置，用于计算下一个 token 的预测 loss
        reduction="none")
    p = len(prompt) - 1
    return per_tok[:p].mean().item(), per_tok[p:].mean().item(), per_tok.mean().item()

#pl 是prompt loss
#al 是answer loss
#ml 是整体 loss
show("6. 训练前，同一条样本的分区 loss")
pl, al, ml = region_loss(full, prompt)
print(f"prompt 区 loss = {pl:.3f}（{b - 1} 个位置）")
print(f"answer 区 loss = {al:.3f}（{n - b} 个位置）<- 加了 mask 后只优化这一项")
print(f"不加 mask 的整体 loss = {ml:.3f} <- Unsloth 那次 loss 曲线就是这种混合平均")


# %% [7] 组 batch：按位置补 pad / -100，用现成 Trainer + LoRA 训练
encs = [encode(to_msgs(r)) for r in rows]
# 因为encode最后返回的是 (full_text, full_input_ids, prompt_input_ids, good) 四元组，所以这里要解包，判断哪些边界切割是否有效，所以是e[3] 表示 good 与否
bad = sum(not e[3] for e in encs)
# 过滤出两项全合格的样本：境界对齐(good=True) 且 总长度不超过 MAX_LEN(320)，只保留 (full_ids, prompt_ids)
# 这里的总长度指的是经过tokenizer之后的 token 数量，不是原始文本长度
pairs = [(f, p) for _, f, p, good in encs if good and len(f) <= MAX_LEN]
random.shuffle(pairs)

# 辅助函数，生成训练样本的 input_ids 和 labels，其中 prompt 部分的 labels 被置为 -100，answer 部分保留真实 token id
def item(f, p):
    return {"input_ids": f, "labels": [-100] * len(p) + f[len(p):]}

# 前120条作为训练集，后面16条作为验证集，这个集合就是上面的pairs，每一个元素都是 (full_ids, prompt_ids)
# *是元组解包，把 (full_ids, prompt_ids) 传给 item(f, p) 的 f 和 p 参数
train_ds = [item(*e) for e in pairs[:N_TRAIN]]
eval_ds = [item(*e) for e in pairs[N_TRAIN:N_TRAIN + N_EVAL]]
# 打印训练集和验证集的样本数量以及总样本数，还有各自的第一条样子
# 每一条都是一个字典，包含 input_ids 和 labels 两个键值对
print(f"总样本数: {len(pairs)}")
print(f"训练集样本数: {len(train_ds)}")
print(f"训练集第一条: {train_ds[0]['input_ids']}")
print(f"训练集第一条 labels: {train_ds[0]['labels']}")
print(f"验证集样本数: {len(eval_ds)}")
print(f"验证集第一条: {eval_ds[0]['input_ids']}")
print(f"验证集第一条 labels: {eval_ds[0]['labels']}")

# 这里batch size是2，意味着每个训练 step 会处理 2 条样本，梯度累积步数为2，总共相当于每4条样本更新一次参数
# 因为每个样本的长度可能不同，所以需要自定义 collate 函数来按 batch 补齐 input_ids 和 labels，没有办法直接转换成tensor
# 所以我们定义了 collate 函数，按 batch 补齐 input_ids 和 labels，pad 部分用 pad_token_id，labels 部分用 -100
def collate(batch):
    # 这里假设当前batch 的2个样本，一个280，一个195，L 就是这两个样本中最长的长度，也就是280， 因为input_ids实际就是full_ids，包含了prompt_ids和answer_ids的总长度
    L = max(len(x["input_ids"]) for x in batch)
    # 匿名pad 函数用于将序列补齐到长度 L，pad 部分用指定的值 v，这里 v 可以是 pad_token_id 或 -100 等，根据需要传入
    pad = lambda seq, v: seq + [v] * (L - len(seq))
    # 分别组装3个形状完全相同的张量[batch_size=2, seq_len=L=280]，input_ids、attention_mask 和 labels，方便后续 batch 处理
    return {
            # input_ids: 短序列会被 pad 到最长序列的长度，使用tokenizer中的 pad_token_id 进行补齐
            "input_ids": torch.tensor([pad(x["input_ids"], tok.pad_token_id) for x in batch]),
            # attention_mask：真实 token 位置填 1，右边补出来的 pad 位置填 0（告诉 Attention 别看 pad)
            "attention_mask": torch.tensor([pad([1] * len(x["input_ids"]), 0) for x in batch]),
            # labels：短的那条右边直接补 -100（按位置强行屏蔽梯度，绝不依赖 token 值判断，防止误伤 eos）
            "labels": torch.tensor([pad(x["labels"], -100) for x in batch])}

# 添加打印代码块来查看collate的效果
# 手动模拟 DataLoader 抓一个 batch（2 条样本）送进 collate
sample_batch = collate(train_ds[:2])

show("7.5 手动检验 collate 后的 Batch 张量")
for k, v in sample_batch.items():
    print(f"{k:<15} shape={tuple(v.shape)}, dtype={v.dtype}")

# 重点观察较短的那条样本（假设是第 1 条），看它的三段结构：头部(-100) -> 中间(有效ID) -> 尾部(-100)
for i in range(2):
    ids_row = sample_batch["input_ids"][i].tolist()
    mask_row = sample_batch["attention_mask"][i].tolist()
    lab_row = sample_batch["labels"][i].tolist()
    
    real_len = sum(mask_row)          # 真实有效长度（不含 padding）
    pad_len = len(ids_row) - real_len # 右侧补齐的 padding 长度
    learn_len = sum(x != -100 for x in lab_row) # 真正算 loss 的 answer 长度
    
    print(f"\n--- Batch 内第 {i} 条样本 (总长 {len(ids_row)} = 有效 {real_len} + Pad {pad_len}，其中算 Loss {learn_len} 个) ---")
    print("尾部最后 8 个 input_ids     :", ids_row[-8:])
    print("尾部最后 8 个 attention_mask:", mask_row[-8:])
    print("尾部最后 8 个 labels        :", lab_row[-8:])



model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                         "gate_proj", "up_proj", "down_proj"]))
args = TrainingArguments(output_dir="sft_demo_out", per_device_train_batch_size=2, gradient_accumulation_steps=2,
                         per_device_eval_batch_size=4, max_steps=STEPS, learning_rate=2e-4,
                         lr_scheduler_type="constant", logging_steps=1, save_strategy="no", report_to="none",
                         disable_tqdm=True, remove_unused_columns=False, label_names=["labels"], seed=0)
trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds, data_collator=collate)
trainer.remove_callback(PrinterCallback)

show("7. 数据集与可训练参数")
print(f"边界不一致被丢弃 {bad} 条；长度 <= {MAX_LEN} 可用 {len(pairs)} 条；train {len(train_ds)}，eval {len(eval_ds)}")
model.print_trainable_parameters()


# %% [8] 训练前后：eval loss（只算 answer 区）与生成是否停在 eos
def generate(f, p, max_new=96):
    ids = torch.tensor([p], device=dev)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
                         do_sample=False, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return out[0, len(p):].tolist()


def report(tag, out):
    print(f"[{tag}] 生成 {len(out)} 个 token，最后一个是 eos：{bool(out) and out[-1] == tok.eos_token_id}")
    print("     ", tok.decode(out)[:240].replace("\n", " "))


probe = pairs[N_TRAIN]
before = trainer.evaluate()["eval_loss"]
gen_before = generate(*probe)
trainer.train()
after = trainer.evaluate()["eval_loss"]

show("8. 训练 loss（每步，只含 answer 区）")
print([round(h["loss"], 3) for h in trainer.state.log_history if "loss" in h])
show("9. 训练前后对比（eval 集同样 mask，所以是 answer-only loss）")
print(f"eval loss：{before:.3f} -> {after:.3f}")
print("参考答案：", tok.decode(probe[0][len(probe[1]):])[:240].replace("\n", " "))
report("训练前", gen_before)
report("训练后", generate(*probe))

# %%
